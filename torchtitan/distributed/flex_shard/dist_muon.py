# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DistMuon configuration, construction, and optimizer implementation."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, cast, Literal, NoReturn, overload

import torch
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import _compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import _StridedShard
from torch.optim import Optimizer

from ._optimizer_reshard_runtime import (
    _BucketedRedistributionRuntime,
    _BucketWork,
    _TensorJob,
)

from ._optimizer_reshard_schedule import (
    _bind_bucket_configs,
    _BucketPlan,
    _BucketPlanningContext,
    _build_bucket_plans,
    _build_region_redistribution_plan,
    _ComputeRegionMapping,
    _device_mesh_coordinate,
    _device_mesh_ranks,
    _dtensor_global_runs_by_dim,
    _dtensor_storage_region_for_participant,
    _dtensor_storage_regions,
    _DTensorStorageDomain,
    _LocalBucketPlan,
    _ParticipantPartition,
    _RedistributionGroup,
    _RedistributionPlan,
    _tensor_region_intersection,
    _TensorRegion,
    _validate_bucket_plans_across_ranks,
)
from .optimizer_reshard import (
    _BucketSpec,
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)


__all__ = [
    "DistMuon",
]


_NSCoefficients = tuple[float, float, float]
_NSCoefficientSchedule = _NSCoefficients | tuple[_NSCoefficients, ...]


def _is_ns_coefficient_triple(coefficients: object) -> bool:
    return (
        isinstance(coefficients, tuple)
        and len(coefficients) == 3
        and all(isinstance(value, (int, float)) for value in coefficients)
    )


def _valid_ns_coefficients(
    coefficients: object,
    ns_steps: int,
) -> bool:
    if _is_ns_coefficient_triple(coefficients):
        return True
    return (
        isinstance(coefficients, tuple)
        and len(coefficients) == ns_steps
        and all(_is_ns_coefficient_triple(step) for step in coefficients)
    )


def _ns_coefficients_by_step(
    coefficients: _NSCoefficientSchedule,
    ns_steps: int,
) -> tuple[_NSCoefficients, ...]:
    if _is_ns_coefficient_triple(coefficients):
        return (cast(_NSCoefficients, coefficients),) * ns_steps
    return cast(tuple[_NSCoefficients, ...], coefficients)


def _normalize_param_groups(
    params: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Copy parameter groups and materialize their aligned values."""
    normalized_param_groups = []
    for param_group in params:
        normalized_group = dict(param_group)
        params_value = normalized_group.get("params", ())
        normalized_params = (
            (params_value,) if isinstance(params_value, Tensor) else tuple(params_value)
        )
        param_names_value = normalized_group.get("param_names")
        normalized_param_names = (
            () if param_names_value is None else tuple(param_names_value)
        )
        if param_names_value is None or len(normalized_params) != len(
            normalized_param_names
        ):
            raise ValueError("params and param_names must be aligned")
        normalized_group["params"] = normalized_params
        normalized_group["param_names"] = normalized_param_names
        normalized_param_groups.append(normalized_group)

    return normalized_param_groups


def _validate_compute_sharding_configuration(
    compute_sharding_by_fqn: Mapping[str, ComputeLayout],
) -> None:
    """Validate per-parameter compute sharding configuration."""
    for fqn, compute_layout in compute_sharding_by_fqn.items():
        if not isinstance(fqn, str):
            raise ValueError("compute_sharding_by_fqn keys must be strings")
        if type(compute_layout) is not ComputeLayout:
            raise ValueError("compute_sharding_by_fqn values must be ComputeLayout")


def _initialize_dist_muon(
    optimizer: DistMuon,
    *,
    compute_sharding_by_fqn: Mapping[str, ComputeLayout],
    bucket_configs: Sequence[BucketConfig],
    transport_meshes: Sequence[DeviceMesh],
) -> None:
    """Initialize FlexShard for one newly constructed DistMuon.

    Every group must provide aligned ``params`` and ``param_names``. Every
    local parameter FQN must have one entry in ``compute_sharding_by_fqn``;
    extra compute-sharding entries for parameters on other pipeline stages are
    ignored. Parameter groups, compute layouts, and bucket configuration are
    frozen because optimizer state and collectives depend on them.
    """
    _validate_compute_sharding_configuration(compute_sharding_by_fqn)
    if any(mesh.ndim != 1 for mesh in transport_meshes):
        raise ValueError("DistMuon transport_meshes must be one-dimensional")

    for param_group in optimizer.param_groups:
        for fqn in param_group["param_names"]:
            if fqn not in compute_sharding_by_fqn:
                raise ValueError(f"missing compute sharding for Muon parameter {fqn!r}")

    tensor_device = optimizer._validate_parameter_storage()
    compute_layouts = optimizer._build_parameter_compute_layouts(
        compute_sharding_by_fqn
    )
    optimizer._specs = _bind_bucket_configs(
        tuple(bucket_configs),
        compute_layouts,
        get_fqn=lambda layout: layout.fqn,
        get_storage_dtensor=lambda layout: layout.param,
        requires_redistribution=lambda layout: (not layout.storage_is_compute_ready),
        get_redistribution_storage_mesh_axes=lambda layout: (
            layout.redistribution_storage_mesh_axes
        ),
        transport_meshes=transport_meshes,
    )
    optimizer._initialize_plan(compute_layouts)
    optimizer._validate_plan_across_ranks()
    optimizer._redistribution_runtime = _BucketedRedistributionRuntime[
        _ParameterComputeLayout
    ](
        tensor_device,
        compute_device=optimizer._ns_device if tensor_device.type == "cpu" else None,
    )
    optimizer._redistribution_runtime.reserve_buffers(
        optimizer._bucket_plans,
        bucket_jobs=optimizer._bucket_jobs,
    )
    optimizer.register_load_state_dict_post_hook(_after_load_state_dict, prepend=True)


class DistMuon(Optimizer):
    """Muon optimizer with FlexShard redistribution.

    Parameter groups, FQNs, storage layouts, compute layouts, and bucket plans
    are frozen after resharding is applied. Every configured parameter must
    have a layout-compatible DTensor gradient before each rank enters
    ``step()``.

    ``transport_meshes`` is a pool of caller-owned 1D meshes. Each bucket
    uses the mesh whose ranks equal the storage ranks of its transport axes,
    in storage order, for example a ``dp_shard_tp`` mesh for a bucket that
    redistributes over ``(dp_shard, tp)``. Without a matching mesh, a
    single-axis transport reuses its storage group and a combined transport
    raises. Construction and checkpoint loading reuse the bound groups;
    DistMuon does not create communicators or choose their initialization
    options.

    Same-shaped views in one bucket on one rank can share a Newton-Schulz
    call. For example, two [2, 4, 8] views can run as one [4, 4, 8] batch.
    Each matrix keeps its own norm. Batched BF16 kernels implement the
    same mathematical update as ``torch.optim.Muon`` running one matrix at a
    time, but bitwise equality across the two kernel schedules is not part of
    the contract.

    Eager updates regrow accelerator exchange and compute scratch storage, then
    release it while retaining tensor metadata. Host storage stays allocated
    between updates. Construction and checkpoint loading prepare capacities and
    communication events once per plan. Later
    eager work on the caller stream can reuse the released blocks, including
    another eager optimizer when forward/backward use CUDA graphs. This does not
    share scratch with a separate CUDA-graph private pool. Parameters, optimizer
    state, and communication resources remain owned.

    ``ns_device`` selects where Newton-Schulz runs. ``None`` keeps the storage
    device, where each parameter's local shard lives (the host under FSDP2 CPU
    offload). ``"accelerator"`` copies each packed input to the current
    accelerator, of any type, runs Newton-Schulz there and copies the result
    back.
    Momentum, parameters, gradients and redistribution buffers stay where they
    are, so this only changes anything when the parameters live on the host.

    Host redistribution requires ProcessGroup support for asynchronous
    all_to_all_single with up to two buckets in flight. Communication lookahead
    can cross local-only buckets, independently of ``ns_device``.
    With host storage and accelerator NS, two staging slots pipeline H2D -> NS
    -> D2H. NS and accelerator scratch use the call-time compute stream. Pinned
    host capacity persists for the optimizer lifetime; each slot reuses one
    host buffer for input and output. Construction and checkpoint loading
    reserve capacities, and each step releases accelerator scratch after use.
    """

    _specs: tuple[_BucketSpec, ...]
    _matrix_views_by_fqn: dict[str, tuple[_MatrixBatchView, ...]]
    _compute_batches: dict[str, list[_ComputeBatch]]
    _direction_row_scale_by_fqn: dict[str, Tensor]
    _redistribution_runtime: _BucketedRedistributionRuntime[_ParameterComputeLayout]
    _param_groups_frozen: bool

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        *,
        compute_sharding_by_fqn: Mapping[str, ComputeLayout],
        bucket_configs: Sequence[BucketConfig],
        transport_meshes: Sequence[DeviceMesh] = (),
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: _NSCoefficientSchedule = (3.4445, -4.7750, 2.0315),
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = None,
        ns_device: Literal["accelerator"] | None = None,
    ) -> None:
        self._ns_device = self._resolve_ns_device(ns_device)
        self._momentum_kernel = None
        self._normalizer = None
        self._update_kernel = None
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": ns_coefficients,
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
        }
        self._first_step_validated = False
        self._param_groups_frozen = False
        super().__init__(_normalize_param_groups(params), defaults)
        self._validate_groups()
        self._param_groups_frozen = True
        _initialize_dist_muon(
            self,
            compute_sharding_by_fqn=compute_sharding_by_fqn,
            bucket_configs=bucket_configs,
            transport_meshes=transport_meshes,
        )

    def _set_kernels(self, backend: Literal["triton"]) -> None:
        """Select local kernels before training; this interface is experimental."""
        if backend != "triton":
            raise ValueError(f"Unsupported local kernels: {backend!r}")

        from .kernels.cuda.triton import muon

        muon.check_supported(p for group in self.param_groups for p in group["params"])
        self._momentum_kernel = muon.momentum_
        self._normalizer = muon.normalize_
        self._update_kernel = muon.decay_and_update_

    @staticmethod
    def _resolve_ns_device(ns_device: str | None) -> torch.device | None:
        """Return the Newton-Schulz device, or ``None`` to keep the storage device."""
        if ns_device is None:
            return None
        if ns_device != "accelerator":
            raise ValueError(
                f"ns_device must be 'accelerator' or None, got {ns_device!r}"
            )
        accelerator = torch.accelerator.current_accelerator(check_available=True)
        if accelerator is None:
            raise ValueError("ns_device='accelerator' requires an accelerator")
        return torch.device(accelerator.type, torch.accelerator.current_device_index())

    @overload
    def step(self, closure: None = None) -> None:
        ...

    @overload
    def step(self, closure: Callable[[], float]) -> float:
        ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._preflight_step()
        self._redistribution_runtime.run(
            self._bucket_plans,
            bucket_jobs=self._bucket_jobs,
            prepare=self._prepare_local,
            finalize=self._apply_update,
        )
        self._redistribution_runtime.release_buffers()
        return loss

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if self._param_groups_frozen:
            raise RuntimeError("DistMuon parameter groups are frozen")
        super().add_param_group(param_group)

    def _validate_groups(self) -> None:
        if len(self.param_groups) != 1:
            raise ValueError("DistMuon requires exactly one parameter group")
        for group_index, group in enumerate(self.param_groups):
            ns_steps = group["ns_steps"]
            coefficients = group["ns_coefficients"]
            if (
                group.get("fused")
                or group.get("foreach")
                or any(
                    not 0 <= group[name]
                    for name in ("lr", "weight_decay", "momentum", "eps")
                )
                or not isinstance(ns_steps, int)
                or not 0 <= ns_steps < 100
                or not _valid_ns_coefficients(coefficients, ns_steps)
                or group["adjust_lr_fn"]
                not in (None, "original", "match_rms_adamw", "spectral_unclamped")
            ):
                raise ValueError(f"unsupported DistMuon group {group_index}")

    def _validate_parameter_storage(self) -> torch.device:
        local_devices = set()
        for group in self.param_groups:
            for param in group["params"]:
                if not isinstance(param, DTensor):
                    raise TypeError("DistMuon requires DTensor parameters")
                local_device = param.to_local().device
                local_devices.add(local_device)
        if len(local_devices) != 1:
            raise ValueError("DistMuon requires one device per process")
        return local_devices.pop()

    def _build_parameter_compute_layouts(
        self,
        compute_sharding_by_fqn: Mapping[str, ComputeLayout],
    ) -> tuple[_ParameterComputeLayout, ...]:
        parameters = []
        seen_names = set()
        seen_params = set()
        for group_index, group in enumerate(self.param_groups):
            params = group["params"]
            names = group["param_names"]
            for fqn, param in zip(names, params, strict=True):
                if fqn in seen_names or id(param) in seen_params:
                    raise ValueError(f"duplicate Muon parameter {fqn!r}")
                seen_names.add(fqn)
                seen_params.add(id(param))
                parameters.append((group_index, fqn, param))

        compute_layouts = []
        for group_index, fqn, param in parameters:
            compute_layout = compute_sharding_by_fqn[fqn]
            resolved_transition = _resolve_storage_to_compute_transition(
                fqn,
                param,
                compute_layout,
            )
            compute_dtype = compute_layout.compute_dtype
            if compute_dtype is None:
                compute_dtype = param.dtype
            if compute_dtype is not torch.bfloat16:
                raise NotImplementedError(
                    f"{fqn!r} would compute in {compute_dtype}: DistMuon runs "
                    "Newton-Schulz in torch.bfloat16, set compute_dtype="
                    "torch.bfloat16 on its ComputeLayout"
                )
            compute_layouts.append(
                _ParameterComputeLayout(
                    fqn=fqn,
                    param=param,
                    group_index=group_index,
                    storage_mesh_ranks=_device_mesh_ranks(param.device_mesh),
                    storage_layout_signature=_storage_layout_signature(param),
                    local_storage_signature=_local_storage_signature(param.to_local()),
                    compute_sharding=resolved_transition.compute_sharding,
                    storage_to_compute_transition=resolved_transition.storage_to_compute_transition,
                    resolved_compute_layout_signature=(
                        resolved_transition.resolved_compute_layout_signature
                    ),
                    redistribution_storage_mesh_axes=(
                        resolved_transition.redistribution_storage_mesh_axes
                    ),
                    compute_dtype=compute_dtype,
                )
            )
        return tuple(compute_layouts)

    def _initialize_plan(
        self,
        compute_layouts: Sequence[_ParameterComputeLayout],
    ) -> None:
        ns_steps_by_group = tuple(group["ns_steps"] for group in self.param_groups)
        result = _build_bucket_plans(
            compute_layouts,
            self._specs,
            get_fqn=lambda item: item.fqn,
            get_storage_dtensor=lambda item: item.param,
            requires_redistribution=lambda item: (not item.storage_is_compute_ready),
            resolve_redistribution_plans=partial(
                _resolve_muon_redistribution_plans,
                ns_steps_by_group=ns_steps_by_group,
            ),
            get_compute_dtype=lambda item: item.compute_dtype,
        )

        def build_views(
            layout: _ParameterComputeLayout,
            compute_partition: _ParticipantPartition | None,
        ) -> tuple[_MatrixBatchView, ...]:
            if compute_partition is not None:
                regions = compute_partition.logical_regions
            elif type(layout.compute_sharding) is BlockShard:
                regions = (
                    _dtensor_storage_region_for_participant(
                        layout.param, layout.param.device_mesh.get_rank()
                    ),
                )
            else:
                local_shape = tuple(layout.param.to_local().shape)
                regions = (
                    _TensorRegion(
                        offsets=(0,) * len(local_shape),
                        shape=local_shape,
                    ),
                )
            return _matrix_batch_views_for_regions(layout.compute_sharding, regions)

        matrix_views_by_fqn = {}
        direction_row_scale_by_fqn = {}
        self._compute_batches = {}
        for bucket in result.plans:
            local = (
                bucket.items
                if isinstance(bucket, _LocalBucketPlan)
                else bucket.unredistributed_items
            )
            inputs = []
            for item in local:
                matrix_views_by_fqn[item.fqn] = build_views(item, None)
                tensor = item.param.to_local()
                inputs.append(_BatchInput(item, None, tensor.shape, tensor.dtype))
            if not isinstance(bucket, _LocalBucketPlan):
                routes = zip(
                    bucket.redistributed_items, bucket.redistribution_plans, strict=True
                )
                for index, (item, plan) in enumerate(routes):
                    partition = plan.compute_partition(bucket.group.local_participant)
                    matrix_views_by_fqn[item.fqn] = build_views(item, partition)
                    shape = torch.Size(partition.tensor_shape)
                    if shape.numel():
                        inputs.append(
                            _BatchInput(item, index, shape, bucket.compute_dtype)
                        )
                    row_scale = _direction_row_scale(
                        item, adjust_lr_fn=self._group(item)["adjust_lr_fn"]
                    )
                    if row_scale is not None:
                        direction_row_scale_by_fqn[item.fqn] = row_scale
            self._compute_batches[_bucket_key(bucket)] = _plan_compute_batches(
                inputs, matrix_views_by_fqn
            )
        self._bucket_plans = result.plans
        self._parameter_compute_layouts = result.ordered_items
        self._matrix_views_by_fqn = matrix_views_by_fqn
        self._direction_row_scale_by_fqn = direction_row_scale_by_fqn

    def _validate_plan_across_ranks(self) -> None:
        _validate_bucket_plans_across_ranks(
            self._bucket_plans,
            item_signature=self._plan_item_signature,
        )

    def _plan_item_signature(
        self, compute_layout: _ParameterComputeLayout
    ) -> tuple[Any, ...]:
        return (
            compute_layout.fqn,
            tuple(compute_layout.param.shape),
            tuple(compute_layout.param.stride()),
            str(compute_layout.param.dtype),
            compute_layout.param.to_local().device.type,
            compute_layout.storage_is_compute_ready,
            compute_layout.compute_sharding,
            compute_layout.resolved_compute_layout_signature,
            _device_mesh_ranks(compute_layout.param.device_mesh),
            tuple(map(str, compute_layout.param.placements)),
            self._group_signature(compute_layout),
        )

    def _group(self, compute_layout: _ParameterComputeLayout) -> dict[str, Any]:
        return self.param_groups[compute_layout.group_index]

    def _group_signature(
        self, compute_layout: _ParameterComputeLayout
    ) -> tuple[Any, ...]:
        group = self._group(compute_layout)
        return tuple(
            group[key]
            for key in (
                "lr",
                "weight_decay",
                "momentum",
                "nesterov",
                "ns_coefficients",
                "eps",
                "ns_steps",
                "adjust_lr_fn",
            )
        )

    def _preflight_step(self) -> None:
        """Fail the local worker before bucket communication on invalid input.

        TorchTitan's elastic launcher terminates peer workers after this error
        escapes. Do not add a validation collective to the optimizer hot path.
        """
        initialize_state = not self._first_step_validated
        missing_gradients = []
        changed_parameter_storage_fqn = None
        changed_gradient_storage_fqn = None
        gradients = [] if initialize_state else None
        for compute_layout in self._parameter_compute_layouts:
            if (
                changed_parameter_storage_fqn is None
                and compute_layout.storage_is_compute_ready
                and _local_storage_signature(compute_layout.param.to_local())
                != compute_layout.local_storage_signature
            ):
                changed_parameter_storage_fqn = compute_layout.fqn

            grad = compute_layout.param.grad
            if grad is None:
                missing_gradients.append(compute_layout.fqn)
            elif not isinstance(grad, DTensor) or not self._has_storage_layout(
                grad, compute_layout
            ):
                if changed_gradient_storage_fqn is None:
                    changed_gradient_storage_fqn = compute_layout.fqn
            elif gradients is not None:
                gradients.append((compute_layout, grad))

        if missing_gradients:
            raise RuntimeError(
                "DistMuon requires every configured gradient before "
                f"step(); missing gradients: {missing_gradients}"
            )
        if changed_parameter_storage_fqn is not None:
            raise RuntimeError(
                f"parameter local storage changed for "
                f"{changed_parameter_storage_fqn!r}; "
                "rebuild DistMuon"
            )
        if changed_gradient_storage_fqn is not None:
            raise RuntimeError(
                f"gradient storage layout changed for {changed_gradient_storage_fqn!r}"
            )

        if gradients is not None:
            for compute_layout, _grad in gradients:
                self._validate_momentum(compute_layout)

        # State creation happens only after every gradient and existing state
        # tensor has passed validation, so a deterministic input error cannot
        # partially update an earlier bucket.
        if gradients is not None:
            for compute_layout, grad in gradients:
                self._momentum(compute_layout, grad)
            self._first_step_validated = True

    @staticmethod
    def _has_storage_layout(
        tensor: DTensor, compute_layout: _ParameterComputeLayout
    ) -> bool:
        mesh_matches = (
            tensor.device_mesh is compute_layout.param.device_mesh
            or _device_mesh_ranks(tensor.device_mesh)
            == compute_layout.storage_mesh_ranks
        )
        return mesh_matches and (
            _storage_layout_signature(tensor) == compute_layout.storage_layout_signature
        )

    def _validate_momentum(self, compute_layout: _ParameterComputeLayout) -> None:
        momentum = self.state.get(compute_layout.param, {}).get("momentum_buffer")
        if momentum is None:
            return
        if not isinstance(momentum, DTensor) or not self._has_storage_layout(
            momentum, compute_layout
        ):
            raise RuntimeError(
                f"momentum storage layout changed for {compute_layout.fqn!r}"
            )

    def _momentum(
        self, compute_layout: _ParameterComputeLayout, grad: DTensor
    ) -> DTensor:
        state = self.state[compute_layout.param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(
                grad, memory_format=torch.preserve_format
            )
        return state["momentum_buffer"]

    def _local_gradient_and_momentum(
        self, compute_layout: _ParameterComputeLayout
    ) -> tuple[Tensor, Tensor, DTensor, dict[str, Any]]:
        grad = cast(DTensor, compute_layout.param.grad)
        momentum_state = cast(
            DTensor,
            self.state[compute_layout.param]["momentum_buffer"],
        )
        local_reference = compute_layout.param.to_local()
        if compute_layout.storage_is_compute_ready:
            local_reference = local_reference.detach()
        local_grad = grad.to_local().view_as(local_reference)
        local_momentum = momentum_state.to_local().view_as(local_reference)
        group = self._group(compute_layout)
        return local_grad, local_momentum, momentum_state, group

    def _prepare_local(
        self, compute_layout: _ParameterComputeLayout, out: Tensor
    ) -> None:
        grad, momentum, momentum_state, group = self._local_gradient_and_momentum(
            compute_layout
        )
        _prepare_muon_input(
            grad,
            momentum,
            momentum=group["momentum"],
            nesterov=group["nesterov"],
            out=out,
            kernel=self._momentum_kernel,
        )
        torch.autograd.graph.increment_version(momentum_state)

    def _compute_batch(self, batch: _ComputeBatch, packed: Tensor) -> None:
        # A DistMuon instance has a single group, device and NS schedule.
        group = self.param_groups[0]
        for call, direct in zip(batch.calls, batch.direct, strict=True):
            parts = [direct] if direct is not None else call
            matrices = [part.matrices(packed) for part in parts]
            inputs = matrices[0]
            if len(parts) > 1:
                matrices = [m.view(-1, *m.shape[-2:]) for m in matrices]
                inputs = torch.cat(matrices)
            result = _zeropower_via_newtonschulz(
                inputs,
                ns_coefficients=group["ns_coefficients"],
                ns_steps=group["ns_steps"],
                eps=group["eps"],
                normalizer=self._normalizer,
            )
            offset = 0
            for part, target in zip(parts, matrices, strict=True):
                target.copy_(
                    result
                    if len(parts) == 1
                    else result.narrow(0, offset, target.size(0))
                )
                offset += target.size(0)
                if part.reference is not None:
                    adjust = group["adjust_lr_fn"]
                    ref = _adjust_muon_learning_rate(1.0, adjust, part.reference)
                    ratio = _adjust_muon_learning_rate(1.0, adjust, target.shape[-2:])
                    if ratio != ref:
                        target.mul_(ratio / ref)
            del result, inputs

    def _apply_update(
        self, compute_layout: _ParameterComputeLayout, direction: Tensor
    ) -> None:
        group = self._group(compute_layout)
        local_param = compute_layout.param.to_local()
        if compute_layout.storage_is_compute_ready:
            local_param = local_param.detach()
        row_scale = self._direction_row_scale_by_fqn.get(compute_layout.fqn)
        if row_scale is not None:
            direction.mul_(row_scale)
        _apply_muon_update(
            local_param,
            direction,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            adjust_lr_fn=group["adjust_lr_fn"],
            compute_matrix_shape=compute_layout.lr_reference_shape,
            kernel=self._update_kernel,
        )
        torch.autograd.graph.increment_version(compute_layout.param)

    def _bucket_jobs(
        self,
        plan: _BucketPlan[_ParameterComputeLayout],
        work: _BucketWork[_ParameterComputeLayout] | None,
    ) -> tuple[list[_TensorJob], list[_TensorJob]]:
        ready, pending = [], []
        unpack = work.unpack if work is not None else None
        pack = work.pack if work is not None else None
        for batch in self._compute_batches[_bucket_key(plan)]:
            jobs = pending if batch.needs_exchange else ready
            jobs.append(
                _TensorJob(
                    (batch.nbytes,),
                    torch.uint8,
                    partial(batch.transfer, self._prepare_local, unpack),
                    partial(self._compute_batch, batch),
                    partial(batch.transfer, self._apply_update, pack),
                )
            )
        return ready, pending


@dataclass(frozen=True, slots=True)
class _MatrixBatchView:
    """A strided view into a contiguous compute tensor.

    Strides and offset are measured in elements, relative to the supplied tensor.
    """

    shape: torch.Size
    strides: tuple[int, ...]
    offset: int

    def view_as_matrix_batch(self, compute_tensor: Tensor) -> Tensor:
        """Return a zero-copy matrix-batch view of the compute tensor."""
        if not compute_tensor.is_contiguous():
            raise RuntimeError("matrix views require a contiguous compute tensor")
        end = self.offset
        if self.shape.numel():
            end += 1 + sum(
                (size - 1) * stride
                for size, stride in zip(self.shape, self.strides, strict=True)
            )
        if self.offset < 0 or end > compute_tensor.numel():
            raise RuntimeError(
                "compute tensor shape is inconsistent with its matrix view"
            )
        return compute_tensor.as_strided(
            self.shape,
            self.strides,
            storage_offset=compute_tensor.storage_offset() + self.offset,
        )


def _matrix_batch_views_from_shape(
    compute_shape: torch.Size,
    *,
    matrix_row_sizes: tuple[int, ...],
    logical_row_start: int,
) -> tuple[_MatrixBatchView, ...]:
    """Describe complete matrix batches in a logical parameter's row slice."""
    num_rows, matrix_columns = compute_shape
    matrix_row_stride = sum(matrix_row_sizes)
    position_row_offset = 0
    views = []
    for matrix_rows in matrix_row_sizes:
        # First occurrence of this pattern position within the local row slice.
        first_local_row = (position_row_offset - logical_row_start) % matrix_row_stride
        num_matrices = max(
            0, 1 + (num_rows - first_local_row - matrix_rows) // matrix_row_stride
        )
        if num_matrices:
            views.append(
                _MatrixBatchView(
                    shape=torch.Size((num_matrices, matrix_rows, matrix_columns)),
                    strides=(matrix_row_stride * matrix_columns, matrix_columns, 1),
                    offset=first_local_row * matrix_columns,
                )
            )
        position_row_offset += matrix_rows
    assert (
        sum(view.shape[0] * view.shape[1] for view in views) == num_rows
    ), "compute row boundaries must preserve complete matrices"
    return tuple(sorted(views, key=lambda view: view.offset))


# Limit the packed input, not the size or number of matrices in a parameter.
# A single larger input is processed intact.
_MAX_BATCH_BYTES = 1 << 30


@dataclass(slots=True)
class _BatchInput:
    item: _ParameterComputeLayout
    index: int | None
    shape: torch.Size
    dtype: torch.dtype
    start: int = 0
    end: int = 0

    def tensor(self, packed: Tensor) -> Tensor:
        return packed[self.start : self.end].view(self.dtype).view(self.shape)


@dataclass(frozen=True, slots=True)
class _MatrixPart:
    source: _BatchInput
    view: _MatrixBatchView
    reference: tuple[int, ...] | None

    def matrices(self, packed: Tensor) -> Tensor:
        return self.view.view_as_matrix_batch(self.source.tensor(packed))


def _direct_batch(parts: list[_MatrixPart]) -> _MatrixPart | None:
    """Reuse packed storage if the matrix views form a single strided batch."""
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    dtype = first.source.dtype
    rows, cols = first.view.shape[-2:]
    stride = first.view.strides[-3] if len(first.view.shape) > 2 else rows * cols
    start = first.source.start // dtype.itemsize + first.view.offset
    count = 0
    for part in parts:
        view = part.view
        n = math.prod(view.shape[:-2])
        if (
            part.reference != first.reference
            or part.source.dtype != dtype
            or part.source.start // dtype.itemsize + view.offset
            != start + count * stride
            or view.strides[-2:] != (cols, 1)
            or (n > 1 and view.strides[-3] != stride)
        ):
            return None
        count += n
    # Address the combined view relative to the first byte of the packed input.
    end = parts[-1].source.end
    shape = torch.Size((end // dtype.itemsize,))
    source = _BatchInput(first.source.item, None, shape, dtype, end=end)
    return _MatrixPart(
        source,
        _MatrixBatchView(torch.Size((count, rows, cols)), (stride, cols, 1), start),
        first.reference,
    )


class _ComputeBatch:
    def __init__(
        self,
        inputs: list[_BatchInput],
        needs_exchange: bool,
        views: Mapping[str, tuple[_MatrixBatchView, ...]],
    ) -> None:
        self.inputs = inputs
        self.nbytes = inputs[-1].end
        self.needs_exchange = needs_exchange
        by_shape: dict[torch.Size, list[_MatrixPart]] = {}
        for src in inputs:
            reference = src.item.lr_reference_shape if src.index is None else None
            for view in views[src.item.fqn]:
                if view.shape.numel():
                    by_shape.setdefault(view.shape[-2:], []).append(
                        _MatrixPart(src, view, reference)
                    )
        self.calls = list(by_shape.values())
        self.direct = [_direct_batch(parts) for parts in self.calls]

    def transfer(
        self,
        local: Callable[[_ParameterComputeLayout, Tensor], None],
        remote: Callable[[int, Tensor], None] | None,
        packed: Tensor,
    ) -> None:
        for source in self.inputs:
            tensor = source.tensor(packed)
            if source.index is None:
                local(source.item, tensor)
            else:
                assert remote is not None
                remote(source.index, tensor)


def _bucket_key(plan: _BucketPlan[_ParameterComputeLayout]) -> str:
    if isinstance(plan, _LocalBucketPlan):
        return plan.items[0].fqn
    return plan.redistributed_items[0].fqn


def _plan_compute_batches(
    inputs: list[_BatchInput],
    views: Mapping[str, tuple[_MatrixBatchView, ...]],
) -> list[_ComputeBatch]:
    """Group original views after bucket ownership and communication are fixed."""
    shapes = {
        src.item.fqn: tuple(v.shape[-2:] for v in views[src.item.fqn]) for src in inputs
    }
    # Local inputs sharing any shape (even transitively) with a received
    # input must wait for it. Independent work can overlap communication.
    pending = {src.item.fqn for src in inputs if src.index is not None}
    while pending:
        remote_shapes = {shape for name in pending for shape in shapes[name]}
        linked = {
            name for name, dims in shapes.items() if not remote_shapes.isdisjoint(dims)
        }
        if linked <= pending:
            break
        pending.update(linked)

    batches = []
    for needs_exchange in (False, True):
        phase = [src for src in inputs if (src.item.fqn in pending) == needs_exchange]
        phase.sort(key=lambda src: shapes[src.item.fqn])
        group: list[_BatchInput] = []
        for src in phase:
            nbytes = src.shape.numel() * src.dtype.itemsize
            start = (group[-1].end + 15) // 16 * 16 if group else 0
            if group and start + nbytes > _MAX_BATCH_BYTES:
                batches.append(_ComputeBatch(group, needs_exchange, views))
                group, start = [], 0
            src.start = start
            src.end = start + nbytes
            group.append(src)
        if group:
            batches.append(_ComputeBatch(group, needs_exchange, views))
    return batches


def _matrix_batch_views_for_regions(
    compute_sharding: _ResolvedComputeSharding,
    regions: Sequence[_TensorRegion],
) -> tuple[_MatrixBatchView, ...]:
    """Preserve each chunk's NS batches when packing several chunks on a rank."""
    views = []
    packed_offset = 0
    for region in regions:
        if not region.numel:
            continue
        shape = torch.Size(region.shape)
        if type(compute_sharding) is BlockShard:
            chunk_views = _matrix_batch_views_from_shape(
                shape,
                matrix_row_sizes=compute_sharding.block_sizes,
                logical_row_start=region.offsets[0],
            )
        else:
            chunk_views = (
                _MatrixBatchView(
                    shape=shape,
                    strides=tuple(
                        math.prod(shape[dim + 1 :]) for dim in range(len(shape))
                    ),
                    offset=0,
                ),
            )
        views.extend(
            _MatrixBatchView(
                shape=view.shape,
                strides=view.strides,
                offset=packed_offset + view.offset,
            )
            for view in chunk_views
        )
        packed_offset += region.numel
    return tuple(views)


def _validate_matrix_batch_storage_placements(
    fqn: str,
    param: DTensor,
) -> None:
    """Validate placements supported by matrix-batch storage."""
    for mesh_axis_size, placement in zip(
        param.device_mesh.shape,
        param.placements,
        strict=True,
    ):
        if mesh_axis_size == 1 or type(placement) is Replicate:
            continue
        if type(placement) not in (Shard, _StridedShard):
            raise ValueError(
                f"Muon parameter {fqn!r} with matrix-batch storage "
                "requires Shard, _StridedShard, or Replicate placements"
            )
        sharded_placement = cast(Shard | _StridedShard, placement)
        if sharded_placement.dim % param.ndim != 0:
            raise ValueError(
                f"Muon parameter {fqn!r} with matrix-batch storage "
                "requires shards along tensor dimension 0"
            )


def _row_intervals_by_mesh_axis_coordinate(
    num_rows: int,
    sharding: _AxisComputeSharding,
    *,
    mesh_axis_size: int,
) -> tuple[tuple[int, int], ...]:
    """Resolve the global rows owned by each mesh-axis coordinate.

    Placement names alone do not show whether communication is needed:
    ``Shard(0)`` and ``BlockShard(0, (R,))`` may own the same rows when shard
    boundaries align, or different rows when a storage shard splits a block.
    Comparing these intervals distinguishes a local view from redistribution.
    """
    if type(sharding) is Replicate:
        return ((0, num_rows),) * mesh_axis_size

    if type(sharding) is BlockShard:
        assert sharding.dim == 0
        num_sharding_units = sharding.num_blocks(num_rows)
    else:
        assert type(sharding) is Shard and sharding.dim == 0
        num_sharding_units = num_rows

    intervals = []
    for axis_coordinate in range(mesh_axis_size):
        local_num_units, unit_offset = Shard.local_shard_size_and_offset(
            num_sharding_units,
            mesh_axis_size,
            axis_coordinate,
        )
        if type(sharding) is BlockShard:
            start = sharding.block_start(unit_offset)
            end = sharding.block_start(unit_offset + local_num_units)
        else:
            start, end = unit_offset, unit_offset + local_num_units
        intervals.append((start, end))
    return tuple(intervals)


def _resolve_storage_to_compute_redistribution_requirement(
    fqn: str,
    param: DTensor,
    block_shard: BlockShard | None,
    target_sharding_by_storage_mesh_axis: Mapping[int, _AxisComputeSharding],
    declared_storage_mesh_axes: Sequence[int],
) -> tuple[int, ...]:
    """Compare actual storage with the target compute tensor."""
    if block_shard is None:
        changed_storage_mesh_axes = []
        mesh_axis_names = param.device_mesh.mesh_dim_names
        assert mesh_axis_names is not None
        for storage_mesh_axis in sorted(declared_storage_mesh_axes):
            source_sharding = _normalize_storage_placement(
                param.placements[storage_mesh_axis],
                ndim=param.ndim,
                mesh_axis_size=param.device_mesh.size(storage_mesh_axis),
            )
            if type(source_sharding) is _UnsupportedStoragePlacement:
                raise NotImplementedError(
                    f"Muon parameter {fqn!r} has unsupported storage placement "
                    f"{source_sharding.type_name!r} "
                    f"({source_sharding.representation}) on mesh axis "
                    f"{mesh_axis_names[storage_mesh_axis]!r}"
                )
            target_sharding = target_sharding_by_storage_mesh_axis.get(
                storage_mesh_axis
            )
            if target_sharding is not None and source_sharding != target_sharding:
                changed_storage_mesh_axes.append(storage_mesh_axis)
        redistribution_storage_mesh_axes = tuple(changed_storage_mesh_axes)
    else:
        mesh_axis_names = param.device_mesh.mesh_dim_names
        assert mesh_axis_names is not None
        active_block_shard_mesh_axes = tuple(
            storage_mesh_axis
            for storage_mesh_axis, target_sharding in (
                target_sharding_by_storage_mesh_axis.items()
            )
            if type(target_sharding) is BlockShard
            and param.device_mesh.size(storage_mesh_axis) > 1
        )
        nonreplicated_other_mesh_axes = []
        for storage_mesh_axis, placement in enumerate(param.placements):
            if storage_mesh_axis in active_block_shard_mesh_axes:
                continue
            storage_sharding = _normalize_storage_placement(
                placement,
                ndim=param.ndim,
                mesh_axis_size=param.device_mesh.size(storage_mesh_axis),
            )
            if type(storage_sharding) is not Replicate:
                nonreplicated_other_mesh_axes.append(mesh_axis_names[storage_mesh_axis])
        if nonreplicated_other_mesh_axes:
            if not active_block_shard_mesh_axes:
                raise NotImplementedError(
                    f"Muon parameter {fqn!r} matrix-batch compute requires an "
                    "active BlockShard target for every non-replicated storage "
                    f"mesh axis; non-replicated axes: {nonreplicated_other_mesh_axes}"
                )
            raise NotImplementedError(
                f"Muon parameter {fqn!r} matrix-batch compute requires every "
                "non-replicated storage mesh axis to use BlockShard; "
                f"non-replicated axes: {nonreplicated_other_mesh_axes}"
            )

        if len(active_block_shard_mesh_axes) != 1 or (
            type(param.placements[active_block_shard_mesh_axes[0]]) is _StridedShard
        ):
            # Several axes, or strided rows that never match sequential compute
            # blocks, always redistribute over every active axis.
            redistribution_storage_mesh_axes = active_block_shard_mesh_axes
        else:
            redistribution_storage_mesh_axis = active_block_shard_mesh_axes[0]
            storage_sharding = cast(
                Replicate | Shard,
                _normalize_storage_placement(
                    param.placements[redistribution_storage_mesh_axis],
                    ndim=param.ndim,
                    mesh_axis_size=param.device_mesh.size(
                        redistribution_storage_mesh_axis
                    ),
                ),
            )
            compute_sharding = target_sharding_by_storage_mesh_axis[
                redistribution_storage_mesh_axis
            ]
            assert type(compute_sharding) is BlockShard
            mesh_axis_size = param.device_mesh.size(redistribution_storage_mesh_axis)
            storage_intervals = _row_intervals_by_mesh_axis_coordinate(
                param.shape[0],
                storage_sharding,
                mesh_axis_size=mesh_axis_size,
            )
            compute_intervals = _row_intervals_by_mesh_axis_coordinate(
                param.shape[0],
                compute_sharding,
                mesh_axis_size=mesh_axis_size,
            )
            redistribution_storage_mesh_axes = (
                ()
                if storage_intervals == compute_intervals
                else (redistribution_storage_mesh_axis,)
            )

    return redistribution_storage_mesh_axes


@dataclass(frozen=True, slots=True)
class _ParameterComputeLayout:
    fqn: str
    param: DTensor
    group_index: int
    storage_mesh_ranks: tuple[int, ...]
    storage_layout_signature: tuple[Any, ...]
    local_storage_signature: tuple[Any, ...]
    compute_sharding: _ResolvedComputeSharding
    storage_to_compute_transition: _StorageToComputeTransition
    resolved_compute_layout_signature: tuple[Any, ...]
    redistribution_storage_mesh_axes: tuple[int, ...]
    compute_dtype: torch.dtype

    @property
    def lr_reference_shape(self) -> tuple[int, ...]:
        """Return the same LR reference shape on every rank."""
        if type(self.compute_sharding) is BlockShard:
            return (sum(self.compute_sharding.block_sizes), self.param.shape[-1])
        return self.param.shape[-2:]

    @property
    def storage_is_compute_ready(self) -> bool:
        return isinstance(
            self.storage_to_compute_transition, _NoRedistributionTransition
        )


@dataclass(frozen=True, slots=True)
class _NoRedistributionTransition:
    pass


@dataclass(frozen=True, slots=True)
class _RedistributionTransition:
    pass


_StorageToComputeTransition = _NoRedistributionTransition | _RedistributionTransition


# A per-mesh-axis compute sharding takes three successive forms while
# ``ComputeLayout`` resolves. The layout itself declares ``Owned``,
# ``Replicate``, ``Shard``, or ``BlockShard`` on each axis it names.

# Lowered: ``shard_order_by_tensor_dim`` has become DTensor placements, so an
# axis the layout applies later than storage-mesh order is now
# ``_StridedShard``. ``Owned`` passes through that lowering untouched.
_LoweredComputeSharding = Owned | Replicate | Shard | _StridedShard | BlockShard

# Per axis: ``Owned`` axes have been split out and are tracked separately, so
# every remaining axis carries a tensor sharding. ``BlockShard`` stays explicit.
_AxisComputeSharding = Replicate | Shard | _StridedShard | BlockShard

# Resolved: ``BlockShard`` retains its matrix boundaries for the planner.
_ResolvedComputeSharding = Owned | Replicate | Shard | BlockShard


@dataclass(frozen=True, slots=True)
class _UnsupportedStoragePlacement:
    type_name: str
    representation: str


@dataclass(frozen=True, slots=True)
class _ResolvedStorageToComputeTransition:
    compute_sharding: _ResolvedComputeSharding
    storage_to_compute_transition: _StorageToComputeTransition
    resolved_compute_layout_signature: tuple[Any, ...]
    redistribution_storage_mesh_axes: tuple[int, ...] = ()


def _resolve_muon_redistribution_plans(
    contexts: tuple[_BucketPlanningContext[_ParameterComputeLayout], ...],
    *,
    ns_steps_by_group: Sequence[int],
) -> tuple[tuple[_RedistributionPlan | None, ...], ...]:
    """Compile fixed compute geometry into rank assignments and exact routes."""
    cumulative_loads_by_participants: dict[tuple[int, ...], tuple[int, ...]] = {}
    plans_by_spec: dict[tuple[Any, ...], _RedistributionPlan] = {}
    bucket_plans = []
    for context in contexts:
        participants = context.group.participants
        initial_loads = cumulative_loads_by_participants.setdefault(
            participants, (0,) * len(participants)
        )
        domains = tuple(
            None
            if layout.storage_is_compute_ready
            else _dtensor_storage_regions(
                layout.param,
                participants,
                required_storage_mesh_axes=layout.redistribution_storage_mesh_axes,
            )
            for layout in context.items
        )
        compute_regions, cumulative_loads = _assign_balanced_compute_regions(
            context.items,
            domains,
            group=context.group,
            cumulative_loads=initial_loads,
            ns_steps_by_group=ns_steps_by_group,
        )
        cumulative_loads_by_participants[participants] = cumulative_loads
        plans = []
        for domain, regions in zip(domains, compute_regions, strict=True):
            if domain is None:
                plans.append(None)
                continue
            logical_shape, storage_regions = domain
            spec = (participants, domain, regions)
            if spec not in plans_by_spec:
                plans_by_spec[spec] = _build_region_redistribution_plan(
                    storage_regions,
                    regions,
                    participants=participants,
                    logical_shape=logical_shape,
                )
            plans.append(plans_by_spec[spec])
        bucket_plans.append(tuple(plans))
    return tuple(bucket_plans)


@dataclass(frozen=True, slots=True)
class _ComputeJob:
    """An unchanged compute chunk whose execution rank can be selected."""

    cost: int
    num_bytes: int
    item_index: int
    region: _TensorRegion
    stored_numel_by_position: tuple[int, ...]
    stable_key: tuple[str, int]


def _compute_chunk_regions(
    compute_sharding: _ResolvedComputeSharding,
    logical_shape: tuple[int, ...],
    *,
    num_participants: int,
) -> tuple[_TensorRegion, ...]:
    """Keep the original contiguous chunks, independently of their owners."""
    if type(compute_sharding) is Owned:
        intervals = ((0, logical_shape[0]),)
    else:
        assert isinstance(compute_sharding, (Shard, BlockShard))
        intervals = _row_intervals_by_mesh_axis_coordinate(
            logical_shape[0],
            compute_sharding,
            mesh_axis_size=num_participants,
        )
    return tuple(
        _TensorRegion(
            offsets=(start,) + (0,) * (len(logical_shape) - 1),
            shape=(end - start, *logical_shape[1:]),
        )
        for start, end in intervals
        if end > start
    )


def _compute_ready_costs(
    compute_layout: _ParameterComputeLayout,
    participants: tuple[int, ...],
    ns_steps: int,
) -> dict[int, int]:
    """Cost fixed work using DTensor's complete local storage geometry."""
    param = compute_layout.param
    costs = {}
    for participant in participants:
        # DTensor resolves repeated and strided storage shardings, unlike the
        # contiguous-region transport domain used for redistributed parameters.
        local_shape, global_offsets = _compute_local_shape_and_global_offset(
            param.shape,
            param.device_mesh.shape,
            _device_mesh_coordinate(param.device_mesh, participant),
            param.placements,
        )
        views = _matrix_batch_views_for_regions(
            compute_layout.compute_sharding,
            (_TensorRegion(offsets=global_offsets, shape=local_shape),),
        )
        costs[participant] = sum(
            _estimate_muon_compute_cost(view.shape, ns_steps) for view in views
        )
    return costs


def _assign_balanced_compute_regions(
    compute_layouts: Sequence[_ParameterComputeLayout],
    domains: Sequence[_DTensorStorageDomain | None],
    *,
    group: _RedistributionGroup,
    cumulative_loads: Sequence[int],
    ns_steps_by_group: Sequence[int],
) -> tuple[tuple[tuple[_ComputeRegionMapping, ...], ...], tuple[int, ...]]:
    """Balance complete compute chunks against fixed work in one bucket.

    Any number of a parameter's chunks can share a participant. Each chunk
    retains its original matrix batches; packing does not merge NS calls.
    Current-bucket cost takes priority, then elements the rank already
    stores, then bytes, then earlier bucket cost. Entirely local buckets
    bypass redistribution planning.
    """
    participants = group.participants
    num_participants = len(participants)
    position_of = {
        participant: position for position, participant in enumerate(participants)
    }
    bucket_loads = [0] * num_participants
    jobs = []
    for index, (layout, domain) in enumerate(
        zip(compute_layouts, domains, strict=True)
    ):
        ns_steps = ns_steps_by_group[layout.group_index]
        if layout.storage_is_compute_ready:
            for participant, cost in _compute_ready_costs(
                layout, participants, ns_steps
            ).items():
                bucket_loads[position_of[participant]] += cost
            continue
        assert domain is not None
        logical_shape, storage_regions = domain
        for chunk_index, region in enumerate(
            _compute_chunk_regions(
                layout.compute_sharding,
                logical_shape,
                num_participants=num_participants,
            )
        ):
            if not region.numel:
                continue
            views = _matrix_batch_views_for_regions(layout.compute_sharding, (region,))
            stored_numel = [0] * num_participants
            for holders, storage_region in storage_regions:
                intersection = _tensor_region_intersection(storage_region, region)
                if intersection is not None:
                    for holder in holders:
                        stored_numel[position_of[holder]] += intersection.numel
            jobs.append(
                _ComputeJob(
                    cost=sum(
                        _estimate_muon_compute_cost(view.shape, ns_steps)
                        for view in views
                    ),
                    num_bytes=region.numel * layout.param.element_size(),
                    item_index=index,
                    region=region,
                    stored_numel_by_position=tuple(stored_numel),
                    stable_key=(layout.fqn, chunk_index),
                )
            )

    loads = [
        (load, 0, cumulative_loads[position] + load)
        for position, load in enumerate(bucket_loads)
    ]
    assignments: list[list[_ComputeRegionMapping]] = [[] for _layout in compute_layouts]
    for job in sorted(
        jobs, key=lambda entry: (-entry.cost, -entry.num_bytes, entry.stable_key)
    ):
        *_key, position = min(
            (load, -stored_numel, num_bytes, cumulative, position)
            for position, ((load, num_bytes, cumulative), stored_numel) in enumerate(
                zip(loads, job.stored_numel_by_position, strict=True)
            )
        )
        assignments[job.item_index].append((participants[position], job.region))
        load, num_bytes, cumulative = loads[position]
        loads[position] = (
            load + job.cost,
            num_bytes + job.num_bytes,
            cumulative + job.cost,
        )

    updated_cumulative_loads = [cumulative for _load, _num_bytes, cumulative in loads]
    return (
        tuple(
            tuple(sorted(regions, key=lambda entry: entry[1].offsets))
            for regions in assignments
        ),
        tuple(updated_cumulative_loads),
    )


def _estimate_muon_compute_cost(
    matrix_shape: torch.Size | tuple[int, ...],
    ns_steps: int,
) -> int:
    *batch_shape, rows, columns = matrix_shape
    num_matrices = math.prod(batch_shape)
    short_dim, long_dim = sorted((rows, columns))
    # Each NS step has two s^2 * l matmuls and one s^3 matmul.
    return num_matrices * ns_steps * short_dim * short_dim * (2 * long_dim + short_dim)


def _lower_shard_order_to_strided_shards(
    param: DTensor,
    compute_layout: ComputeLayout,
    storage_axis_by_name: Mapping[str, int],
    shardings_by_storage_mesh_axis: Mapping[int, _LoweredComputeSharding],
) -> dict[int, _LoweredComputeSharding]:
    """Encode a declared shard order as DTensor placements.

    DTensor applies same-dimension shard axes in storage-mesh order, so an axis
    that the compute layout applies later than that default becomes a
    ``_StridedShard`` whose split factor is the product of the mesh sizes of the
    axes it now follows but that sit to its right in the storage mesh. Axes the
    layout declares for other mesh variants are absent here and drop out of the
    order.
    """
    lowered_shardings = dict(shardings_by_storage_mesh_axis)
    for tensor_dim, axis_names in compute_layout.shard_order_by_tensor_dim.items():
        ordered_mesh_axes = [
            storage_axis_by_name[axis_name]
            for axis_name in axis_names
            if axis_name in storage_axis_by_name
        ]
        for order_index, storage_mesh_axis in enumerate(ordered_mesh_axes):
            split_factor = math.prod(
                param.device_mesh.size(preceding_mesh_axis)
                for preceding_mesh_axis in ordered_mesh_axes[:order_index]
                if preceding_mesh_axis > storage_mesh_axis
            )
            if split_factor > 1:
                lowered_shardings[storage_mesh_axis] = _StridedShard(
                    tensor_dim, split_factor=split_factor
                )
    return lowered_shardings


def _validate_shard_order_compute_targets(
    fqn: str,
    param: DTensor,
    target_sharding_by_storage_mesh_axis: Mapping[int, _AxisComputeSharding],
    owned_storage_mesh_axes: Sequence[int],
) -> None:
    """Reject declared shard orders that DistMuon cannot lower to a transport plan.

    DistMuon supports reordering a mesh axis behind exactly one later mesh axis
    that shards the same tensor dimension, because that axis is the one whose
    storage ownership the redistribution preserves.
    """
    mesh_axis_names = param.device_mesh.mesh_dim_names
    assert mesh_axis_names is not None
    owned_axis_set = set(owned_storage_mesh_axes)
    for (
        storage_mesh_axis,
        target_sharding,
    ) in target_sharding_by_storage_mesh_axis.items():
        if type(target_sharding) is not _StridedShard:
            continue
        target_dim = _normalize_dim(target_sharding.dim, param.ndim)
        rightward_shard_axes = []
        for rightward_mesh_axis in range(
            storage_mesh_axis + 1,
            param.device_mesh.ndim,
        ):
            if rightward_mesh_axis in owned_axis_set:
                continue
            rightward_sharding = target_sharding_by_storage_mesh_axis.get(
                rightward_mesh_axis
            )
            if rightward_sharding is None:
                rightward_sharding = _normalize_storage_placement(
                    param.placements[rightward_mesh_axis],
                    ndim=param.ndim,
                    mesh_axis_size=param.device_mesh.size(rightward_mesh_axis),
                )
            if (
                type(rightward_sharding) is Shard
                and _normalize_dim(rightward_sharding.dim, param.ndim) == target_dim
            ):
                rightward_shard_axes.append(rightward_mesh_axis)

        if len(rightward_shard_axes) != 1:
            raise ValueError(
                f"Muon parameter {fqn!r} orders mesh axis "
                f"{mesh_axis_names[storage_mesh_axis]!r} after another axis on "
                f"tensor dimension {target_dim}; DistMuon requires exactly one "
                "later mesh axis to shard that dimension"
            )
        preserved_mesh_axis_size = param.device_mesh.size(rightward_shard_axes[0])
        if target_sharding.split_factor != preserved_mesh_axis_size:
            raise ValueError(
                f"Muon parameter {fqn!r} must order mesh axis "
                f"{mesh_axis_names[storage_mesh_axis]!r} directly after "
                f"{mesh_axis_names[rightward_shard_axes[0]]!r} on tensor "
                f"dimension {target_dim}; DistMuon does not support ordering it "
                "after further mesh axes"
            )


def _is_shard_on_dim(placement: object, dim: int, ndim: int) -> bool:
    """Exact ``Shard`` (not ``_StridedShard``) on normalized tensor dimension."""
    return type(placement) is Shard and placement.dim % ndim == dim


def _resolve_storage_to_compute_transition(
    fqn: str,
    param: DTensor,
    compute_layout: ComputeLayout,
) -> _ResolvedStorageToComputeTransition:
    """Validate one storage layout and resolve its concrete compute transition."""
    local = param.to_local()
    if param.ndim < 2:
        raise ValueError(
            f"Muon parameter {fqn!r} compute shape "
            f"{tuple(param.shape)} must be a matrix or matrix batch"
        )
    if torch.is_complex(param) or not local.is_contiguous():
        _raise_unsupported_layout(fqn)

    mesh_axis_names = param.device_mesh.mesh_dim_names
    if mesh_axis_names is None:
        raise ValueError(
            f"Muon parameter {fqn!r} requires a storage mesh with named axes"
        )
    storage_axis_by_name = {
        axis_name: storage_mesh_axis
        for storage_mesh_axis, axis_name in enumerate(mesh_axis_names)
    }
    applicable_compute_shardings_by_storage_mesh_axis: dict[
        int, _LoweredComputeSharding
    ] = {
        storage_axis_by_name[axis_name]: sharding
        for axis_name, sharding in compute_layout.shardings_by_mesh_axis.items()
        if axis_name in storage_axis_by_name
    }
    if not applicable_compute_shardings_by_storage_mesh_axis:
        declared_axes = sorted(compute_layout.shardings_by_mesh_axis)
        raise ValueError(
            f"Muon compute layout for parameter {fqn!r} declares no axis in "
            f"storage mesh {list(mesh_axis_names)}; declared axes: {declared_axes}"
        )
    applicable_compute_shardings_by_storage_mesh_axis = (
        _lower_shard_order_to_strided_shards(
            param,
            compute_layout,
            storage_axis_by_name,
            applicable_compute_shardings_by_storage_mesh_axis,
        )
    )

    applicable_owned_storage_mesh_axes = tuple(
        storage_mesh_axis
        for storage_mesh_axis, sharding in (
            applicable_compute_shardings_by_storage_mesh_axis.items()
        )
        if type(sharding) is Owned
    )

    # Unit mesh axes normalize to Replicate but retain their declared blocks.
    block_shards = tuple(
        sharding
        for sharding in applicable_compute_shardings_by_storage_mesh_axis.values()
        if type(sharding) is BlockShard
    )
    block_shard = None
    if block_shards:
        if param.ndim != 2:
            raise ValueError(
                f"Muon parameter {fqn!r} BlockShard currently requires a "
                f"2D row-concatenated parameter; got shape {tuple(param.shape)}"
            )
        normalized_dims = tuple(
            _normalize_dim(sharding.dim, param.ndim) for sharding in block_shards
        )
        if any(dim != 0 for dim in normalized_dims):
            raise ValueError(
                f"Muon parameter {fqn!r} matrix-batch BlockShard must shard "
                "tensor dimension 0"
            )
        block_sizes = block_shards[0].block_sizes
        if any(sharding.block_sizes != block_sizes for sharding in block_shards):
            raise ValueError(
                f"Muon parameter {fqn!r} must use the same BlockShard block sizes "
                "across mesh axes"
            )
        block_shard = BlockShard(dim=0, block_sizes=block_sizes)
        if block_shard.num_blocks(param.shape[0]) == 0:
            raise ValueError(
                f"Muon parameter {fqn!r} requires at least one matrix block"
            )
        _validate_matrix_batch_storage_placements(fqn, param)
        if applicable_owned_storage_mesh_axes:
            raise ValueError(
                f"Muon owned compute for parameter {fqn!r} requires a 2D matrix"
            )
        shard_axes = [
            mesh_axis_names[storage_mesh_axis]
            for storage_mesh_axis, sharding in (
                applicable_compute_shardings_by_storage_mesh_axis.items()
            )
            if type(sharding) in (Shard, _StridedShard)
        ]
        if shard_axes:
            raise ValueError(
                f"Muon parameter {fqn!r} with matrix-batch compute requires "
                f"BlockShard instead of Shard on mesh axes {shard_axes}"
            )

    replicated_axes = [
        mesh_axis_names[storage_mesh_axis]
        for storage_mesh_axis, sharding in (
            applicable_compute_shardings_by_storage_mesh_axis.items()
        )
        if type(sharding) is Replicate
    ]
    if replicated_axes:
        raise NotImplementedError(
            f"Muon parameter {fqn!r} requests explicit replicated compute on "
            f"mesh axes {replicated_axes}; replicated compute is not implemented"
        )

    normalized_target_sharding_by_storage_mesh_axis: dict[
        int, _AxisComputeSharding
    ] = {}
    declared_shard_dims = []
    for (
        storage_mesh_axis,
        sharding,
    ) in applicable_compute_shardings_by_storage_mesh_axis.items():
        if type(sharding) is Owned:
            continue
        placement = cast(_AxisComputeSharding, sharding)
        if type(placement) is Shard:
            declared_shard_dims.append(_normalize_dim(placement.dim, param.ndim))
        elif type(placement) is _StridedShard:
            declared_shard_dims.append(_normalize_dim(placement.dim, param.ndim))
        elif type(placement) is BlockShard:
            declared_shard_dims.append(0)
        target_sharding = _normalize_compute_placement(
            placement,
            ndim=param.ndim,
            mesh_axis_size=param.device_mesh.size(storage_mesh_axis),
        )
        normalized_target_sharding_by_storage_mesh_axis[
            storage_mesh_axis
        ] = target_sharding

    _validate_shard_order_compute_targets(
        fqn,
        param,
        normalized_target_sharding_by_storage_mesh_axis,
        applicable_owned_storage_mesh_axes,
    )
    changed_storage_mesh_axes = _resolve_storage_to_compute_redistribution_requirement(
        fqn,
        param,
        block_shard,
        normalized_target_sharding_by_storage_mesh_axis,
        tuple(applicable_compute_shardings_by_storage_mesh_axis),
    )
    active_owned_storage_mesh_axes = tuple(
        storage_mesh_axis
        for storage_mesh_axis in applicable_owned_storage_mesh_axes
        if param.device_mesh.size(storage_mesh_axis) > 1
    )
    transport_mesh_axes = tuple(
        sorted(set(changed_storage_mesh_axes).union(active_owned_storage_mesh_axes))
    )
    if len(transport_mesh_axes) == 1 and block_shard is None:
        (transport_mesh_axis,) = transport_mesh_axes
        # The transport turns each rank's matrix rows into whole matrices of
        # the batch.
        rows_become_whole_matrices = _is_shard_on_dim(
            param.placements[transport_mesh_axis], param.ndim - 2, param.ndim
        ) and _is_shard_on_dim(
            normalized_target_sharding_by_storage_mesh_axis.get(transport_mesh_axis),
            0,
            param.ndim,
        )
        # A later mesh axis that keeps Shard(0) storage owns the outer batch
        # chunks (e.g. ep). Undeclared, Shard(0) nests in mesh order, putting
        # the transport axis outside it and contradicting the storage layout.
        preserved_batch_shard_axis = next(
            (
                axis
                for axis in range(transport_mesh_axis + 1, len(param.placements))
                if _is_shard_on_dim(param.placements[axis], 0, param.ndim)
            ),
            None,
        )
        if rows_become_whole_matrices and preserved_batch_shard_axis is not None:
            preserved_axis_name = mesh_axis_names[preserved_batch_shard_axis]
            transport_axis_name = mesh_axis_names[transport_mesh_axis]
            raise ValueError(
                f"Muon parameter {fqn!r} must declare "
                "shard_order_by_tensor_dim={0: "
                f"({preserved_axis_name!r}, {transport_axis_name!r})}} "
                f"when preserving Shard(0) on mesh axis {preserved_axis_name!r}"
            )

    transport_axis_set = set(transport_mesh_axes)
    for storage_mesh_axis, placement in enumerate(param.placements):
        source_sharding = _normalize_storage_placement(
            placement,
            ndim=param.ndim,
            mesh_axis_size=param.device_mesh.size(storage_mesh_axis),
        )
        if type(source_sharding) is _UnsupportedStoragePlacement:
            raise NotImplementedError(
                f"Muon parameter {fqn!r} cannot redistribute storage "
                f"placement {source_sharding.representation} on mesh axis "
                f"{mesh_axis_names[storage_mesh_axis]!r}"
            )
        if storage_mesh_axis in transport_axis_set:
            continue
        target_sharding = normalized_target_sharding_by_storage_mesh_axis.get(
            storage_mesh_axis,
            source_sharding,
        )
        if block_shard is not None and type(target_sharding) is BlockShard:
            continue
        if target_sharding != source_sharding:
            raise ValueError(
                f"Muon parameter {fqn!r} changed mesh axis "
                f"{mesh_axis_names[storage_mesh_axis]!r} outside its "
                "optimizer transport group"
            )

    resolved_target_signature = []
    resolved_shard_dims = []
    owned_axis_set = set(applicable_owned_storage_mesh_axes)
    for storage_mesh_axis, axis_name in enumerate(mesh_axis_names):
        if storage_mesh_axis in owned_axis_set:
            target_sharding: (
                Owned | _AxisComputeSharding | _UnsupportedStoragePlacement
            ) = Owned()
        elif storage_mesh_axis in normalized_target_sharding_by_storage_mesh_axis:
            target_sharding = normalized_target_sharding_by_storage_mesh_axis[
                storage_mesh_axis
            ]
        else:
            target_sharding = _normalize_storage_placement(
                param.placements[storage_mesh_axis],
                ndim=param.ndim,
                mesh_axis_size=param.device_mesh.size(storage_mesh_axis),
            )
        if type(target_sharding) is _UnsupportedStoragePlacement:
            raise NotImplementedError(
                f"Muon parameter {fqn!r} has unsupported compute placement "
                f"{target_sharding.type_name!r} "
                f"({target_sharding.representation}) on mesh axis {axis_name!r}"
            )
        resolved_target_signature.append((axis_name, target_sharding))
        if type(target_sharding) is Shard:
            resolved_shard_dims.append(target_sharding.dim)
        elif type(target_sharding) is _StridedShard:
            resolved_shard_dims.append(target_sharding.dim)
        elif type(target_sharding) is BlockShard:
            resolved_shard_dims.append(0)

    resolved_compute_layout_signature = tuple(resolved_target_signature)
    compute_shard_dims = [*resolved_shard_dims, *declared_shard_dims]
    if applicable_owned_storage_mesh_axes and block_shard is not None:
        raise ValueError(
            f"Muon owned compute for parameter {fqn!r} requires a native "
            "matrix or matrix-batch tensor"
        )
    if active_owned_storage_mesh_axes:
        nonreplicated_axes = [
            axis_name
            for storage_mesh_axis, (axis_name, target_sharding) in enumerate(
                resolved_target_signature
            )
            if storage_mesh_axis not in owned_axis_set
            and type(target_sharding) is not Replicate
        ]
        if nonreplicated_axes:
            raise ValueError(
                f"Muon owned compute for parameter {fqn!r} requires every "
                "non-owned mesh axis to be replicated; non-replicated axes: "
                f"{nonreplicated_axes}"
            )
        compute_sharding: _ResolvedComputeSharding = Owned()
    elif compute_shard_dims:
        if block_shard is None and param.ndim == 2:
            raise ValueError(
                f"Muon parameter {fqn!r}: 2D Muon compute cannot use Shard; "
                "use Owned() for one matrix or "
                "BlockShard(dim=0, block_sizes=(R,)) for row-concatenated matrices"
            )
        if (block_shard is None and param.ndim < 3) or any(
            shard_dim != 0 for shard_dim in compute_shard_dims
        ):
            raise ValueError(
                f"Muon sharded compute for parameter {fqn!r} requires a native "
                "matrix batch sharded only on tensor dimension 0"
            )
        compute_sharding = block_shard if block_shard is not None else Shard(0)
    elif applicable_owned_storage_mesh_axes:
        compute_sharding = Owned()
    else:
        raise ValueError(f"unsupported storage-to-compute layout for {fqn!r}")

    if not transport_mesh_axes:
        return _ResolvedStorageToComputeTransition(
            compute_sharding=compute_sharding,
            storage_to_compute_transition=_NoRedistributionTransition(),
            resolved_compute_layout_signature=resolved_compute_layout_signature,
        )

    return _ResolvedStorageToComputeTransition(
        compute_sharding=compute_sharding,
        storage_to_compute_transition=_RedistributionTransition(),
        resolved_compute_layout_signature=resolved_compute_layout_signature,
        redistribution_storage_mesh_axes=transport_mesh_axes,
    )


def _raise_unsupported_layout(fqn: str) -> NoReturn:
    raise ValueError(f"unsupported storage-to-compute layout for {fqn!r}")


def _normalize_compute_placement(
    placement: _AxisComputeSharding,
    *,
    ndim: int,
    mesh_axis_size: int,
) -> _AxisComputeSharding:
    if type(placement) is Replicate:
        return Replicate()
    if type(placement) is Shard:
        normalized_dim = _normalize_dim(placement.dim, ndim)
        if mesh_axis_size == 1:
            return Replicate()
        return Shard(normalized_dim)
    if type(placement) is _StridedShard:
        normalized_dim = _normalize_dim(placement.dim, ndim)
        if mesh_axis_size == 1:
            return Replicate()
        if placement.split_factor == 1:
            return Shard(normalized_dim)
        return _StridedShard(
            normalized_dim,
            split_factor=placement.split_factor,
        )
    assert type(placement) is BlockShard
    normalized_dim = _normalize_dim(placement.dim, ndim)
    if mesh_axis_size == 1:
        return Replicate()
    return BlockShard(normalized_dim, placement.block_sizes)


def _normalize_storage_placement(
    placement: object,
    *,
    ndim: int,
    mesh_axis_size: int,
) -> Replicate | Shard | _StridedShard | _UnsupportedStoragePlacement:
    if mesh_axis_size == 1 or type(placement) is Replicate:
        return Replicate()
    if type(placement) is Shard:
        return Shard(_normalize_dim(placement.dim, ndim))
    if type(placement) is _StridedShard:
        normalized_dim = _normalize_dim(placement.dim, ndim)
        if placement.split_factor == 1:
            return Shard(normalized_dim)
        return _StridedShard(
            normalized_dim,
            split_factor=placement.split_factor,
        )
    return _UnsupportedStoragePlacement(
        type_name=type(placement).__name__,
        representation=repr(placement),
    )


def _normalize_dim(dim: int, ndim: int) -> int:
    normalized = dim if dim >= 0 else dim + ndim
    if normalized < 0 or normalized >= ndim:
        raise ValueError(f"dimension {dim} is invalid for a rank-{ndim} tensor")
    return normalized


def _adjust_muon_learning_rate(
    lr: float,
    adjust_lr_fn: str | None,
    compute_matrix_shape: torch.Size | tuple[int, ...],
) -> float:
    """Adjust Muon's learning rate for the matrix aspect ratio."""
    rows, columns = compute_matrix_shape[-2:]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1.0, rows / columns))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(rows, columns))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(rows / columns)
    else:
        raise ValueError(f"unsupported adjust_lr_fn {adjust_lr_fn!r}")
    return lr * ratio


def _prepare_muon_input(
    gradient: Tensor,
    momentum_buffer: Tensor,
    *,
    momentum: float,
    nesterov: bool,
    out: Tensor,
    kernel: Callable[..., None] | None = None,
) -> Tensor:
    """Update momentum and prepare the Tensor passed to Muon computation."""
    if kernel is not None:
        kernel(
            gradient,
            momentum_buffer,
            out,
            weight=1 - momentum,
            momentum=momentum,
            nesterov=nesterov,
        )
        return out
    momentum_buffer.lerp_(gradient, 1 - momentum)
    if nesterov:
        torch.lerp(
            gradient,
            momentum_buffer,
            momentum,
            out=out,
        )
    else:
        out.copy_(momentum_buffer)
    return out


def _block_row_spans(
    block_shard: BlockShard, row_start: int, row_end: int
) -> Iterable[tuple[int, int]]:
    """Yield ``(block_rows, span_rows)`` for the blocks overlapping a row range."""
    period = sum(block_shard.block_sizes)
    row = row_start
    while row < row_end:
        block_start = (row // period) * period
        for block_rows in block_shard.block_sizes:
            block_end = block_start + block_rows
            if row < block_end:
                span = min(block_end, row_end) - row
                yield block_rows, span
                row += span
                if row >= row_end:
                    break
            block_start = block_end


def _direction_row_scale(
    compute_layout: _ParameterComputeLayout, *, adjust_lr_fn: str | None
) -> Tensor | None:
    """Per-row factor the storage side applies to a redistributed direction."""
    compute_sharding = compute_layout.compute_sharding
    if type(compute_sharding) is not BlockShard:
        return None
    param = compute_layout.param
    reference_ratio = _adjust_muon_learning_rate(
        1.0, adjust_lr_fn, compute_layout.lr_reference_shape
    )
    columns = param.shape[-1]
    scale_by_block_rows = {
        block_rows: (
            _adjust_muon_learning_rate(1.0, adjust_lr_fn, (block_rows, columns))
            / reference_ratio
        )
        for block_rows in compute_sharding.block_sizes
    }
    if all(scale == 1.0 for scale in scale_by_block_rows.values()):
        return None
    row_runs = _dtensor_global_runs_by_dim(param, param.device_mesh.get_rank())[0]
    scales = [
        scale_by_block_rows[block_rows]
        for row_start, _local_offset, num_rows in row_runs
        for block_rows, span in _block_row_spans(
            compute_sharding, row_start, row_start + num_rows
        )
        for _ in range(span)
    ]
    local = param.to_local()
    return torch.tensor(scales, dtype=torch.float32, device=local.device).view(
        -1, *([1] * (local.ndim - 1))
    )


def _apply_muon_update(
    parameter: Tensor,
    direction: Tensor,
    *,
    lr: float,
    weight_decay: float,
    adjust_lr_fn: str | None,
    compute_matrix_shape: torch.Size | tuple[int, ...],
    kernel: Callable[..., None] | None = None,
) -> Tensor:
    """Apply decoupled weight decay and a computed Muon direction."""
    adjusted_lr = _adjust_muon_learning_rate(
        lr,
        adjust_lr_fn,
        compute_matrix_shape,
    )
    if kernel is not None:
        kernel(parameter, direction, decay=1 - lr * weight_decay, alpha=-adjusted_lr)
        return parameter
    parameter.mul_(1 - lr * weight_decay)
    parameter.add_(direction, alpha=-adjusted_lr)
    return parameter


def _zeropower_via_newtonschulz(
    update: Tensor,
    *,
    ns_coefficients: _NSCoefficientSchedule,
    ns_steps: int,
    eps: float,
    normalizer: Callable[[Tensor, Tensor, float], None] | None = None,
) -> Tensor:
    """Compute Muon's approximate polar factor without optimizer state."""
    coefficients_by_step = _ns_coefficients_by_step(ns_coefficients, ns_steps)
    result = update.to(dtype=torch.bfloat16, copy=True)
    transposed = result.shape[-2] > result.shape[-1]
    if transposed:
        result = result.transpose(-2, -1)
    # The symmetric loop scales by b / c; a step with c == 0 needs no G^2.
    use_symmetric_mm = all(
        c != 0 for _, _, c in coefficients_by_step
    ) and _use_quack_symmetric_mm(result)
    if use_symmetric_mm:
        # The kernel reads a contiguous wide matrix; tall updates arrive as a
        # transposed view.
        result = result.contiguous()
    norm = result.norm(dim=(-2, -1), keepdim=True)
    if normalizer is None:
        result.div_(norm.clamp_min(eps))
    else:
        normalizer(result, norm, eps)
    del norm

    if use_symmetric_mm:
        # TODO: quack_symmetric_mm is private; switch to a public API once
        # PyTorch exposes one (https://github.com/pytorch/pytorch/pull/201396).
        from torch._inductor.kernel.symmetric_mm import quack_symmetric_mm

        wide_shape = result.shape
        matrices = result.reshape(-1, *wide_shape[-2:])
        del result
        # X X^T and its square are symmetric, so the kernel computes one
        # triangle and mirrors it. Unlike addmm, the square is rounded to BF16
        # before it is combined; folding c into the last baddbmm saves one
        # more rounding.
        for a, b, c in coefficients_by_step:
            gram = quack_symmetric_mm(matrices)
            gram_update = quack_symmetric_mm(gram).add_(gram, alpha=b / c)
            del gram
            matrices = torch.baddbmm(matrices, gram_update, matrices, beta=a, alpha=c)
            del gram_update
        result = matrices.reshape(wide_shape)
    elif result.ndim == 2:
        for a, b, c in coefficients_by_step:
            gram = result @ result.T
            gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
            del gram
            result = torch.addmm(result, gram_update, result, beta=a)
            del gram_update
    else:
        original_shape = result.shape
        matrices = result.reshape(-1, *original_shape[-2:])
        # The loop replaces matrices; do not retain the initial BF16 storage.
        del result
        # Batched kernels and independent matrix calls can use different BF16
        # reduction orders.
        for a, b, c in coefficients_by_step:
            gram = matrices @ matrices.transpose(-2, -1)
            gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            del gram
            matrices = torch.baddbmm(matrices, gram_update, matrices, beta=a)
            del gram_update
        result = matrices.reshape(original_shape)

    return result.transpose(-2, -1) if transposed else result


# BF16 Newton-Schulz on GB300: the symmetric kernel is 1.3x faster from 4096
# rows at any batch size, and 1.2x from 3072 rows once a call holds 8 or more
# matrices. Smaller calls are slower than the general matmul path.
_SYMMETRIC_MM_MIN_ROWS = 4096
_SYMMETRIC_MM_MIN_BATCHED_ROWS = 3072
_SYMMETRIC_MM_MIN_BATCH = 8


def _use_quack_symmetric_mm(matrices: Tensor) -> bool:
    """Whether Newton-Schulz on these wide matrices should use QuACK's kernel.

    The kernel needs SM10x, CuTe DSL, and row and column counts divisible by 8.
    Elsewhere the PyTorch op falls back to a matmul, which would change the
    arithmetic, so those cases stay on the general path.
    """
    rows, cols = matrices.shape[-2:]
    if (
        matrices.device.type != "cuda"
        or torch.version.hip is not None
        or rows % 8
        or cols % 8
        or rows < _SYMMETRIC_MM_MIN_BATCHED_ROWS
        or (
            rows < _SYMMETRIC_MM_MIN_ROWS
            and math.prod(matrices.shape[:-2]) < _SYMMETRIC_MM_MIN_BATCH
        )
        or torch.cuda.get_device_capability(matrices.device)[0] != 10
    ):
        return False
    # TODO: ensure_cute_available is private; use PyTorch's public feasibility
    # check once it exists (https://github.com/pytorch/pytorch/pull/201396).
    from torch._inductor.utils import ensure_cute_available

    return ensure_cute_available()


def _after_load_state_dict(optimizer: Optimizer) -> None:
    muon = cast(DistMuon, optimizer)
    # Optimizer.load_state_dict restores group values such as ns_steps after
    # construction, and those values affect compute planning and buffer sizes.
    muon._validate_groups()
    muon._initialize_plan(muon._parameter_compute_layouts)
    muon._validate_plan_across_ranks()
    muon._redistribution_runtime.reserve_buffers(
        muon._bucket_plans,
        bucket_jobs=muon._bucket_jobs,
    )
    # init_optim_state may have validated placeholder state before the load.
    muon._first_step_validated = False


def _local_storage_signature(tensor: Tensor) -> tuple[Any, ...]:
    return (
        tensor.data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


def _storage_layout_signature(tensor: DTensor) -> tuple[Any, ...]:
    local = tensor.to_local()
    # Empty shards address no elements, and autograd can choose different strides.
    local_strides = tuple(local.stride()) if local.numel() else ()
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.placements,
        tuple(local.shape),
        local_strides,
        local.dtype,
        local.device,
        local.is_contiguous(),
    )
