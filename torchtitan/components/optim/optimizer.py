# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any, cast, Literal, overload, TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.device_mesh import DeviceMesh
from torch.optim import Optimizer

from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.config import Configurable
from torchtitan.distributed.flex_shard import (
    BucketConfig,
    ComputeLayout,
    DistMuon as FlexShardDistMuon,
)
from torchtitan.distributed.process_group_options import ProcessGroupOptions
from torchtitan.distributed.utils import get_local_tensor

from .offloading import (
    check_cuda_pinned_host_rounding,
    cuda_pinned_host_bytes,
    init_cpu_offloaded_moments,
)
from .utils import (
    get_flat_optim_state_dict,
    init_optim_state,
    load_flat_optim_state_dict,
)

if TYPE_CHECKING:
    from torchtitan.distributed import ParallelismContext

logger = logging.getLogger(__name__)


__all__ = [
    "Adam",
    "AdamW",
    "BaseOptimizer",
    "DistMuon",
    "OptimizersContainer",
]

MomentDType = Literal["parameter", "bfloat16"]


class BaseOptimizer(Optimizer, Configurable):
    """Base class for configurable TorchTitan optimizers."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pattern: str
        """Regex matched against parameter fully qualified names."""


def _validate_adam_moments(
    *,
    moment_dtype: MomentDType,
    moment_cpu_offload_fraction: float,
    fused: bool | None,
) -> None:
    if moment_dtype not in ("parameter", "bfloat16"):
        raise ValueError(f"Unsupported Adam moment dtype {moment_dtype!r}")
    if moment_dtype == "bfloat16" and fused is not True:
        raise ValueError("bfloat16 Adam moments require fused=True")
    if not 0.0 <= moment_cpu_offload_fraction <= 1.0:
        raise ValueError(
            "moment_cpu_offload_fraction must be in [0, 1], got "
            f"{moment_cpu_offload_fraction}"
        )
    if moment_cpu_offload_fraction == 0.0:
        return
    if fused is not True:
        raise ValueError("CPU-offloaded Adam moments require fused=True")
    accelerator = torch.accelerator.current_accelerator()
    # A host without an accelerator only builds configs, e.g. CPU recipe tests.
    # ROCm reports the "cuda" accelerator type.
    if accelerator is not None and accelerator.type != "cuda":
        raise ValueError(
            "CPU-offloaded Adam moments require CUDA or ROCm. "
            "Set moment_cpu_offload_fraction=0."
        )


def _register_bfloat16_moment_hooks(optimizer: torch.optim.Optimizer) -> None:
    """Create Adam moment tensors in bfloat16."""

    def initialize_moments(
        optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = optimizer.state[param]
                if state:
                    continue
                state["step"] = (
                    torch.zeros((), dtype=torch.float32, device=param.device)
                    if group.get("capturable") or group.get("fused")
                    else torch.tensor(0.0, dtype=torch.float32)
                )
                state["exp_avg"] = torch.zeros_like(
                    param, dtype=torch.bfloat16, memory_format=torch.preserve_format
                )
                state["exp_avg_sq"] = torch.zeros_like(
                    param, dtype=torch.bfloat16, memory_format=torch.preserve_format
                )
                if group.get("amsgrad"):
                    state["max_exp_avg_sq"] = torch.zeros_like(
                        param,
                        dtype=torch.bfloat16,
                        memory_format=torch.preserve_format,
                    )

    optimizer.register_step_pre_hook(initialize_moments)


class Adam(torch.optim.Adam, BaseOptimizer):
    """Configurable ``torch.optim.Adam``."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        lr: float = 1e-3
        betas: tuple[float, float] = (0.9, 0.999)
        eps: float = 1e-8
        weight_decay: float = 0.0
        fused: bool | None = True
        moment_dtype: MomentDType = "parameter"
        moment_cpu_offload_fraction: float = 0.0
        """Share of local moment bytes kept in pinned CPU memory, where the fused
        kernel reads and writes them in place. 0 keeps all moments on the device,
        1 offloads all. See ``CPU_OFFLOADED_MOMENTS.md``."""

        def __post_init__(self) -> None:
            _validate_adam_moments(
                moment_dtype=self.moment_dtype,
                moment_cpu_offload_fraction=self.moment_cpu_offload_fraction,
                fused=self.fused,
            )

    def __init__(
        self,
        config: Config,
        *,
        params: Iterable[dict[str, Any]] | Iterable[Tensor],
        parallelism_context: ParallelismContext | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=config.lr,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
            fused=config.fused,
        )
        if config.moment_cpu_offload_fraction > 0:
            init_cpu_offloaded_moments(
                self,
                fraction=config.moment_cpu_offload_fraction,
                moment_dtype=(
                    torch.bfloat16 if config.moment_dtype == "bfloat16" else None
                ),
            )
        if config.moment_dtype == "bfloat16":
            _register_bfloat16_moment_hooks(self)


class AdamW(torch.optim.AdamW, BaseOptimizer):
    """Configurable ``torch.optim.AdamW``."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        lr: float = 8e-4
        betas: tuple[float, float] = (0.9, 0.95)
        eps: float = 1e-8
        weight_decay: float = 0.1
        foreach: bool | None = None
        fused: bool | None = True
        moment_dtype: MomentDType = "parameter"
        moment_cpu_offload_fraction: float = 0.0
        """Share of local moment bytes kept in pinned CPU memory, where the fused
        kernel reads and writes them in place. 0 keeps all moments on the device,
        1 offloads all. See ``CPU_OFFLOADED_MOMENTS.md``."""

        def __post_init__(self) -> None:
            _validate_adam_moments(
                moment_dtype=self.moment_dtype,
                moment_cpu_offload_fraction=self.moment_cpu_offload_fraction,
                fused=self.fused,
            )

    def __init__(
        self,
        config: Config,
        *,
        params: Iterable[dict[str, Any]] | Iterable[Tensor],
        parallelism_context: ParallelismContext | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=config.lr,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
            foreach=config.foreach,
            fused=config.fused,
        )
        if config.moment_cpu_offload_fraction > 0:
            init_cpu_offloaded_moments(
                self,
                fraction=config.moment_cpu_offload_fraction,
                moment_dtype=(
                    torch.bfloat16 if config.moment_dtype == "bfloat16" else None
                ),
            )
        if config.moment_dtype == "bfloat16":
            _register_bfloat16_moment_hooks(self)


class DistMuon(FlexShardDistMuon, BaseOptimizer):
    """Configurable TorchTitan wrapper around FlexShard's ``DistMuon``.

    Combined DP/TP transports need their own process groups. This wrapper
    requests them from ``parallelism_context.build_optimizer_meshes``, which
    creates every slice on every rank, and passes them to FlexShard as
    ``transport_meshes``; FlexShard picks each bucket's mesh by rank set. The
    requested axes depend only on the parallelism degrees, so every rank makes
    the same calls whichever pipeline stage it owns:

    - ``(dp_shard, tp)``, or ``(dp_shard, cp, tp)`` under CP, when TP > 1;
    - with ``redistribution_process_group_options``, also ``(dp_shard,)`` or
      ``(dp_shard, cp)``, and ``(edp_shard,)`` when EP > 1, so single-axis
      transports get their own communicators with those options too.

    Note:
        Dedicated communicators are off by default because they are a
        workload-dependent memory/performance tradeoff. Each one adds fixed
        memory and, with a CTA cap, may reduce throughput; they benefit
        workloads only when the reduction in all-peer connection state
        outweighs that overhead.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        compute_sharding_by_fqn: Mapping[str, ComputeLayout]
        bucket_configs: Sequence[BucketConfig]
        lr: float = 1e-3
        weight_decay: float = 0.1
        momentum: float = 0.95
        nesterov: bool = True
        ns_coefficients: (
            tuple[float, float, float] | tuple[tuple[float, float, float], ...]
        ) = (3.4445, -4.7750, 2.0315)
        eps: float = 1e-7
        ns_steps: int = 5
        adjust_lr_fn: Literal[
            "original", "match_rms_adamw", "spectral_unclamped"
        ] | None = None
        target_rms: float = 0.2
        """Update RMS coefficient for ``adjust_lr_fn="match_rms_adamw"``."""
        ns_device: Literal["accelerator"] | None = None
        """Where Newton-Schulz runs. ``None`` keeps the storage device, where each
        parameter's local shard lives (the host under FSDP2 CPU offload).
        ``"accelerator"`` copies each matrix to the current accelerator, runs
        Newton-Schulz there and copies the result back. Momentum, parameters,
        gradients and the exchange between ranks stay where they are, so this only
        changes anything when the parameters live on the host."""
        moment_cpu_offload_fqns: list[str] | None = None
        """FQN globs selecting which Muon momenta live in pinned CPU memory.
        ``["*"]`` selects all Muon parameters. ``None`` keeps momentum on the device.
        See ``CPU_OFFLOADED_MOMENTS.md``."""
        redistribution_process_group_options: ProcessGroupOptions | None = None
        """Options for DistMuon's dedicated transport communicators, e.g.
        ``NCCLProcessGroupOptions(max_ctas=8, split_share=False)``; None: no
        dedicated communicators for single-axis transports.

        All-to-all opens connection buffers for every peer and channel. A lower
        CTA cap reduces this connection state on dedicated transport communicators,
        including combined DP/TP groups, while FSDP keeps its original
        communicators. Each capped communicator adds fixed workspace memory, and
        fewer CTAs may reduce all-to-all bandwidth.

        The options' backend must be the default process group's; others raise
        ``ValueError``. Fake warns and builds the transport meshes without them.

        TODO: Replace this temporary all-to-all connection-memory workaround
        with lower-memory redistribution, such as a pull-based symmetric-memory
        implementation.
        """

        def __post_init__(self) -> None:
            patterns = self.moment_cpu_offload_fqns
            if patterns is None:
                return
            if not isinstance(patterns, list):
                raise ValueError(
                    "moment_cpu_offload_fqns must be None or a list of FQN patterns"
                )
            for pattern in patterns:
                if not any(
                    fnmatch(fqn, pattern) for fqn in self.compute_sharding_by_fqn
                ):
                    raise ValueError(f"No Muon parameter matches {pattern!r}")

    def __init__(
        self,
        config: Config,
        *,
        params: Iterable[dict[str, Any]] | Iterable[Tensor],
        parallelism_context: ParallelismContext | None = None,
    ) -> None:
        pg_options = config.redistribution_process_group_options
        default_backend = dist.get_backend() if dist.is_initialized() else None
        if pg_options is not None and default_backend == "fake":
            warnings.warn(
                "Redistribution process-group options are not modeled by the "
                "fake process group; building transport meshes without them",
                stacklevel=2,
            )
            pg_options = None
        transport_meshes: tuple[DeviceMesh, ...] = ()
        if parallelism_context is None:
            if pg_options is not None:
                raise ValueError(
                    "redistribution_process_group_options requires a "
                    "parallelism_context"
                )
        else:
            dense_shard_axes: tuple[str, ...] = (
                ("dp_shard", "cp") if parallelism_context.cp > 1 else ("dp_shard",)
            )
            axes_list: list[tuple[str, ...]] = []
            if parallelism_context.tp > 1:
                axes_list.append((*dense_shard_axes, "tp"))
            if pg_options is not None:
                backend = pg_options.backend
                if default_backend is None or backend not in default_backend:
                    raise ValueError(
                        f"redistribution_process_group_options are for {backend!r}, "
                        f"but the default process group uses {default_backend!r}"
                    )
                axes_list.append(dense_shard_axes)
                if parallelism_context.ep > 1:
                    axes_list.append(("edp_shard",))
            # One mesh per distinct rank set: axes that cover the same ranks
            # (e.g. dp_shard and edp_shard) share a mesh, since FlexShard
            # matches transport meshes by ranks.
            transport_meshes = parallelism_context.build_optimizer_meshes(
                axes_list, process_group_options=pg_options
            )
        groups = list(cast(Iterable[dict[str, Any]], params))
        patterns = config.moment_cpu_offload_fqns
        offload_fqns = None
        if patterns is not None:
            # Patterns may match only parameters on other pipeline stages.
            offload_fqns = tuple(
                fqn
                for group in groups
                for fqn in group["param_names"]
                if any(fnmatch(fqn, pattern) for pattern in patterns)
            )
        check_rounding = bool(offload_fqns) and (
            torch.accelerator.current_accelerator() == torch.device("cuda")
        )
        bytes_before = cuda_pinned_host_bytes() if check_rounding else 0
        super().__init__(
            groups,
            compute_sharding_by_fqn=config.compute_sharding_by_fqn,
            bucket_configs=config.bucket_configs,
            transport_meshes=transport_meshes,
            lr=config.lr,
            weight_decay=config.weight_decay,
            momentum=config.momentum,
            nesterov=config.nesterov,
            ns_coefficients=config.ns_coefficients,
            eps=config.eps,
            ns_steps=config.ns_steps,
            adjust_lr_fn=config.adjust_lr_fn,
            target_rms=config.target_rms,
            ns_device=config.ns_device,
            moment_cpu_offload_fqns=offload_fqns,
        )
        if check_rounding:
            check_cuda_pinned_host_rounding(
                requested_bytes=sum(
                    momentum.nbytes
                    for momentum in (
                        get_local_tensor(state["momentum_buffer"])
                        for state in self.state.values()
                    )
                    if momentum.device.type == "cpu"
                ),
                bytes_before=bytes_before,
            )


class OptimizersContainer(Optimizer, Stateful, Configurable):
    """A container for multiple optimizers, supporting mixed optimizer types.

    This class wraps multiple optimizers into a single object to simplify the
    training loop. Each configured optimizer selects parameters by regex pattern;
    patterns are checked in order and the first match wins.

    Each model part gets one optimizer instance per matching configuration.

    **Note**
    Users who want to customize the optimizer behavior can inherit from this class and
    extend the functionality as needed. The following methods must follow the same signature
    as ``torch.optim.Optimizer`` class: ``step()``, ``zero_grad()``, ``state_dict()``,
    ``load_state_dict()``.

    Args:
        config (Config): Ordered optimizer configurations.
        model_parts (List[nn.Module]): List of model parts to be optimized.
        parallelism_context: Passed to every optimizer build, for optimizers
            that create their own communication groups (e.g. ``DistMuon``).
            Optional for builds without a device mesh.
        enable_accelerator_graph: Prepare every optimizer for accelerator graph capture.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        optimizers: list[BaseOptimizer.Config] = field(default_factory=list)
        """Optimizer configurations in first-match-wins pattern order."""

    optimizers: list[Optimizer]
    model_parts: list[nn.Module]

    @staticmethod
    def _build_param_group(
        model: nn.Module,
        optimizer_config: BaseOptimizer.Config,
        claimed: set[str],
        parallelism_context: ParallelismContext | None,
    ) -> dict[str, Any]:
        """Build one named PyTorch parameter group from an optimizer config."""
        try:
            pattern = re.compile(optimizer_config.pattern)
        except re.error as error:
            raise ValueError(
                f"Invalid optimizer pattern {optimizer_config.pattern!r}: {error}"
            ) from error

        params: list[nn.Parameter] = []
        param_names: list[str] = []
        for name, param in model.named_parameters():
            if param.requires_grad and name not in claimed and pattern.search(name):
                params.append(param)
                param_names.append(canonical_fqn(name))
                claimed.add(name)

        # A wholly frozen PP part still steps its scheduler and participates in
        # gradient clipping. Keep its empty group without hiding pattern errors
        # on parts with trainable parameters.
        if not params and (
            parallelism_context is None
            or not parallelism_context.pp_enabled
            or any(p.requires_grad for p in model.parameters())
        ):
            raise ValueError(
                f"Optimizer pattern {optimizer_config.pattern!r} matched no parameters"
            )

        return {"params": params, "param_names": param_names}

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        parallelism_context: ParallelismContext | None = None,
        enable_accelerator_graph: bool = False,
    ) -> None:
        all_params: list[nn.Parameter] = []
        self.optimizers = []
        self.model_parts = model_parts

        for part_idx, model in enumerate(self.model_parts):
            claimed: set[str] = set()
            for optimizer_config in config.optimizers:
                param_group = self._build_param_group(
                    model,
                    optimizer_config,
                    claimed,
                    parallelism_context,
                )
                optimizer = optimizer_config.build(
                    params=[param_group], parallelism_context=parallelism_context
                )
                if enable_accelerator_graph and param_group["params"]:
                    if any(
                        "capturable" not in group for group in optimizer.param_groups
                    ):
                        raise ValueError(
                            f"Optimizer {type(optimizer).__name__} does not support "
                            "accelerator graph capture."
                        )
                    for group in optimizer.param_groups:
                        group["initial_lr"] = group["lr"]
                        group["capturable"] = True
                        group["lr"] = torch.tensor(
                            group["lr"],
                            dtype=torch.float32,
                            device=group["params"][0].device,
                        )

                    def _save_host_lr(
                        _optimizer: Optimizer, state_dict: dict[str, Any]
                    ) -> dict[str, Any]:
                        for group in state_dict["param_groups"]:
                            if isinstance(group["lr"], torch.Tensor):
                                group["lr"] = float(group["lr"])
                        return state_dict

                    optimizer.register_state_dict_post_hook(_save_host_lr)
                self.optimizers.append(optimizer)
                self._log_optimizer(
                    optimizer,
                    part_idx,
                    optimizer_config.pattern,
                )
                all_params.extend(param_group["params"])

        self._validate_params(all_params)
        self._post_init(all_params)

    def _log_optimizer(self, optimizer: Optimizer, part_idx: int, pattern: str) -> None:
        """Log one optimizer's parameter assignment."""
        _KEY_KWARGS = {
            "lr",
            "weight_decay",
            "betas",
            "eps",
            "momentum",
            "nesterov",
            "fused",
            "foreach",
        }
        opt_name = type(optimizer).__name__
        for group in optimizer.param_groups:
            num_params = len(group["params"])
            kwargs = {k: v for k, v in group.items() if k in _KEY_KWARGS}
            logger.info(
                f"Optimizer {opt_name} (model_part={part_idx}): "
                f"{num_params} params [{pattern}] {kwargs}"
            )

    def _validate_params(self, all_params: list[nn.Parameter]) -> None:
        """Verify every trainable param is assigned to exactly one optimizer."""
        expected = {
            id(p)
            for model in self.model_parts
            for p in model.parameters()
            if p.requires_grad
        }
        actual = {id(p) for p in all_params}
        if len(all_params) != len(actual):
            raise ValueError(
                "A trainable parameter was assigned to multiple optimizers"
            )
        if expected != actual:
            raise ValueError(
                f"Parameter mismatch: {len(expected)} trainable params in model, "
                f"{len(actual)} in optimizers"
            )

    def __iter__(self) -> Iterator[Optimizer]:
        return iter(self.optimizers)

    def __len__(self) -> int:
        return len(self.optimizers)

    @overload
    def step(self, closure: None = None) -> None:
        ...

    @overload
    def step(self, closure: Callable[[], float]) -> float:
        ...

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        assert closure is None, "OptimizersContainer does not support closures"
        for optimizer in self.optimizers:
            optimizer.step()
        return None

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        """Return a flat, FQN-keyed optimizer state dict for all optimizers.

        Side effect: if an optimizer's state has not been created yet (no training
        step taken), ``init_optim_state`` materializes it with a zero-gradient,
        zero-lr step before reading. The step leaves parameters unchanged, and the
        call is a no-op once state exists.
        """
        result: dict[str, Any] = {}
        for optim in self.optimizers:
            init_optim_state(optim)
            result.update(get_flat_optim_state_dict(optim))
        return result

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # init_optim_state must run first: the unflatten step reads each
        # optimizer's live state to learn which state tensors to expect.
        for optim in self.optimizers:
            init_optim_state(optim)
            load_flat_optim_state_dict(optim, state_dict)

    def _post_init(self, all_params: list[nn.Parameter]) -> None:
        # We need to call Optimizer.__init__() to initialize some necessary optimizer
        # functionality such as hooks (e.g. register_step_pre_hook for MoE load balancing).
        # PyTorch accepts an empty parameter group on a frozen stage.
        if not all_params and self.optimizers:
            Optimizer.__init__(self, [{"params": []}], {})
        else:
            Optimizer.__init__(self, all_params, {})

    def init_cache_state_dict(self) -> None:
        """Initialize cached state dict for TorchFT. No-op for base class."""
        pass
