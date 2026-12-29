# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How parameters are stored across ranks: sharded at rest, gathered for compute.

FSDP does this. Tensor and expert parallelism also store parameters sharded, but
they compute on the shards; ``ShardingConfig`` (``torchtitan/models/base/sharding.py``)
declares their SPMD placements. ``parallelism.storage_sharding`` selects the
implementation by config type: ``FullyShardConfig`` (``fsdp.py``), the default,
applies FSDP2's ``fully_shard``; ``FlexShardConfig`` (``flex_shard.py``) applies
FlexShard. Each config owns the operations that depend on how the parameters are
stored, so callers don't check which one is in use. The configs hold no state, and
``ParallelismContext.from_config`` keeps the config object itself, so the model
is sharded and its grads are clipped through the same object.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import get_args, Literal, TYPE_CHECKING, TypeAlias

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

if TYPE_CHECKING:
    from spmd_types import SpmdType
    from torch.distributed.fsdp import DataParallelMeshDims

    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.components.loss import Loss
    from torchtitan.components.optim import Optim
    from torchtitan.config import DebugConfig, PrecisionConfig, TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.base.model import BaseModel
    from torchtitan.models.common.decoder import Decoder

__all__ = ["StorageShardingConfig", "SymmMemScope"]


SymmMemScope: TypeAlias = Literal["all", "dense", None]
_SYMM_MEM_SCOPES = get_args(SymmMemScope)


@dataclass(kw_only=True, slots=True)
class StorageShardingConfig(ABC):
    """How parameters are stored sharded, and the operations that depend on it.

    It holds no state: its methods read only their arguments and its fields, so
    callers use the config itself, with no ``build()``. A config rejects the
    fields it doesn't support in ``validate_model``."""

    reshard_after_forward: Literal["default", "always", "never"] = "default"
    """
    `reshard_after_forward` specifies the policy for applying `reshard_after_forward`
    within an FSDP setup. `reshard_after_forward` controls parameter behavior after forward,
    trading off memory and communication. See torch's `fully_shard` API for more documentation
    on `reshard_after_forward`.

    The supported policies include "default", "always" and "never":

    - "default" applies default resharding behavior, implementing "smart defaults" for known optimal
      scenarios.
    - "always" will enable `reshard_after_forward` for all forward passes.
    - "never" will disable `reshard_after_forward` for all forward passes.
    """

    defer_gradient_reduction: bool = False
    """Defer FSDP gradient reduction until the last accumulation step."""

    enable_cpu_offloading: bool = False
    """
    Whether to apply CPU offloading of parameters, gradients, and optimizer states in FSDP
    """

    symm_mem_scope: SymmMemScope = None
    """
    Which FSDP modules use symmetric-memory communication. None disables it.
    "dense" skips any module with routed experts. An MoE transformer block is
    one FSDP module, so its attention parameters are skipped along with its
    experts.
    """

    unshard_in_current_stream: bool = False
    """
    Issue FSDP pre-forward/pre-backward all-gathers on the current (compute)
    stream instead of on separate all-gather streams, via
    ``FSDPModule.set_unshard_in_current_stream``. All-gather
    buffers are then allocated in the compute stream's memory pool, avoiding
    inter-stream fragmentation. All-gathers still overlap with compute via
    explicit forward/backward prefetching, but the pre-all-gather copy-in and
    dtype cast no longer overlap with compute.

    Supported for decoders whose FSDP units run in the order
    ``tok_embeddings -> layers -> norm/lm_head``, which is the chain the
    explicit prefetching follows; models with MTP layers extend the chain
    with the MTP pass. Raises for models with multimodal encoders, and for
    Flux.
    """

    def __post_init__(self) -> None:
        if self.symm_mem_scope not in _SYMM_MEM_SCOPES:
            raise ValueError(
                "parallelism.storage_sharding.symm_mem_scope must be one of: "
                f"{list(_SYMM_MEM_SCOPES)} "
                f"(got {self.symm_mem_scope!r})"
            )
        if self.symm_mem_scope is not None and (
            not torch.cuda.is_available()
            or (
                torch.version.hip is None
                and torch.cuda.get_device_capability() < (9, 0)
            )
        ):
            raise ValueError(
                "For NVIDIA GPUs, parallelism.storage_sharding.symm_mem_scope is only "
                "supported for compute capability 9.0 or newer."
            )

    def validate_model(
        self,
        model_config: BaseModel.Config,
        *,
        parallelism: ParallelismConfig,
        training: TrainingConfig,
        debug: DebugConfig,
    ) -> None:
        """Reject the model, parallelism and training settings it
        doesn't support. ``validate_model_training_config`` calls this."""

    def validate_trainer(
        self,
        *,
        loss: Loss.Config,
        checkpointer: CheckpointManager.Config | None,
        optim: Optim.Config,
        trainer: type | None,
    ) -> None:
        """Reject the trainer components it doesn't support.
        ``TrainingEngine.Config.__post_init__`` calls this for every trainer,
        with ``trainer`` the class that owns its config."""

    @abstractmethod
    def apply_to_decoder(
        self,
        model: Decoder,
        *,
        dp_mesh: DeviceMesh,
        dp_mesh_dims: DataParallelMeshDims | None,
        edp_mesh: DeviceMesh | None,
        edp_mesh_dims: DataParallelMeshDims | None,
        pp_enabled: bool,
        precision: PrecisionConfig,
    ) -> None:
        """Shard a decoder's parameters over its data-parallel meshes: ``dp_mesh``
        and ``dp_mesh_dims`` from ``resolve_fsdp_mesh``, and for params whose
        declared layout has the EP axis, ``edp_mesh`` and ``edp_mesh_dims`` from
        ``resolve_sparse_fsdp_mesh``, which are ``None`` without expert
        parallelism."""

    def _pp_norm_device(self, pp_mesh: DeviceMesh) -> str:
        return "cpu" if self.enable_cpu_offloading else pp_mesh.device_type

    def resolve_pp_norm_dtype(
        self, parameters: list[torch.nn.Parameter], *, pp_mesh: DeviceMesh
    ) -> torch.dtype:
        """Agree on a reduction dtype, even on stages with no parameters.

        Call collectively at optimizer initialization for a fixed parameter
        layout. Direct calls with arbitrary parameter lists agree per call.
        """
        has_fp64 = torch.tensor(
            any(p.dtype == torch.float64 for p in parameters),
            device=self._pp_norm_device(pp_mesh),
            dtype=torch.uint8,
        )
        dist.all_reduce(has_fp64, op=dist.ReduceOp.MAX, group=pp_mesh.get_group())
        return torch.float64 if has_fp64.item() else torch.float32

    @abstractmethod
    def clip_grad_norm_(
        self,
        parameters: list[torch.nn.Parameter],
        max_norm: float,
        *,
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: bool | None,
        edp_mesh: DeviceMesh | None,
        pp_mesh: DeviceMesh | None,
        pp_norm_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Clip the grads of ``parameters`` by their total ``norm_type`` norm
        (L2 by default, ``inf`` for the infinity norm), reduced over every rank
        that holds part of them and over ``pp_mesh``, the PP mesh if there is one,
        and return that norm. With PP, the cross-stage reduction uses FP64 when
        any stage has an FP64 parameter and FP32 otherwise, including stages
        without parameters or gradients. With ``error_if_nonfinite``, raise if
        the norm is ``nan`` or infinite.

        All PP ranks must either pass the same ``pp_norm_dtype`` obtained from
        ``resolve_pp_norm_dtype`` for this group and parameter layout, or omit
        it to negotiate the dtype for this call.

        ``edp_mesh`` is the mesh ``apply_to_decoder`` sharded the routed experts
        over (``resolve_sparse_fsdp_mesh``), ``None`` without expert parallelism,
        for configs whose grads don't carry the meshes they're split over."""

    @staticmethod
    def _decoder_prefetch_order(model: Decoder) -> list[torch.nn.Module]:
        """Return the embedding, each transformer block and the output projection,
        in forward order, each standing for its sharding unit.

        With explicit prefetching, each unit prefetches the next one in forward and
        the previous one in backward.
        """
        order: list[torch.nn.Module] = list(model.layers.values())
        if not order:
            return []
        if model.tok_embeddings is not None:
            order.insert(0, model.tok_embeddings)
        # decoder_storage_sharding_units puts norm and lm_head in one unit, their
        # own or, with tied weights, the embedding's. So lm_head stands for both.
        if model.norm is not None and model.lm_head is not None:
            order.append(model.lm_head)
        return order

    @staticmethod
    def _expert_param_layouts(
        modules: list[torch.nn.Module],
    ) -> dict[torch.nn.Parameter, SpmdType]:
        """Return the parameters of ``modules`` whose declared SPMD layout has the EP
        axis, each with that layout.

        Under expert parallelism these are stored sharded over ``edp_mesh``
        (``resolve_sparse_fsdp_mesh``), and the other parameters over ``dp_mesh``.
        """
        from torchtitan.distributed.parallelism_context import MeshAxisName
        from torchtitan.models.base.module import Module

        layouts = {}
        for unit_module in modules:
            for module in unit_module.modules():
                if not isinstance(module, Module) or module._sharding_config is None:
                    continue
                state_shardings = module._sharding_config.state_shardings
                for name, param in module.named_parameters(recurse=False):
                    if MeshAxisName.EP in state_shardings[name].local_type:
                        layouts[param] = state_shardings[name]
        return layouts

    def _clip_grads_with_mesh_norms_(
        self,
        param_groups: list[list[torch.Tensor]],
        norms: list[torch.Tensor],
        *,
        max_norm: float,
        norm_type: float,
        parameters: list[torch.nn.Parameter],
        foreach: bool | None,
        pp_mesh: DeviceMesh | None,
        pp_norm_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        """Combine the grad norms of parameter groups whose meshes differ into one
        total norm, reduce it across PP stages, clip every group's grads by it, and
        return it.

        ``norms`` holds each group's norm, already reduced over its own mesh.
        """
        if pp_mesh is not None and pp_norm_dtype is None:
            pp_norm_dtype = self.resolve_pp_norm_dtype(parameters, pp_mesh=pp_mesh)

        if not norms:
            if pp_mesh is None:
                return torch.nn.utils.get_total_norm([], norm_type, foreach=foreach)
            # A stage without gradients must still join the PP collective.
            total_norm = torch.zeros(
                (), device=self._pp_norm_device(pp_mesh), dtype=pp_norm_dtype
            )
        elif len(norms) == 1:
            total_norm = norms[0]
        elif math.isinf(norm_type):
            total_norm = torch.stack(norms).amax()
        else:
            total_norm = sum(norm**norm_type for norm in norms) ** (1.0 / norm_type)

        if pp_mesh is not None:
            # Match the dtype agreed upon by all PP ranks, including empty stages.
            total_norm = total_norm.to(pp_norm_dtype)
            if math.isinf(norm_type):
                dist.all_reduce(
                    total_norm, op=dist.ReduceOp.MAX, group=pp_mesh.get_group()
                )
            else:
                total_norm **= norm_type
                dist.all_reduce(
                    total_norm, op=dist.ReduceOp.SUM, group=pp_mesh.get_group()
                )
                total_norm **= 1.0 / norm_type

        for params in param_groups:
            torch.nn.utils.clip_grads_with_norm_(params, max_norm, total_norm, foreach)
        return total_norm
