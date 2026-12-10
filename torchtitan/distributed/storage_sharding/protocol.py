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
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, get_args, Literal, NamedTuple, TYPE_CHECKING, TypeAlias

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

if TYPE_CHECKING:
    from spmd_types import SpmdType
    from torch.distributed.fsdp import DataParallelMeshDims

    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.components.optim import Optim
    from torchtitan.config import DebugConfig, PrecisionConfig, TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.base.model import BaseModel
    from torchtitan.models.common.decoder import Decoder

__all__ = [
    "PartialBackwardHooks",
    "PartialBackwards",
    "StorageShardingConfig",
    "SymmMemScope",
]


SymmMemScope: TypeAlias = Literal["all", "dense", None]
_SYMM_MEM_SCOPES = get_args(SymmMemScope)


class PartialBackwardHooks(NamedTuple):
    """What a ``PartialBackwards`` context yields to the module's caller."""

    before_last_forward: Callable[[], None]
    """Call before the module's last forward."""

    after_forward: Callable[[Any], Any]
    """Call on each forward's output; returns the output to use."""


# Called with ``run_backward`` and ``outer_backward_follows``, as
# ``fsdp_partial_backwards`` (torchtitan/distributed/fsdp_lifecycle.py) is.
PartialBackwards: TypeAlias = Callable[
    ..., AbstractContextManager[PartialBackwardHooks]
]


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

    @abstractmethod
    def clip_grad_norm_(
        self,
        parameters: list[torch.nn.Parameter],
        max_norm: float,
        *,
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: bool | None,
        dp_mesh: DeviceMesh | None,
        dp_mesh_dims: DataParallelMeshDims | None,
        edp_mesh: DeviceMesh | None,
        pp_mesh: DeviceMesh | None,
    ) -> torch.Tensor:
        """Clip the grads of ``parameters`` by their total ``norm_type`` norm
        (L2 by default, ``inf`` for the infinity norm), reduced over every rank
        that holds part of them and over ``pp_mesh``, the PP mesh if there is one,
        and return that norm. With ``error_if_nonfinite``, raise if the norm is
        ``nan`` or infinite.

        ``dp_mesh``, ``dp_mesh_dims`` and ``edp_mesh`` are the meshes
        ``apply_to_decoder`` sharded over (``resolve_fsdp_mesh`` and
        ``resolve_sparse_fsdp_mesh``; ``edp_mesh`` is ``None`` without expert
        parallelism), for configs whose grads don't carry the meshes they're split
        over."""

    @abstractmethod
    def partial_backwards(
        self, model: nn.Module, *, module_fqn: str
    ) -> PartialBackwards:
        """The context that keeps ``model``'s submodule ``module_fqn``
        unsharded while it runs on its own, in several forwards and backwards,
        as ``ChunkedLossWrapper`` runs ``lm_head``. Call after sharding."""

    @abstractmethod
    def declare_optimizer_state_layouts(
        self,
        optimizers: list[torch.optim.Optimizer],
        *,
        model_parts: list[nn.Module],
    ) -> None:
        """Make the state dicts of ``optimizers``, which optimize the parameters of
        ``model_parts``, declare where each state sits in the full state, for DCP.
        ``Optim`` calls this after building its optimizers."""

    @abstractmethod
    def reshard_after_eval(self, model_parts: list[nn.Module]) -> None:
        """Finish the forwards an eval step leaves open, e.g. ``lm_head``'s
        under ``ChunkedLossWrapper``, and reshard the parameters. Eval has no
        backward to do it."""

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

    @staticmethod
    def _clip_grads_with_mesh_norms_(
        param_groups: list[list[torch.Tensor]],
        norms: list[torch.Tensor],
        *,
        max_norm: float,
        norm_type: float,
        foreach: bool | None,
        pp_mesh: DeviceMesh | None,
    ) -> torch.Tensor:
        """Combine the grad norms of parameter groups whose meshes differ into one
        total norm, reduce it across PP stages, clip every group's grads by it, and
        return it.

        ``norms`` holds each group's norm, already reduced over its own mesh, or a
        single norm of nothing (``tensor(0.)``) when there are no groups.
        """
        if len(norms) == 1:
            total_norm = norms[0]
        elif math.isinf(norm_type):
            total_norm = torch.stack(norms).amax()
        else:
            total_norm = sum(norm**norm_type for norm in norms) ** (1.0 / norm_type)

        if pp_mesh is not None:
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
