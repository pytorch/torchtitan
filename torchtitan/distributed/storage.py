# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How parameters are stored across ranks: sharded at rest, gathered for compute.

FSDP does this. Tensor and expert parallelism also store parameters sharded, but
they compute on the shards; ``ShardingConfig`` (``torchtitan/models/base/sharding.py``)
declares their SPMD placements. ``parallelism.storage`` selects the implementation
by config type: ``FullyShardConfig``, the default, applies FSDP2's
``fully_shard``; ``FlexShardConfig``
(``torchtitan/distributed/flex_shard_backend.py``) applies FlexShard. Each config
owns the operations that depend on how the parameters are stored, so callers
don't check which one is in use. The configs hold no state, and
``ParallelismContext.from_config`` keeps the config object itself, so the model
is sharded and its grads are clipped through the same object.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import partial
from typing import Any, cast, TYPE_CHECKING, TypeAlias

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, fully_shard
from torch.distributed.tensor import DTensor, Shard

if TYPE_CHECKING:
    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.components.optim import Optim
    from torchtitan.config import DebugConfig, PrecisionConfig, TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.parallelism_context import ParallelismContext
    from torchtitan.models.base.model import BaseModel
    from torchtitan.models.common.decoder import Decoder

logger = logging.getLogger(__name__)

__all__ = ["FullyShardConfig", "PartialBackwards", "StorageConfig"]

# Called with ``run_backward`` and ``outer_backward_follows``, as
# ``fsdp_partial_backwards`` (torchtitan/distributed/fsdp_lifecycle.py) is, and
# yields the same hooks.
PartialBackwards: TypeAlias = Callable[..., AbstractContextManager[Any]]


@dataclass(kw_only=True, slots=True)
class StorageConfig(ABC):
    """How parameters are stored sharded, and the operations that depend on it.

    It holds no state: its methods read only their arguments, so callers use the
    config itself, with no ``build()``."""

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
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        """Shard a decoder's parameters over its data-parallel mesh."""

    @abstractmethod
    def clip_grad_norm_(
        self,
        parameters: list[torch.nn.Parameter],
        max_norm: float,
        *,
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: bool | None,
        parallelism_context: ParallelismContext,
    ) -> torch.Tensor:
        """Clip the grads of ``parameters`` by their total ``norm_type`` norm
        (L2 by default, ``inf`` for the infinity norm), reduced over every rank
        that holds part of them and over the PP mesh of ``parallelism_context``,
        and return that norm. With ``error_if_nonfinite``, raise if the norm is
        ``nan`` or infinite."""

    @abstractmethod
    def partial_backwards(self, model: nn.Module, module_fqn: str) -> PartialBackwards:
        """The context that keeps ``model``'s submodule ``module_fqn``
        unsharded while it runs on its own, in several forwards and backwards,
        as ``ChunkedLossWrapper`` runs ``lm_head``. Call after sharding."""

    @abstractmethod
    def reshard_after_eval(self, model_parts: list[nn.Module]) -> None:
        """Finish the forwards an eval step leaves open, e.g. ``lm_head``'s
        under ``ChunkedLossWrapper``, and reshard the parameters. Eval has no
        backward to do it."""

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


@dataclass(kw_only=True, slots=True)
class FullyShardConfig(StorageConfig):
    """PyTorch's FSDP2 ``fully_shard``, configured by the ``fsdp_*`` fields of
    ``ParallelismConfig``."""

    def apply_to_decoder(
        self,
        model: Decoder,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        """``fully_shard`` each of the decoder's units, then the root for any
        leftover parameters. Every dense and MoE decoder (llama3, qwen3,
        deepseek_v3, gpt_oss, qwen3_vl, ...) uses this: a dense model has no
        routed experts and ``ep == 1``, so each transformer block is one FSDP
        unit and the explicit prefetching is skipped unless
        ``fsdp_unshard_in_current_stream`` is set.

        Under spmd_types, ``fully_shard`` flattens ``dp_shard`` and ``cp`` into
        one shard dim, so it's told which axes of the SPMD mesh are data-parallel
        (``dp_mesh_dims``) rather than inferring them from axis names: that
        naming contract isn't strong enough to infer safely, and an explicit
        declaration avoids miscategorizing new axes.
        """
        from torchtitan.config import TORCH_DTYPE_MAP
        from torchtitan.distributed.fsdp import (
            decoder_prefetch_order,
            decoder_sharding_units,
            disable_fsdp_gradient_division,
            enable_fsdp_symm_mem,
            mixed_precision_policy,
            resolve_fsdp_mesh,
            resolve_sparse_fsdp_mesh,
        )

        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        edp_mesh, edp_mesh_dims = resolve_sparse_fsdp_mesh(parallelism_context)
        ep_degree = parallelism_context.ep
        cpu_offload = parallelism.fsdp_enable_cpu_offloading
        unshard_in_current_stream = parallelism.fsdp_unshard_in_current_stream
        if unshard_in_current_stream and getattr(model, "mtp_layers", None) is not None:
            # tok_embeddings runs once per MTP depth, which the explicit
            # prefetching chain below does not model.
            raise ValueError(
                "parallelism.fsdp_unshard_in_current_stream is not supported for "
                "models with MTP layers."
            )
        embedding, norm_and_lm_head, blocks = decoder_sharding_units(
            model,
            dp_mesh=dp_mesh,
            reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
            pp_enabled=parallelism_context.pp_enabled,
            ep_degree=ep_degree,
            edp_mesh=edp_mesh,
        )
        mp_policy = mixed_precision_policy(
            model,
            param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
            reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
            cast_forward_inputs=False,
        )
        fsdp_config: dict[str, Any] = {"mesh": dp_mesh, "mp_policy": mp_policy}
        if dp_mesh_dims is not None:
            fsdp_config["dp_mesh_dims"] = dp_mesh_dims
        if cpu_offload:
            fsdp_config["offload_policy"] = CPUOffloadPolicy()

        if embedding is not None:
            fully_shard(
                embedding.modules,
                **fsdp_config,
                reshard_after_forward=embedding.reshard_after_forward,
            )
            # Embedding backward needs only grad_output and the token indices,
            # not the weight, so skip the backward all-gather. The flag covers
            # the whole FSDP unit, so only set it when the unit holds nothing
            # but embedding weights (e.g. a learned norm weight inside
            # tok_embeddings would be read after being freed).
            if (
                not model.enable_weight_tying
                and self._unit_holds_only_embedding_weights(
                    cast(FSDPModule, model.tok_embeddings), model
                )
            ):
                model.tok_embeddings.set_unshard_in_backward(False)
        if norm_and_lm_head is not None:
            fully_shard(
                norm_and_lm_head.modules,
                **fsdp_config,
                reshard_after_forward=norm_and_lm_head.reshard_after_forward,
            )

        for block in blocks:
            if ep_degree == 1 or block.routed_experts is None:
                # dict.get returns None for parameters that use the default
                # Shard(0), matching shard_placement_fn's contract.
                fully_shard(
                    block.modules,
                    **fsdp_config,
                    reshard_after_forward=block.reshard_after_forward,
                    shard_placement_fn=block.placements.get,
                )
            else:
                # With EP > 1, routed-expert parameters use edp_mesh, while other
                # parameters use dp_mesh: a mesh per parameter.
                from torch.distributed.fsdp._fully_shard._fsdp_common import (
                    FSDPMeshInfo,
                    ShardPlacementResult,
                )
                from torch.distributed.fsdp._fully_shard._fsdp_init import (
                    _get_mesh_info,
                )

                assert edp_mesh is not None

                # Delegate to FSDP2's mesh-info builder. When mesh_dims is set
                # it extracts and FLATTENS the DP submesh from the full SPMD
                # mesh.
                edp_mesh_info = _get_mesh_info(edp_mesh, edp_mesh_dims)
                dp_mesh_info = _get_mesh_info(dp_mesh, dp_mesh_dims)
                # _get_mesh_info is typed to the DataParallelMeshInfo base; with
                # a shard dim it always yields FSDPMeshInfo/HSDPMeshInfo.
                assert isinstance(edp_mesh_info, FSDPMeshInfo)
                assert isinstance(dp_mesh_info, FSDPMeshInfo)

                expert_params = set(block.routed_experts.parameters())

                def _shard_placement_fn(
                    param: nn.Parameter,
                    _placements: dict[nn.Parameter, Shard] = block.placements,
                    _expert_params: set[nn.Parameter] = expert_params,
                    _edp_mesh_info: FSDPMeshInfo = edp_mesh_info,
                    _dp_mesh_info: FSDPMeshInfo = dp_mesh_info,
                ) -> ShardPlacementResult:
                    return ShardPlacementResult(
                        placement=_placements.get(param, Shard(0)),
                        mesh_info=(
                            _edp_mesh_info if param in _expert_params else _dp_mesh_info
                        ),
                    )

                fully_shard(
                    block.modules,
                    **fsdp_config,
                    reshard_after_forward=block.reshard_after_forward,
                    shard_placement_fn=_shard_placement_fn,
                )

        fully_shard(model, **fsdp_config)

        enable_fsdp_symm_mem(model, parallelism.fsdp_symm_mem_scope)

        # Disable FSDP's automatic gradient division for all FSDP modules
        disable_fsdp_gradient_division(model)

        # HSDP when the data-parallel mesh carries a replicate axis, else pure FSDP.
        if "dp_replicate" in (dp_mesh.mesh_dim_names or ()):
            logger.info("Applied HSDP to the model")
        else:
            logger.info("Applied FSDP to the model")
        if cpu_offload:
            logger.info("Applied CPU Offloading to the model")

        # NOTE: set up explicit prefetching when EP is enabled, as D2H syncs
        # in EP could interfere with implicit prefetching in FSDP, and when
        # unsharding in the current stream, as all-gathers issued on the compute
        # stream only overlap with compute if they are issued ahead of time
        if ep_degree == 1 and not unshard_in_current_stream:
            return

        fsdp_modules = [cast(FSDPModule, m) for m in decoder_prefetch_order(model)]
        for module, next_module in zip(fsdp_modules, fsdp_modules[1:]):
            module.set_modules_to_forward_prefetch([next_module])
            next_module.set_modules_to_backward_prefetch([module])

        if unshard_in_current_stream:
            assert isinstance(model, FSDPModule)
            model.set_unshard_in_current_stream(True)

    @torch.no_grad()
    def clip_grad_norm_(
        self,
        parameters: list[torch.nn.Parameter],
        max_norm: float,
        *,
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: bool | None,
        parallelism_context: ParallelismContext,
    ) -> torch.Tensor:
        # torch.nn.utils.clip_grad_norm_ reduces the norm only over the meshes
        # of the DTensor grads, so this also reduces it across PP stages; see
        # https://github.com/pytorch/torchtitan/issues/596. And grads aren't
        # always on one mesh: with EP, routed experts use the sparse mesh; with
        # CP, the decoder is sharded over dp_shard and cp while the vision
        # encoder, which gets no CP, is sharded over dp_shard only. So the norm
        # is computed per mesh, then combined.

        # get_total_norm stacks per-parameter norms, so all gradients passed to it
        # must be on the same mesh. Meshes can differ even over the same devices:
        # FSDP over dp_shard and cp gives a (dp_shard_cp, tp) mesh, while FSDP
        # over dp_shard alone keeps (dp_shard, cp, tp). So group gradients by mesh.
        params_by_mesh: dict[DeviceMesh | None, list[torch.Tensor]] = defaultdict(list)
        for p in parameters:
            if p.grad is not None:
                mesh = p.grad.device_mesh if isinstance(p.grad, DTensor) else None
                params_by_mesh[mesh].append(p)

        norms = []
        # An empty list yields tensor(0.), e.g. on a PP rank without gradients.
        for params in params_by_mesh.values() or [[]]:
            norm = torch.nn.utils.get_total_norm(
                [p.grad for p in params if p.grad is not None],
                norm_type,
                error_if_nonfinite,
                foreach,
            )
            # If norm is a DTensor, the placements must be
            # `torch.distributed._tensor.ops.math_ops._NormPartial`. We can simply
            # reduce the DTensor to get the norm in this tensor's process group
            # and then convert it to a local tensor.
            # NOTE: It has two purposes:
            #       1. to make sure the total norm is computed correctly when PP
            #          is used (see below)
            #       2. to return a reduced total_norm tensor whose .item() would
            #          return the correct value
            if isinstance(norm, DTensor):
                # Will reach here if any non-PP parallelism is used.
                # If only using PP, norm will be a local tensor.
                norm = norm.full_tensor()
            norms.append(norm)

        return self._clip_grads_with_mesh_norms_(
            list(params_by_mesh.values()),
            norms,
            max_norm=max_norm,
            norm_type=norm_type,
            foreach=foreach,
            pp_mesh=parallelism_context.get_optional_mesh("pp"),
        )

    def partial_backwards(self, model: nn.Module, module_fqn: str) -> PartialBackwards:
        from torchtitan.distributed.fsdp_lifecycle import fsdp_partial_backwards

        return partial(fsdp_partial_backwards, model.get_submodule(module_fqn))

    def reshard_after_eval(self, model_parts: list[nn.Module]) -> None:
        from torchtitan.distributed.fsdp import post_validate_fsdp_for_accelerator_graph

        post_validate_fsdp_for_accelerator_graph(model_parts)

    @staticmethod
    def _unit_holds_only_embedding_weights(
        fsdp_module: FSDPModule, model: nn.Module
    ) -> bool:
        """Whether every parameter managed by ``fsdp_module``'s FSDP unit is an
        ``nn.Embedding`` weight in ``model``.

        Reads the unit's own parameters rather than ``fsdp_module.parameters()``,
        so modules grouped into the same ``fully_shard`` call are also covered.
        """
        # TODO: Use a public FSDP API to list the parameters of an FSDP unit.
        unit_params = [
            fsdp_param.sharded_param
            for param_group in fsdp_module._get_fsdp_state()._fsdp_param_groups
            for fsdp_param in param_group.fsdp_params
        ]
        embedding_weights = {
            m.weight for m in model.modules() if isinstance(m, nn.Embedding)
        }
        return all(p in embedding_weights for p in unit_params)
