# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""PyTorch's FSDP2 ``fully_shard`` as a ``StorageShardingConfig``."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, cast, TYPE_CHECKING

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, fully_shard
from torch.distributed.tensor import DTensor, Shard

from torchtitan.distributed.storage_sharding.protocol import StorageShardingConfig

if TYPE_CHECKING:
    from torch.distributed.fsdp import DataParallelMeshDims

    from torchtitan.config import PrecisionConfig
    from torchtitan.models.common.decoder import Decoder
    from torchtitan.models.common.mtp import MTPDecoder

logger = logging.getLogger(__name__)

__all__ = ["FullyShardConfig"]


@dataclass(kw_only=True, slots=True)
class FullyShardConfig(StorageShardingConfig):
    """PyTorch's FSDP2 ``fully_shard``, configured by the fields of
    ``StorageShardingConfig``."""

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
        """``fully_shard`` each of the decoder's units, then the root for any
        leftover parameters. Every dense and MoE decoder (llama3, qwen3,
        deepseek_v3, gpt_oss, qwen3_vl, ...) uses this: a dense model has no
        routed experts and ``ep == 1``, so each transformer block is one FSDP
        unit and the explicit prefetching is skipped unless
        ``unshard_in_current_stream`` is set.

        Under spmd_types, ``fully_shard`` flattens ``dp_shard`` and ``cp`` into
        one shard dim, so it's told which axes of the SPMD mesh are data-parallel
        (``dp_mesh_dims``) rather than inferring them from axis names: that
        naming contract isn't strong enough to infer safely, and an explicit
        declaration avoids miscategorizing new axes.
        """
        from torchtitan.config import TORCH_DTYPE_MAP
        from torchtitan.distributed.fsdp import (
            decoder_storage_sharding_units,
            disable_fsdp_gradient_division,
            enable_fsdp_symm_mem,
            mixed_precision_policy,
        )
        from torchtitan.models.common.mtp import MTPDecoder

        # resolve_sparse_fsdp_mesh gives an expert mesh only under expert
        # parallelism, with ep in it.
        ep_degree = 1 if edp_mesh is None else edp_mesh["ep"].size()
        cpu_offload = self.enable_cpu_offloading
        unshard_in_current_stream = self.unshard_in_current_stream
        embedding, norm_and_lm_head, blocks = decoder_storage_sharding_units(
            model,
            dp_mesh=dp_mesh,
            reshard_after_forward_policy=self.reshard_after_forward,
            pp_enabled=pp_enabled,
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
                # With EP > 1, parameters whose declared layout has the EP axis
                # use edp_mesh, while other parameters use dp_mesh: a mesh per
                # parameter.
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

                sparse_params = set(self._expert_param_layouts(block.modules))

                def _shard_placement_fn(
                    param: nn.Parameter,
                    _placements: dict[nn.Parameter, Shard] = block.placements,
                    _sparse_params: set[nn.Parameter] = sparse_params,
                    _edp_mesh_info: FSDPMeshInfo = edp_mesh_info,
                    _dp_mesh_info: FSDPMeshInfo = dp_mesh_info,
                ) -> ShardPlacementResult:
                    return ShardPlacementResult(
                        placement=_placements.get(param, Shard(0)),
                        mesh_info=(
                            _edp_mesh_info if param in _sparse_params else _dp_mesh_info
                        ),
                    )

                fully_shard(
                    block.modules,
                    **fsdp_config,
                    reshard_after_forward=block.reshard_after_forward,
                    shard_placement_fn=_shard_placement_fn,
                )

        fully_shard(model, **fsdp_config)

        enable_fsdp_symm_mem(model, self.symm_mem_scope)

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
        explicit_prefetch = ep_degree > 1 or unshard_in_current_stream
        if explicit_prefetch:
            fsdp_modules = [
                cast(FSDPModule, m) for m in self._decoder_prefetch_order(model)
            ]
            for module, next_module in zip(fsdp_modules, fsdp_modules[1:]):
                module.set_modules_to_forward_prefetch([next_module])
                next_module.set_modules_to_backward_prefetch([module])

            if unshard_in_current_stream:
                assert isinstance(model, FSDPModule)
                model.set_unshard_in_current_stream(True)

        if isinstance(model, MTPDecoder) and model.mtp_layers:
            assert embedding is not None
            self._configure_mtp(
                model,
                explicit_prefetch=explicit_prefetch,
                reshard_after_forward=embedding.reshard_after_forward,
            )

    @staticmethod
    def _configure_mtp(
        model: MTPDecoder, *, explicit_prefetch: bool, reshard_after_forward: bool
    ) -> None:
        from torchtitan.distributed.fsdp_lifecycle import complete_fsdp_grouped_forward

        decoder_layers = cast(list[FSDPModule], list(model.layers.values()))
        if explicit_prefetch:
            # The normal chain has the last decoder layer prefetch the first MTP
            # block, but the MTP pass first runs tok_embeddings.
            decoder_layers[-1].set_modules_to_forward_prefetch(
                [
                    cast(FSDPModule, model.tok_embeddings),
                    cast(FSDPModule, model.mtp_layers[0]),
                ]
            )

        # With _skip_lm_head (chunked loss), lm_head runs after the model
        # forward, so the root forward would force-complete the norm/lm_head
        # unit and hook it onto every model output. The MTP outputs never use
        # that unit, yet a gradient reaching them after norm's backward resharded
        # it would all-gather it again. Complete the unit on norm's output.
        def complete_head_forward(module: nn.Module, _, output: Any) -> Any:
            if model._skip_lm_head:
                return complete_fsdp_grouped_forward(cast(FSDPModule, module), output)
            return output

        cast(nn.Module, model.norm).register_forward_hook(complete_head_forward)

        # Tied, tok_embeddings shares the norm/lm_head unit, which does not
        # reshard after forward unless the policy is "always".
        if model.enable_weight_tying or not reshard_after_forward:
            return

        # The MTP pass calls tok_embeddings once per depth. From the end of the
        # trunk to the end of the last MTP block, keep it unsharded and
        # prefetching nothing: one all-gather for the MTP pass instead of one
        # per depth, and no repeated prefetch of the first decoder layer.
        # Activation remat replays only the wrapped block forward, not module
        # hooks, so these run once per forward.
        embedding = cast(FSDPModule, model.tok_embeddings)
        # FullyShardConfig.apply_to_decoder's explicit forward prefetch of the
        # first decoder layer.
        forward_prefetch = [decoder_layers[0]] if explicit_prefetch else []

        def keep_unsharded(*_) -> None:
            embedding.set_reshard_after_forward(False)
            embedding.set_modules_to_forward_prefetch([])

        def reshard(*_) -> None:
            embedding.reshard()
            embedding.set_reshard_after_forward(True)
            embedding.set_modules_to_forward_prefetch(forward_prefetch)

        cast(nn.Module, decoder_layers[-1]).register_forward_hook(keep_unsharded)
        model.mtp_layers[-1].register_forward_hook(reshard)

    @torch.no_grad()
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
    ) -> torch.Tensor:
        # FSDP2's grads are DTensors, which carry their meshes, edp_mesh included.
        del edp_mesh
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
            pp_mesh=pp_mesh,
        )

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
