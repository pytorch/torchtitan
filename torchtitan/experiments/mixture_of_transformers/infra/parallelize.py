# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-parallel layouts and FSDP2 storage for the packed multimodal decoder."""

from collections.abc import Callable

import spmd_types as spmd
import torch
from torch import nn
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, fully_shard
from torch.distributed.tensor import Shard

from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.config.configs import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp import (
    decoder_storage_sharding_units,
    disable_fsdp_gradient_division,
    enable_fsdp_symm_mem,
    linear_param_shard_placements,
    mixed_precision_policy,
    resolve_fsdp_mesh,
)
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.decoder_sharding import (
    decoder_input_sharding,
    dense_activation_placement,
    dense_param_placement,
    replicated_activation_placement,
    residual_activation_placement,
    token_id_placement,
)


def input_shardings() -> dict[str, spmd.SpmdType]:
    layouts = decoder_input_sharding()
    for name in ("modality_ids", "doc_ids", "split_ids", "split_modes"):
        layouts[name] = token_id_placement()
    layouts["latents"] = residual_activation_placement(enable_sp=False)
    return layouts


def projection_sharding(*, columnwise: bool) -> ShardingConfig:
    """TP splits [modality, out, in] on out for QKV/W1/W3 and in for WO/W2."""
    features = dense_activation_placement(tp=spmd.S(-1), cp=spmd.S(0))
    partial = dense_activation_placement(tp=spmd.P, cp=spmd.S(0))
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=spmd.S(1 if columnwise else 2))
        },
        input_shardings={
            "input": replicated_activation_placement() if columnwise else features
        },
        output_shardings=features if columnwise else partial,
        local_spmd=True,
    )


def reduce_tp_output(output: torch.Tensor) -> torch.Tensor:
    """Finish a row-parallel projection before adding the residual."""
    group = spmd_mesh_group("tp")
    if group is None:
        return output
    return spmd.redistribute(
        output,
        group,
        src=spmd.P,
        dst=spmd.I,
        backward_options={"op_dtype": output.dtype},
    )


def shard_placement_fn(
    module: nn.Module, *, dp_world_size: int
) -> Callable[[nn.Parameter], Shard | None]:
    """Keep the modality dimension intact when FSDP has more shards than modalities."""
    placements = linear_param_shard_placements(module, include_unstacked_grouped=True)
    return {
        param: shard
        for param, shard in placements.items()
        if dp_world_size > param.shape[0]
    }.get


def apply_fsdp(
    model: Decoder,
    *,
    parallelism_context: ParallelismContext,
    precision: PrecisionConfig,
    parallelism: ParallelismConfig,
) -> None:
    """Use the standard decoder units, with row sharding for fixed-route linears."""
    storage = parallelism_context.storage_sharding
    if not isinstance(storage, FullyShardConfig) or storage.unshard_in_current_stream:
        raise ValueError("This decoder requires FSDP2 with default stream scheduling")
    mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
    embedding, head, blocks = decoder_storage_sharding_units(
        model,
        dp_mesh=mesh,
        reshard_after_forward_policy=storage.reshard_after_forward,
        pp_enabled=parallelism_context.pp_enabled,
    )
    policy = mixed_precision_policy(
        model,
        param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
        reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
        cast_forward_inputs=False,
    )
    options = {"mesh": mesh, "dp_mesh_dims": dp_mesh_dims, "mp_policy": policy}
    if storage.enable_cpu_offloading:
        options["offload_policy"] = CPUOffloadPolicy()
    # CP is part of FSDP's shard group. DP replicas and TP ranks are not.
    dp_world_size = parallelism_context.dp_shard * parallelism_context.cp
    for unit in (embedding, *blocks, head):
        if unit is None:
            continue
        fully_shard(
            unit.modules,
            **options,
            reshard_after_forward=unit.reshard_after_forward,
            shard_placement_fn=shard_placement_fn(
                unit.modules[0], dp_world_size=dp_world_size
            ),
        )
    fully_shard(model, **options)
    enable_fsdp_symm_mem(model, storage.symm_mem_scope)
    disable_fsdp_gradient_division(model)
    if mesh.device_type == "cpu":
        # Gloo has no PREMUL_SUM for the trainer's explicit divide factor of 1.
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_force_sum_reduction_for_comms(True)
