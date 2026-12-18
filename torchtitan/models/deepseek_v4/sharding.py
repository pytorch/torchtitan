# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Declarative sharding configs for DeepSeek V4 components.

``flavors.py`` sets these on each component config as it builds it.
"""

import spmd_types as spmd
from spmd_types import SpmdType

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.decoder_sharding import (
    attention_activation_placement,
    dense_activation_placement,
    dense_param_placement,
    residual_activation_placement,
    token_id_placement,
)
from torchtitan.models.common.moe.sharding import router_sharding_config

_dense_param_rep = dense_param_placement(tp=spmd.R)
_attn_sink_placement = dense_param_placement(tp=spmd.S(0))
DP = MeshAxisName.DP
CP = MeshAxisName.CP
TP = MeshAxisName.TP


def hc_head_input_sequence_parallel_placement():
    return SpmdType(
        {
            DP: spmd.V,
            CP: spmd.V,
            TP: spmd.V,
        },
        partition_spec=spmd.PartitionSpec((DP, CP, TP), None, None),
    )


def hc_mix_sequence_parallel_placement():
    return SpmdType(
        {
            DP: spmd.V,
            CP: spmd.V,
            TP: spmd.V,
        },
        partition_spec=spmd.PartitionSpec((DP, CP, TP), None),
    )


def _invariant_token_placement_3d() -> SpmdType:
    """TP-invariant tokens with two trailing replicated dimensions."""
    return SpmdType(
        {DP: spmd.V, CP: spmd.V, TP: spmd.I},
        partition_spec=spmd.PartitionSpec((DP, CP), None, None),
    )


def _hc_branch_placement(*, enable_sp: bool) -> SpmdType:
    """Placement of the ``(tokens, hc_mult, dim)`` hyper-connection branches."""
    if enable_sp:
        return hc_head_input_sequence_parallel_placement()
    return _invariant_token_placement_3d()


def _hc_mix_placement(*, enable_sp: bool) -> SpmdType:
    """Placement of the ``(tokens, hc_mult)`` hyper-connection mix weights."""
    if enable_sp:
        return hc_mix_sequence_parallel_placement()
    return dense_activation_placement(tp=spmd.I, cp=spmd.S(0))


def _hc_state_shardings(*, enable_sp: bool) -> dict[str, SpmdType]:
    # SP: per-rank grads are partial (summed over TP); no SP: each rank has the full grad.
    placement = dense_param_placement(tp=spmd.R if enable_sp else spmd.I)
    return {
        "hc_fn": placement,
        "hc_base": placement,
        "hc_scale": placement,
    }


def dsa_inner_attention_sharding_config(*, compress_ratio: int) -> ShardingConfig:
    """Local-SPMD sparse attention kernel with queries sharded on heads."""
    query_states = attention_activation_placement()
    replicated_activation = dense_activation_placement(tp=spmd.R, cp=spmd.S(0))
    invariant = dense_activation_placement(tp=spmd.I, cp=spmd.S(0))
    input_shardings = {
        "q": query_states,
        "swa_k": replicated_activation,
    }
    if compress_ratio == 4:
        input_shardings.update(
            {
                "cmp_k": replicated_activation,
                "topk_indices": invariant,
                "topk_scores": invariant,
                "attn_sink": _attn_sink_placement,
                "padding_mask_T": token_id_placement(),
            }
        )
    elif compress_ratio > 1:
        input_shardings.update(
            {
                "cmp_k": replicated_activation,
                "attn_sink": _attn_sink_placement,
            }
        )
    else:
        input_shardings["attn_sink"] = _attn_sink_placement

    return ShardingConfig(
        input_shardings=input_shardings,
        output_shardings=query_states,
        local_spmd=True,
    )


def attention_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """Attention boundary: ``x`` enters in the residual layout."""
    return ShardingConfig(
        input_shardings={
            "x": residual_activation_placement(enable_sp=enable_sp),
        },
    )


def wo_a_sharding_config() -> ShardingConfig:
    """``wo_a`` holds a grouped LoRA-A weight used via einsum (not a standard
    matmul). Colwise sharding distributes the weight along dim-0."""
    return ShardingConfig(
        state_shardings={"weight": dense_param_placement(tp=spmd.S(0))}
    )


def attn_sink_sharding_config() -> ShardingConfig:
    """``attn_sink`` holds a ``(n_heads, 1)`` weight used as a head-wise
    vector in sparse attention, so shard it on the head dimension under TP."""
    return ShardingConfig(
        state_shardings={"weight": _attn_sink_placement},
    )


def compressor_sharding_config(*, tp: spmd.PerMeshAxisSpmdType) -> ShardingConfig:
    """Place the compressor's absolute position embedding along TP."""
    return ShardingConfig(
        state_shardings={"ape": dense_param_placement(tp=tp)},
    )


def indexer_sharding_config() -> ShardingConfig:
    """Indexer boundary: gather ``x`` and ``qr`` across TP."""
    replicated_activation = dense_activation_placement(tp=spmd.R, cp=spmd.S(0))
    return ShardingConfig(
        input_shardings={
            "x": replicated_activation,
            "qr": replicated_activation,
        },
    )


def inner_indexer_sharding_config() -> ShardingConfig:
    """Local-SPMD selection boundary over TP-invariant indexer features."""
    invariant = dense_activation_placement(tp=spmd.I, cp=spmd.S(0))
    return ShardingConfig(
        input_shardings={
            "idx_q": _invariant_token_placement_3d(),
            "idx_k": invariant,
            "idx_w": invariant,
        },
        output_shardings=(invariant, invariant),
        local_spmd=True,
    )


def hc_pre_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """Hyper-connection pre-mix: branches in, ``(x, post, comb)`` out."""
    hc_branch_layout = _hc_branch_placement(enable_sp=enable_sp)
    return ShardingConfig(
        state_shardings=_hc_state_shardings(enable_sp=enable_sp),
        input_shardings={"x": hc_branch_layout},
        output_shardings=(
            residual_activation_placement(enable_sp=enable_sp),
            _hc_mix_placement(enable_sp=enable_sp),
            hc_branch_layout,
        ),
    )


def hc_post_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """Hyper-connection post-mix back into the branches."""
    hc_branch_layout = _hc_branch_placement(enable_sp=enable_sp)
    return ShardingConfig(
        input_shardings={
            "x": residual_activation_placement(enable_sp=enable_sp),
            "residual": hc_branch_layout,
            "post": _hc_mix_placement(enable_sp=enable_sp),
            "comb": hc_branch_layout,
        },
        output_shardings=hc_branch_layout,
    )


def hc_head_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """Root or MTP hyper-connection head: branches in, residual layout out."""
    return ShardingConfig(
        state_shardings=_hc_state_shardings(enable_sp=enable_sp),
        input_shardings={"x": _hc_branch_placement(enable_sp=enable_sp)},
        output_shardings=residual_activation_placement(enable_sp=enable_sp),
    )


def deepseek_v4_router_sharding_config(
    *, layer_id: int, n_hash_layers: int
) -> ShardingConfig:
    """Router sharding; hash-routed layers also replicate ``tid2eid``."""
    config = router_sharding_config()
    if layer_id < n_hash_layers:
        config.state_shardings["tid2eid"] = _dense_param_rep
    return config


def mtp_input_sharding_config(*, enable_sp: bool, hc_branches: bool) -> ShardingConfig:
    """MTP input norm or projection over the token embedding or, with
    ``hc_branches``, the previous depth's hyper-connection branches.
    Weight is unsharded@TP: R if SP (pending BWD AR handled by FSDP), else I.
    """
    activation = (
        _hc_branch_placement(enable_sp=enable_sp)
        if hc_branches
        else residual_activation_placement(enable_sp=enable_sp)
    )
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=spmd.R if enable_sp else spmd.I)
        },
        input_shardings={"input": activation},
        output_shardings=activation,
    )


def mtp_block_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """MTP block boundary: hyper-connection branches and the prediction."""
    hc_branch_layout = _hc_branch_placement(enable_sp=enable_sp)
    return ShardingConfig(
        input_shardings={
            "mtp_input_embed": residual_activation_placement(enable_sp=enable_sp),
            "prev_hc_hidden": hc_branch_layout,
            "mtp_input_ids_T": token_id_placement(),
            "mtp_input_valid_mask": token_id_placement(),
        },
        output_shardings=(
            hc_branch_layout,
            residual_activation_placement(enable_sp=enable_sp),
        ),
    )
