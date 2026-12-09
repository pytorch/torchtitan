# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any

import spmd_types as spmd
import torch
from spmd_types import SpmdType

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.base.sharding import ShardingConfig

DP = MeshAxisName.DP
CP = MeshAxisName.CP
TP = MeshAxisName.TP


def dense_param_placement(*, tp: spmd.PerMeshAxisSpmdType) -> SpmdType:
    """Placement for dense-path params/buffers.

    DP/CP axes are spmd.R; the DTensor bridge unfolds DP into storage axes.
    TP placement is caller-specified.
    """
    return SpmdType(
        {
            DP: spmd.R,
            CP: spmd.R,
            TP: tp,
        }
    )


def dense_activation_placement(
    *,
    tp: spmd.PerMeshAxisSpmdType,
    cp: spmd.PerMeshAxisSpmdType,
) -> SpmdType:
    """Placement for dense-path activations.

    DP is token-sharded. CP and TP placements are caller-specified. Tensor
    dimensions not listed in the PartitionSpec are replicated.
    """
    cp_shards_tokens = isinstance(cp, spmd.Shard)
    tp_shards_features = isinstance(tp, spmd.Shard)
    return SpmdType(
        {
            DP: spmd.V,
            CP: spmd.V if cp_shards_tokens else cp,
            TP: spmd.V if tp_shards_features else tp,
        },
        partition_spec=spmd.PartitionSpec(
            (DP, CP) if cp_shards_tokens else DP,
            TP if tp_shards_features else None,
        ),
    )


def token_id_placement(*, enable_sp: bool = False) -> SpmdType:
    """Placement for decoder token IDs with shape ``(tokens,)``.

    When sequence parallelism is enabled, TP also shards the token dimension.
    """
    return SpmdType(
        {
            DP: spmd.V,
            CP: spmd.V,
            TP: spmd.V if enable_sp else spmd.R,
        },
        partition_spec=spmd.PartitionSpec((DP, CP, TP) if enable_sp else (DP, CP)),
    )


def attention_activation_placement(
    *, cp: spmd.PerMeshAxisSpmdType = spmd.S(0)
) -> SpmdType:
    """Placement for attention activations with shape ``(tokens, heads, dim)``."""
    if isinstance(cp, spmd.Shard):
        return SpmdType(
            {
                DP: spmd.V,
                CP: spmd.V,
                TP: spmd.V,
            },
            partition_spec=spmd.PartitionSpec((DP, CP), TP, None),
        )
    return SpmdType(
        {
            DP: spmd.S(0),
            CP: cp,
            TP: spmd.S(1),
        }
    )


def dense_sequence_parallel_placement() -> SpmdType:
    """Sequence-parallel ``(tokens, hidden)`` activation placement."""
    return SpmdType(
        {
            DP: spmd.V,
            CP: spmd.V,
            TP: spmd.V,
        },
        partition_spec=spmd.PartitionSpec((DP, CP, TP), None),
    )


def decoder_input_sharding() -> dict[str, SpmdType]:
    """Default ``input_sharding`` for decoder-only models."""
    return {
        "input": token_id_placement(),
        "positions": token_id_placement(),
        "padding_mask": token_id_placement(),
        "labels": SpmdType(
            {DP: spmd.V, CP: spmd.V, TP: spmd.I},
            partition_spec=spmd.PartitionSpec((DP, CP)),
        ),
    }


def loss_kwarg_sharding(
    loss_kwargs: dict[str, Any], labels_sharding: SpmdType
) -> dict[str, SpmdType]:
    """Shard each loss kwarg like the labels along tokens, and replicate any trailing dims.

    Non-tensor kwargs keep the labels' layout (SPMD annotation and CP skip them), as does every
    kwarg when the labels have no partition spec.

    Example:

        labels [T]                        -> PartitionSpec((DP, CP))
        generator_logprobs [T]            -> PartitionSpec((DP, CP))
        generator_topk_token_ids [T, k]   -> PartitionSpec((DP, CP), None)
    """
    if labels_sharding.partition_spec is None:
        return dict.fromkeys(loss_kwargs, labels_sharding)
    labels_spec = tuple(labels_sharding.partition_spec)
    shardings = {}
    for name, value in loss_kwargs.items():
        num_trailing_dims = (
            value.ndim - len(labels_spec) if isinstance(value, torch.Tensor) else 0
        )
        shardings[name] = SpmdType(
            labels_sharding.local_type,
            partition_spec=spmd.PartitionSpec(
                *labels_spec, *[None] * num_trailing_dims
            ),
        )
    return shardings


def colwise_sharding_config(*, input_layout: SpmdType) -> ShardingConfig:
    """Sharding contract for a column-parallel projection boundary."""
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=spmd.S(0)),
            "bias": dense_param_placement(tp=spmd.S(0)),
        },
        input_shardings={"input": input_layout},
        output_shardings=dense_activation_placement(tp=spmd.S(-1), cp=spmd.S(0)),
    )


def stacked_colwise_sharding_config(*, input_layout: SpmdType) -> ShardingConfig:
    """Shard each ``[F, D]`` matrix in a ``[N, F, D]`` weight over ``F``.

    The input is ``[T, D]`` and the output is ``[T, N, F]``. DP and CP shard
    tokens while TP shards the per-matrix output features.
    """
    weight_NFD_layout = dense_param_placement(tp=spmd.S(1))
    bias_NF_layout = dense_param_placement(tp=spmd.S(1))
    output_TNF_layout = SpmdType(
        {DP: spmd.V, CP: spmd.V, TP: spmd.V},
        partition_spec=spmd.PartitionSpec((DP, CP), None, TP),
    )
    return ShardingConfig(
        state_shardings={
            "weight": weight_NFD_layout,
            "bias": bias_NF_layout,
        },
        input_shardings={"input": input_layout},
        output_shardings=output_TNF_layout,
        # Flattening [N, F, D] sharded on F produces a strided shard, which
        # global SPMD typechecking cannot represent. Keep the local projection
        # opaque while declaring its physical input and output layouts here.
        # ColumnParallelLinear still owns the input redistribution.
        local_spmd=True,
    )


def rowwise_sharding_config(
    *,
    output_layout: SpmdType,
) -> ShardingConfig:
    """Sharding contract for a row-parallel projection boundary."""
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=spmd.S(1)),
            "bias": dense_param_placement(tp=spmd.I),
        },
        input_shardings={
            "input": dense_activation_placement(tp=spmd.S(-1), cp=spmd.S(0))
        },
        output_shardings=output_layout,
    )


def norm_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """
    Norm sharding.
    Weight is unsharded@TP: R if SP (pending BWD AR handled by FSDP), else I.
    """
    state = {"weight": dense_param_placement(tp=spmd.R if enable_sp else spmd.I)}
    activation = residual_activation_placement(enable_sp=enable_sp)
    return ShardingConfig(
        state_shardings=state,
        input_shardings={"input": activation},
        output_shardings=activation,
    )


def replicated_activation_placement() -> SpmdType:
    """``(tokens, hidden)`` activation gathered to Replicate across TP."""
    return dense_activation_placement(tp=spmd.R, cp=spmd.S(0))


def residual_activation_placement(*, enable_sp: bool) -> SpmdType:
    """Placement of the ``(tokens, hidden)`` residual stream between blocks.

    Sequence-parallel when ``enable_sp``; otherwise TP-invariant.
    """
    if enable_sp:
        return dense_sequence_parallel_placement()
    return dense_activation_placement(tp=spmd.I, cp=spmd.S(0))


def replicated_state_sharding_config(*names: str) -> ShardingConfig:
    """Replicate the named states across TP; no activation contract."""
    return ShardingConfig(
        state_shardings={name: dense_param_placement(tp=spmd.R) for name in names},
    )


def rope_cache_sharding_config() -> ShardingConfig:
    """Replicate a RoPE cache buffer across TP."""
    return replicated_state_sharding_config("cache")


def head_norm_sharding_config() -> ShardingConfig:
    """Norm over ``(tokens, heads, dim)`` activations sharded on heads.

    Used for QK norms; independent of sequence parallelism.
    """
    head_layout = attention_activation_placement()
    return ShardingConfig(
        state_shardings={"weight": dense_param_placement(tp=spmd.R)},
        input_shardings={"input": head_layout},
        output_shardings=head_layout,
    )


def gqa_attention_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """GQA attention boundary: ``x_TD`` in and out in the residual layout.

    The block gathers its input to Replicate internally and uses the
    attention layer's local RoPE cache.
    """
    layout = residual_activation_placement(enable_sp=enable_sp)
    return ShardingConfig(
        input_shardings={"x_TD": layout},
        output_shardings=layout,
    )


def inner_attention_local_spmd_sharding_config() -> ShardingConfig:
    """Localize TNH attention inputs without changing their placements.

    q/k use ``(T, H, K)`` and v uses ``(T, H, V)``. DP/CP shard T and TP
    shards H. CP collectives run inside the CP kernels; the enclosing
    attention module issues the TP collectives explicitly.
    The local SPMD boundary converts annotated tensors to local tensors before
    the kernel runs, then wraps outputs back.

    TODO(fegin): drop the TP caveat once TP moves to the same mechanism.
    """
    placements = attention_activation_placement()
    return ShardingConfig(
        input_shardings={
            "q_THK": placements,
            "k_THK": placements,
            "v_THV": placements,
        },
        output_shardings=placements,
        local_spmd=True,
    )


def mla_attention_local_spmd_sharding_config() -> ShardingConfig:
    """Localize compact MLA inputs without changing their placements."""
    head_placement = attention_activation_placement()
    headless_placement = dense_activation_placement(tp=spmd.R, cp=spmd.S(0))
    inputs = {
        "q_THK": head_placement,
        "kv_c_normed_TL": headless_placement,
        "k_shared_TR": headless_placement,
    }
    return ShardingConfig(
        input_shardings=inputs,
        output_shardings=head_placement,
        local_spmd=True,
    )


def mla_kv_projection_sharding_config(
    *, cp: spmd.PerMeshAxisSpmdType
) -> ShardingConfig:
    """Shard MLA projection weights on TP and assert the backend's CP layout.

    The projection takes replicated CP inputs after latent all-gather, or
    token-sharded CP inputs before Ulysses all-to-all.
    """
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=spmd.S(0)),
            "bias": dense_param_placement(tp=spmd.S(0)),
        },
        input_shardings={
            "input": dense_activation_placement(tp=spmd.R, cp=cp),
        },
        output_shardings=dense_activation_placement(tp=spmd.S(-1), cp=cp),
    )


def feed_forward_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """Dense FFN boundary: ``x`` in and out in the residual layout."""
    layout = residual_activation_placement(enable_sp=enable_sp)
    return ShardingConfig(
        input_shardings={"x": layout},
        output_shardings=layout,
    )


def token_embedding_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """``VocabParallelEmbedding`` whose output enters the residual layout.

    The module reduces its TP-partial lookup (and sequence-scatters it under
    SP) itself.
    """
    return ShardingConfig(
        state_shardings={"weight": dense_param_placement(tp=spmd.S(0))},
        input_shardings={"input": token_id_placement()},
        output_shardings=residual_activation_placement(enable_sp=enable_sp),
    )


def replicated_input_colwise_sharding_config() -> ShardingConfig:
    """Column-parallel projection of an input already gathered to Replicate.

    Used where one module boundary gathers an input shared by several
    projections (e.g. MLA up-projections, gated attention projections).
    """
    return colwise_sharding_config(input_layout=replicated_activation_placement())


def cp_vocab_parallel_lm_head_sharding_config() -> ShardingConfig:
    """``lm_head`` whose vocab is sharded over CP instead of TP.

    ``ChunkedLossWrapper`` detects this config and all-gathers the hidden
    states over CP before calling it, so its input is CP-replicated and its
    logits are ``[tokens, vocab / cp]``. TP must be 1.
    """
    return ShardingConfig(
        state_shardings={"weight": SpmdType({DP: spmd.R, CP: spmd.S(0), TP: spmd.R})},
        input_shardings={"input": dense_activation_placement(tp=spmd.R, cp=spmd.R)},
        output_shardings=SpmdType(
            {DP: spmd.V, CP: spmd.V, TP: spmd.R},
            partition_spec=spmd.PartitionSpec(DP, CP),
        ),
    )


def cp_vocab_parallel_token_embedding_sharding_config() -> ShardingConfig:
    """Token embedding whose vocab is sharded over CP instead of TP.

    ``VocabParallelEmbedding`` all-gathers the token IDs over CP, looks up its
    vocab slice for all CP tokens, and reduce-scatters the CP-partial output
    back to the local tokens. TP must be 1.
    """
    return ShardingConfig(
        state_shardings={"weight": SpmdType({DP: spmd.R, CP: spmd.S(0), TP: spmd.R})},
        input_shardings={"input": token_id_placement()},
        output_shardings=residual_activation_placement(enable_sp=False),
    )


def vocab_sharded_on_cp(sharding_config: ShardingConfig | None) -> bool:
    """Whether an embedding or ``lm_head`` sharding config shards the vocab
    (weight dim 0) over CP."""
    if sharding_config is None or "weight" not in sharding_config.state_shardings:
        return False
    weight = sharding_config.state_shardings["weight"]
    return isinstance(weight.local_type.get(CP), spmd.Shard)


def lm_head_sharding_config() -> ShardingConfig:
    """Vocab-sharded ``lm_head`` over replicated hidden states."""
    replicated = replicated_activation_placement()
    vocab_sharded = dense_activation_placement(tp=spmd.S(-1), cp=spmd.S(0))
    return ShardingConfig(
        state_shardings={"weight": dense_param_placement(tp=spmd.S(0))},
        input_shardings={"input": replicated},
        output_shardings=vocab_sharded,
    )
