# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Released architecture and reduced text/multimodal feature configurations."""

import math
from dataclasses import replace
from functools import partial
from typing import Any

import spmd_types as spmd
import torch.nn as nn

from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import (
    Conv1d,
    GELU,
    Identity,
    Linear,
    RowParallelLinear,
    Sigmoid,
    Softmax,
    VocabParallelEmbedding,
)
from torchtitan.models.common.config_utils import (
    fused_gate_up_param_init,
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
    make_shared_expert_down_proj_config,
)
from torchtitan.models.common.decoder_sharding import (
    dense_param_placement,
    head_norm_sharding_config,
    lm_head_sharding_config,
    replicated_activation_placement,
    replicated_input_colwise_sharding_config,
    residual_activation_placement,
    rope_cache_sharding_config,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.moe.sharding import shared_experts_sharding_config
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.qwen3_5.flavors import (
    make_qwen35_deltanet_config,
    make_qwen35_vision_encoder_config,
)
from torchtitan.models.qwen3_5.model import OffsetRMSNorm
from torchtitan.models.qwen3_5.moe import SigmoidGatedFeedForward
from torchtitan.models.qwen3_5.sharding import (
    attention_sharding_config,
    gated_rms_norm_sharding_config,
    sigmoid_gate_sharding_config,
    sigmoid_gated_w13_sharding_config,
)

from .attention import (
    MRoPE,
    QSAAttention,
    QSAIndexer,
    QSAIndexerLoss,
    QSAInnerAttention,
    SplitLinear,
)
from .embedding import NGramEmbedding, NGramTable, PLELayer
from .gdn import SplitInProjGDN
from .model import (
    GatedResidual,
    Qwen38FlashNextBlock,
    Qwen38FlashNextModel,
    Qwen38FlashNextMultimodalModel,
)
from .norm import GroupedOffsetRMSNorm, InputDtypeGatedRMSNorm
from .sharding import (
    block_sharding,
    grouped_norm_sharding,
    indexer_sharding,
    ngram_embedding_sharding,
    ngram_table_sharding,
    ple_sharding,
    qsa_inner_sharding,
    residual_mixer_sharding,
    unsharded_linear_sharding,
)

_LINEAR_INIT = {
    "weight": partial(nn.init.trunc_normal_, std=0.02),
    "bias": nn.init.zeros_,
}
_OFFSET_NORM_INIT = {"weight": nn.init.zeros_}
_EMBEDDING_INIT = {"weight": partial(nn.init.normal_, std=0.02)}


def _depth_init(layer_id):
    return {
        "weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(0.02, layer_id)),
        "bias": nn.init.zeros_,
    }


def _grouped_norm(dim, *, group_size, layout):
    return GroupedOffsetRMSNorm.Config(
        dim=dim,
        group_size=group_size,
        eps=1e-6,
        param_init=_OFFSET_NORM_INIT,
        sharding_config=grouped_norm_sharding(layout),
    )


# Pad the fused [down | inject] rows (e.g. 320 + 4 = 324 -> 352) to a multiple of 32
# so cuBLAS picks a fast TensorCore GEMM kernel and weights stay MXFP8-eligible.
_GATED_RESIDUAL_PROJ_ALIGN = 32


def _gated_residual(*, dim, num_streams, rank, enable_sp, use_combine=True):
    layout = residual_activation_placement(enable_sp=enable_sp)
    channels = dim * num_streams

    def linear(in_features, out_features):
        return Linear.Config(
            in_features=in_features,
            out_features=out_features,
            param_init=_LINEAR_INIT,
            sharding_config=unsharded_linear_sharding(layout),
        )

    if use_combine:
        down_out_features = (
            (rank + num_streams + _GATED_RESIDUAL_PROJ_ALIGN - 1)
            // _GATED_RESIDUAL_PROJ_ALIGN
            * _GATED_RESIDUAL_PROJ_ALIGN
        )
    else:
        down_out_features = rank

    return GatedResidual.Config(
        dim=dim,
        num_streams=num_streams,
        use_combine=use_combine,
        hc_norm=_grouped_norm(channels, group_size=dim, layout=layout),
        input_mix_weight_down=linear(channels, down_out_features),
        input_mix_weight_up=linear(rank, channels),
        sharding_config=residual_mixer_sharding(
            enable_sp=enable_sp, use_combine=use_combine
        ),
    )


def _ngram_vocab_sizes(base: int, num_heads: int) -> tuple[int, ...]:
    """Successive distinct primes from ``base``: one n-gram table size per hash head."""
    sizes = []
    candidate = base
    while len(sizes) < num_heads:
        if candidate >= 2 and all(
            candidate % divisor for divisor in range(2, math.isqrt(candidate) + 1)
        ):
            sizes.append(candidate)
        candidate += 1
    return tuple(sizes)


def _ple_config(
    *,
    dim,
    num_streams,
    vocab_size,
    eos_token_id,
    embed_dim,
    heads_per_ngram,
    vocab_base,
    split_parts,
    table_divisible_by,
):
    layout = replicated_activation_placement()
    sizes = _ngram_vocab_sizes(vocab_base, heads_per_ngram * 2)
    table_rows = (
        (sum(sizes) + table_divisible_by - 1) // table_divisible_by
    ) * table_divisible_by

    def linear(out_features):
        return Linear.Config(
            in_features=embed_dim,
            out_features=out_features,
            param_init=_LINEAR_INIT,
            sharding_config=unsharded_linear_sharding(layout),
        )

    return PLELayer.Config(
        dim=dim,
        num_streams=num_streams,
        ple_embedding=NGramEmbedding.Config(
            ngram_size=3,
            heads_per_ngram=heads_per_ngram,
            vocab_size=vocab_size,
            head_vocab_sizes=sizes,
            eos_token_id=eos_token_id,
            split_ngram_parts=split_parts,
            ngram_embedding=NGramTable.Config(
                num_embeddings=table_rows,
                embedding_dim=embed_dim // (heads_per_ngram * 2),
                param_init=_EMBEDDING_INIT,
                sharding_config=ngram_table_sharding(),
            ),
            sharding_config=ngram_embedding_sharding(),
        ),
        key_proj=linear(dim * num_streams),
        value_proj=linear(dim),
        norm_key=_grouped_norm(dim * num_streams, group_size=dim, layout=layout),
        norm_query=_grouped_norm(dim * num_streams, group_size=dim, layout=layout),
        norm_conv=_grouped_norm(dim * num_streams, group_size=dim, layout=layout),
        conv1d=Conv1d.Config(
            in_channels=dim * num_streams,
            out_channels=dim * num_streams,
            kernel_size=4,
            groups=dim * num_streams,
            bias=False,
            param_init={"weight": nn.init.zeros_},
            sharding_config=ShardingConfig(
                state_shardings={"weight": dense_param_placement(tp=spmd.R)}
            ),
        ),
        sharding_config=ple_sharding(),
    )


def _shared_experts_config(*, dim, hidden_dim, layer_id, enable_sp):
    return SigmoidGatedFeedForward.Config(
        w13=Linear.Config(
            in_features=dim,
            out_features=hidden_dim,
            num_linears=2,
            param_init=fused_gate_up_param_init(_LINEAR_INIT, _LINEAR_INIT),
            sharding_config=sigmoid_gated_w13_sharding_config(),
        ),
        w2=make_shared_expert_down_proj_config(
            in_features=hidden_dim,
            out_features=dim,
            param_init=_depth_init(layer_id),
            enable_sp=enable_sp,
        ),
        gate=Linear.Config(
            in_features=dim,
            out_features=1,
            param_init=_LINEAR_INIT,
            sharding_config=sigmoid_gate_sharding_config(),
        ),
        sharding_config=shared_experts_sharding_config(enable_sp=enable_sp),
    )


def _split_linear(config, *, num_groups, projection_features):
    assert config.sharding_config is not None
    return SplitLinear.Config(
        in_features=config.in_features,
        out_features=config.out_features,
        sharding_config=replace(config.sharding_config, state_shardings={}),
        inplace_wgrad_accum=False,
        projection=replace(
            config, out_features=projection_features, inplace_wgrad_accum=False
        ),
        gates=replace(
            config,
            out_features=config.out_features - projection_features,
            inplace_wgrad_accum=False,
        ),
        num_groups=num_groups,
    )


def _qsa_config(
    *,
    dim,
    num_heads,
    head_dim,
    rotary_dim,
    index_head_dim,
    rope,
    layer_id,
    token_budget,
    enable_sp,
    indexer_loss,
):
    replicated = replicated_activation_placement()

    def norm():
        return OffsetRMSNorm.Config(
            dim=head_dim,
            eps=1e-6,
            param_init=_OFFSET_NORM_INIT,
            sharding_config=head_norm_sharding_config(),
        )

    def norm_index():
        return OffsetRMSNorm.Config(
            dim=index_head_dim,
            eps=1e-6,
            param_init=_OFFSET_NORM_INIT,
            sharding_config=ShardingConfig(
                state_shardings={"weight": dense_param_placement(tp=spmd.R)}
            ),
        )

    loss = (
        None
        if indexer_loss is None
        else replace(
            indexer_loss,
            sharding_config=ShardingConfig(
                state_shardings={"instance_acc": dense_param_placement(tp=spmd.R)}
            ),
        )
    )
    return QSAAttention.Config(
        n_heads=num_heads,
        n_kv_heads=2,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        rope=replace(rope, sharding_config=rope_cache_sharding_config()),
        wq=_split_linear(
            Linear.Config(
                in_features=dim,
                out_features=num_heads * head_dim * 2,
                param_init=_LINEAR_INIT,
                sharding_config=replicated_input_colwise_sharding_config(),
            ),
            num_groups=num_heads,
            projection_features=num_heads * head_dim,
        ),
        wk=Linear.Config(
            in_features=dim,
            out_features=2 * head_dim,
            param_init=_LINEAR_INIT,
            sharding_config=replicated_input_colwise_sharding_config(),
        ),
        wv=Linear.Config(
            in_features=dim,
            out_features=2 * head_dim,
            param_init=_LINEAR_INIT,
            sharding_config=replicated_input_colwise_sharding_config(),
        ),
        wo=RowParallelLinear.Config(
            in_features=num_heads * head_dim,
            out_features=dim,
            param_init=_depth_init(layer_id),
            sharding_config=rowwise_sharding_config(
                output_layout=residual_activation_placement(enable_sp=enable_sp)
            ),
        ),
        q_norm=norm(),
        k_norm=norm(),
        inner_attention=QSAInnerAttention.Config(
            compress_ratio=4,
            indexer_loss=loss,
            sharding_config=qsa_inner_sharding(),
        ),
        indexer=QSAIndexer.Config(
            num_heads=4,
            head_dim=index_head_dim,
            rotary_dim=rotary_dim,
            token_budget=token_budget,
            compress_ratio=4,
            index_qk_proj=Linear.Config(
                in_features=dim,
                out_features=5 * index_head_dim,
                param_init=_LINEAR_INIT,
                sharding_config=unsharded_linear_sharding(replicated),
            ),
            q_layernorm=norm_index(),
            k_layernorm=norm_index(),
            rope=replace(rope, sharding_config=rope_cache_sharding_config()),
            sharding_config=indexer_sharding(),
        ),
        sharding_config=attention_sharding_config(enable_sp=enable_sp),
    )


def make_flash_next_config(
    *,
    dim,
    num_layers,
    num_experts,
    top_k,
    moe_hidden_dim,
    hc_rank,
    num_qsa_heads,
    n_key_heads,
    n_value_heads,
    head_dim,
    rotary_dim,
    index_head_dim,
    vocab_size,
    eos_token_id,
    mrope_section,
    heads_per_ngram,
    split_parts,
    ple_vocab_base,
    ple_table_divisible_by,
    qsa_token_budget,
    vision_dim,
    vision_ffn_dim,
    vision_layers,
    vision_heads,
    vision_position_embeddings,
    multimodal,
    seq_len,
    parallelism,
    indexer_loss,
):
    """Build a Flash-Next architecture config from its sizes.

    Flavors of this architecture (Flash-Next's and Qwen4's) bind the sizes.
    Raises ``ValueError`` on parallelism the architecture does not support.
    """
    enable_sp = parallelism.enable_sequence_parallel
    rope = MRoPE.Config(
        dim=rotary_dim,
        max_context_length=seq_len,
        theta=10_000_000,
        mrope_section=mrope_section,
    )
    num_streams = 4
    layers = []
    for layer_id in range(num_layers):
        router = make_router_config(
            dim=dim,
            num_experts=num_experts,
            gate_param_init=_depth_init(layer_id),
            top_k=top_k,
            score_func=Softmax.Config(),
            route_norm=True,
        )
        feed_forward = make_moe_config(
            num_experts=num_experts,
            router=router,
            routed_experts=make_routed_experts_config(
                dim=dim,
                hidden_dim=moe_hidden_dim,
                num_experts=num_experts,
                top_k=top_k,
                param_init={
                    "w1_EFD": _LINEAR_INIT["weight"],
                    "w2_EDF": _depth_init(layer_id)["weight"],
                    "w3_EFD": _LINEAR_INIT["weight"],
                },
                enable_ep=parallelism.expert_parallel_degree > 1,
            ),
            shared_experts=_shared_experts_config(
                dim=dim,
                hidden_dim=moe_hidden_dim,
                layer_id=layer_id,
                enable_sp=enable_sp,
            ),
            aux_loss_coeff=1e-3,
            aux_loss_type="batch_wise",
            enable_sp=enable_sp,
        )
        if (layer_id + 1) % 4 == 0:
            attention = _qsa_config(
                dim=dim,
                num_heads=num_qsa_heads,
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                index_head_dim=index_head_dim,
                rope=rope,
                layer_id=layer_id,
                token_budget=qsa_token_budget,
                enable_sp=enable_sp,
                indexer_loss=indexer_loss,
            )
        else:
            attention = make_qwen35_deltanet_config(
                dim=dim,
                n_key_heads=n_key_heads,
                n_value_heads=n_value_heads,
                key_head_dim=128,
                value_head_dim=128,
                layer_id=layer_id,
                enable_sp=enable_sp,
            )
            attention = derive(
                attention,
                SplitInProjGDN.Config,
                in_proj=_split_linear(
                    attention.in_proj,
                    num_groups=attention.n_key_heads,
                    projection_features=(
                        2 * attention.n_key_heads * attention.key_head_dim
                        + attention.n_heads * attention.value_head_dim
                    ),
                ),
                # Flash-Next uses BF16 A_log and dt_bias in the released reference.
                preserve_dtype_params=(),
                norm=InputDtypeGatedRMSNorm.Config(
                    dim=128,
                    eps=1e-6,
                    activation_fn=Sigmoid.Config(),
                    param_init={"weight": nn.init.ones_},
                    sharding_config=gated_rms_norm_sharding_config(),
                ),
            )
        layers.append(
            Qwen38FlashNextBlock.Config(
                attention=attention,
                feed_forward=feed_forward,
                # Each hyper connection normalizes with its own hc_norm.
                attention_norm=Identity.Config(),
                ffn_norm=Identity.Config(),
                attn_hyper_connection=_gated_residual(
                    dim=dim, num_streams=num_streams, rank=hc_rank, enable_sp=enable_sp
                ),
                mlp_hyper_connection=_gated_residual(
                    dim=dim, num_streams=num_streams, rank=hc_rank, enable_sp=enable_sp
                ),
                ple=_ple_config(
                    dim=dim,
                    num_streams=num_streams,
                    vocab_size=vocab_size,
                    eos_token_id=eos_token_id,
                    embed_dim=dim,
                    heads_per_ngram=heads_per_ngram,
                    vocab_base=ple_vocab_base,
                    split_parts=split_parts,
                    table_divisible_by=ple_table_divisible_by,
                )
                if layer_id == 1
                else None,
                sharding_config=block_sharding(enable_sp=enable_sp),
            )
        )

    output_std = dim**-0.5
    decoder_fields: dict[str, Any] = dict(
        dim=dim,
        vocab_size=vocab_size,
        max_context_length=seq_len,
        num_streams=num_streams,
        layers=layers,
        hyper_connection_mixer=_gated_residual(
            dim=dim,
            num_streams=num_streams,
            rank=hc_rank,
            enable_sp=enable_sp,
            use_combine=False,
        ),
        norm=Identity.Config(),
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init={
                "weight": partial(
                    nn.init.trunc_normal_,
                    std=output_std,
                    a=-3 * output_std,
                    b=3 * output_std,
                )
            },
            sharding_config=lm_head_sharding_config(),
        ),
    )

    if not multimodal:
        config = Qwen38FlashNextModel.Config(**decoder_fields)
        _validate_parallelism(config, parallelism)
        return config
    vision_encoder = make_qwen35_vision_encoder_config(
        dim=vision_dim,
        ffn_dim=vision_ffn_dim,
        num_layers=vision_layers,
        num_heads=vision_heads,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=dim,
        num_position_embeddings=vision_position_embeddings,
    )
    vision_encoder.merger.act_fn = GELU.Config(approximate="none")

    config = Qwen38FlashNextMultimodalModel.Config(
        vision_encoder=vision_encoder, **decoder_fields
    )
    _validate_parallelism(config, parallelism)
    return config


def _debugmodel(*, multimodal, seq_len, parallelism, indexer_loss):
    return make_flash_next_config(
        dim=256,
        num_layers=8,
        num_experts=8,
        top_k=2,
        moe_hidden_dim=128,
        hc_rank=32,
        num_qsa_heads=4,
        n_key_heads=2,
        n_value_heads=4,
        head_dim=64,
        rotary_dim=16,
        index_head_dim=64,
        vocab_size=2048,
        eos_token_id=2003,
        mrope_section=[3, 3, 2],
        heads_per_ngram=2,
        split_parts=4,
        ple_vocab_base=257,
        ple_table_divisible_by=128,
        qsa_token_budget=16,
        vision_dim=128,
        vision_ffn_dim=256,
        vision_layers=2,
        vision_heads=4,
        vision_position_embeddings=1024,
        multimodal=multimodal,
        seq_len=seq_len,
        parallelism=parallelism,
        indexer_loss=indexer_loss,
    )


def _125b_a6b(*, multimodal, seq_len, parallelism, indexer_loss):
    return make_flash_next_config(
        dim=2560,
        num_layers=48,
        num_experts=512,
        top_k=10,
        moe_hidden_dim=640,
        hc_rank=320,
        num_qsa_heads=24,
        n_key_heads=16,
        n_value_heads=48,
        head_dim=256,
        rotary_dim=64,
        index_head_dim=128,
        vocab_size=248320,
        eos_token_id=248044,
        mrope_section=[11, 11, 10],
        heads_per_ngram=8,
        split_parts=128,
        ple_vocab_base=20_000_000,
        ple_table_divisible_by=128,
        qsa_token_budget=2048,
        vision_dim=1152,
        vision_ffn_dim=4304,
        vision_layers=27,
        vision_heads=16,
        vision_position_embeddings=2304,
        multimodal=multimodal,
        seq_len=seq_len,
        parallelism=parallelism,
        indexer_loss=indexer_loss,
    )


MODEL_FLAVORS = {
    "debugmodel": (partial(_debugmodel, multimodal=False), 4096),
    "debugmodel_mm": (partial(_debugmodel, multimodal=True), 4096),
    "125B-A6B": (partial(_125b_a6b, multimodal=True), 262144),
    # The released decoder without the vision encoder, for text-only training.
    "125B-A6B-text": (partial(_125b_a6b, multimodal=False), 262144),
}


def _validate_parallelism(
    config: Qwen38FlashNextModel.Config, parallelism: ParallelismConfig
) -> None:
    """Raise on parallelism the Flash-Next architecture does not support."""
    if parallelism.pipeline_parallel_degree > 1:
        raise ValueError("Flash-Next does not support pipeline parallelism")
    if parallelism.context_parallel_degree > 1:
        raise ValueError("Flash-Next QSA and PLE do not support context parallelism")
    if parallelism.fsdp_enable_cpu_offloading:
        raise ValueError(
            "Row-owned PLE requires device-resident parameters; CPU offload is unsupported"
        )
    if parallelism.fsdp_defer_gradient_reduction:
        raise ValueError(
            "Row-owned PLE does not support deferred FSDP gradient reduction"
        )
    for layer in config.layers:
        attention = layer.attention
        if (
            isinstance(attention, QSAAttention.Config)
            and attention.n_kv_heads % parallelism.tensor_parallel_degree != 0
        ):
            raise ValueError(
                f"Flash-Next tensor parallel degree ({parallelism.tensor_parallel_degree}) "
                f"must divide QSA KV heads ({attention.n_kv_heads})"
            )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    indexer_loss: QSAIndexerLoss.Config | None = None,
) -> Qwen38FlashNextModel.Config:
    """Build Flash-Next; choose an optional indexer-training loss explicitly.

    The checkpoint reference defines selection but supplies no KL coefficient.
    Training recipes select that objective independently of the architecture.
    """
    factory, max_context = MODEL_FLAVORS[flavor]
    context = max_context if seq_len is None else seq_len
    if not 0 < context <= max_context:
        raise ValueError(f"seq_len must be between 1 and {max_context} for {flavor}")
    return factory(seq_len=context, parallelism=parallelism, indexer_loss=indexer_loss)
