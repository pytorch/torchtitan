# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4 model flavors."""

import copy
import dataclasses
from collections.abc import Callable
from functools import partial

import spmd_types as spmd
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import (
    ComplexRoPE,
    DenseFeedForward,
    FeedForward,
    HiMidLoLinear,
    LimitedSwiGLU,
    Linear,
    MoE,
    RMSNorm,
    RoPE,
    RowParallelLinear,
    SqrtSoftplus,
    VocabParallelEmbedding,
)
from torchtitan.models.common.attention.sparse_indexer import (
    InnerIndexer,
    SparseIndexerLoss,
)
from torchtitan.models.common.config_utils import (
    fused_gate_up_param_init,
    fused_grouped_gate_up_param_init,
    make_ffn_config,
    make_routed_experts_config,
    make_shared_expert_ffn_config,
)
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    dense_activation_placement,
    dense_param_placement,
    lm_head_sharding_config,
    norm_sharding_config,
    replicated_state_sharding_config,
    residual_activation_placement,
    rope_cache_sharding_config,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.moe.sharding import (
    moe_sharding_config,
    router_gate_sharding_config,
)
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.common.rope import YaRNScalingConfig

from .attention import (
    CompressedSparseAttention,
    DeepSeekV4Attention,
    HeavilyCompressedAttention,
    SlidingWindowAttention,
)
from .compressor import Compressor, Indexer
from .mhc import HcHead, HcPost, HcPre
from .model import DeepSeekV4Model, DeepSeekV4TransformerBlock
from .moe import DeepSeekV4Router
from .mtp import DeepSeekV4MTPBlock
from .sharding import (
    attention_sharding_config,
    attn_sink_sharding_config,
    compressor_sharding_config,
    deepseek_v4_router_sharding_config,
    dsa_inner_attention_sharding_config,
    hc_head_sharding_config,
    hc_post_sharding_config,
    hc_pre_sharding_config,
    indexer_sharding_config,
    inner_indexer_sharding_config,
    mtp_block_sharding_config,
    mtp_input_sharding_config,
    wo_a_sharding_config,
)

__all__ = [
    "DeepSeekV4Model",
    "MODEL_FLAVORS",
    "build_model_config",
]

_LINEAR_INIT = {
    "weight": partial(nn.init.trunc_normal_, std=0.02),
    "bias": nn.init.zeros_,
}
_NORM_INIT = {"weight": nn.init.ones_}
_EMBEDDING_INIT = {"weight": partial(nn.init.normal_, std=1.0)}
_HC_INIT = {
    "hc_fn": partial(nn.init.trunc_normal_, std=0.02),
    "hc_base": partial(nn.init.trunc_normal_, std=0.02),
    "hc_scale": partial(nn.init.trunc_normal_, std=0.02),
}


def _output_linear_init(dim: int) -> dict[str, Callable]:
    s = dim**-0.5
    return {
        "weight": partial(nn.init.trunc_normal_, std=s, a=-3 * s, b=3 * s),
        "bias": nn.init.zeros_,
    }


def _depth_init(layer_id: int) -> dict[str, Callable]:
    return {
        "weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(0.02, layer_id)),
        "bias": nn.init.zeros_,
    }


def _depth_experts_init(layer_id: int) -> dict[str, Callable]:
    return {
        "w1_EFD": partial(nn.init.trunc_normal_, std=0.02),
        "w2_EDF": partial(nn.init.trunc_normal_, std=depth_scaled_std(0.02, layer_id)),
        "w3_EFD": partial(nn.init.trunc_normal_, std=0.02),
    }


def _make_compressor_config(
    *,
    dim: int,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    norm_eps: float,
    coff: int,
    rope: RoPE.Config,
    state_tp: spmd.PerMeshAxisSpmdType,
) -> "Compressor.Config":
    state_sharding = ShardingConfig(
        state_shardings={"weight": dense_param_placement(tp=state_tp)}
    )
    return Compressor.Config(
        rope=dataclasses.replace(rope, sharding_config=rope_cache_sharding_config()),
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        compress_ratio=compress_ratio,
        # The compressor runs these under fp32 autocast, which the in-place
        # WGRAD accumulation path does not support.
        wkv=Linear.Config(
            in_features=dim,
            out_features=coff * head_dim,
            bias=False,
            param_init=_LINEAR_INIT,
            inplace_wgrad_accum=False,
            sharding_config=state_sharding,
        ),
        wgate=Linear.Config(
            in_features=dim,
            out_features=coff * head_dim,
            bias=False,
            param_init=_LINEAR_INIT,
            inplace_wgrad_accum=False,
            sharding_config=state_sharding,
        ),
        norm=RMSNorm.Config(
            normalized_shape=head_dim,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=state_sharding,
        ),
        param_init={
            "ape": partial(nn.init.trunc_normal_, std=0.02),
        },
        sharding_config=compressor_sharding_config(tp=state_tp),
    )


def _make_indexer_config(
    *,
    dim: int,
    num_index_heads: int,
    index_head_dim: int,
    rope_head_dim: int,
    q_lora_rank: int,
    compress_ratio: int,
    index_topk: int,
    norm_eps: float,
    rope: RoPE.Config,
) -> "Indexer.Config":
    coff = 2  # overlap always True for indexer
    indexer_state_sharding = ShardingConfig(
        state_shardings={"weight": dense_param_placement(tp=spmd.I)}
    )
    return Indexer.Config(
        inner_indexer=InnerIndexer.Config(
            ratio=compress_ratio,
            topk=index_topk,
            sharding_config=inner_indexer_sharding_config(),
        ),
        rope=dataclasses.replace(rope, sharding_config=rope_cache_sharding_config()),
        num_index_heads=num_index_heads,
        index_head_dim=index_head_dim,
        rope_head_dim=rope_head_dim,
        wq_b=Linear.Config(
            in_features=q_lora_rank,
            out_features=num_index_heads * index_head_dim,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=indexer_state_sharding,
        ),
        weights_proj=Linear.Config(
            in_features=dim,
            out_features=num_index_heads,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=indexer_state_sharding,
        ),
        compressor=_make_compressor_config(
            dim=dim,
            head_dim=index_head_dim,
            rope_head_dim=rope_head_dim,
            compress_ratio=compress_ratio,
            norm_eps=norm_eps,
            coff=coff,
            rope=rope,
            state_tp=spmd.I,
        ),
        sharding_config=indexer_sharding_config(),
    )


def _make_v4_attn_config(
    *,
    layer_id: int,
    dim: int,
    n_heads: int,
    head_dim: int,
    rope_head_dim: int,
    q_lora_rank: int,
    o_lora_rank: int,
    n_groups: int,
    compress_ratio: int,
    window_size: int,
    norm_eps: float,
    index_n_heads: int,
    index_head_dim: int,
    index_topk: int,
    n_layers: int,
    rope: RoPE.Config,
    enable_sp: bool,
) -> DeepSeekV4Attention.Config:
    hd = head_dim
    per_group_in = (n_heads * hd) // n_groups
    per_group_out = n_groups * o_lora_rank
    softmax_scale = head_dim**-0.5
    # Conditionally build compressor/indexer configs.
    compressor_cfg = None
    indexer_cfg = None
    compressor_128_cfg = None

    if compress_ratio == 4:
        coff = 2  # 1 + overlap (overlap=True when compress_ratio==4)
        compressor_cfg = _make_compressor_config(
            dim=dim,
            head_dim=hd,
            rope_head_dim=rope_head_dim,
            compress_ratio=compress_ratio,
            norm_eps=norm_eps,
            coff=coff,
            rope=rope,
            state_tp=spmd.R,
        )
        indexer_cfg = _make_indexer_config(
            dim=dim,
            num_index_heads=index_n_heads,
            index_head_dim=index_head_dim,
            rope_head_dim=rope_head_dim,
            q_lora_rank=q_lora_rank,
            compress_ratio=compress_ratio,
            index_topk=index_topk,
            norm_eps=norm_eps,
            rope=rope,
        )
    elif compress_ratio > 1:
        coff = 1  # no overlap
        compressor_128_cfg = _make_compressor_config(
            dim=dim,
            head_dim=hd,
            rope_head_dim=rope_head_dim,
            compress_ratio=compress_ratio,
            norm_eps=norm_eps,
            coff=coff,
            rope=rope,
            state_tp=spmd.R,
        )
    if compress_ratio == 4:
        inner_attention_cls = CompressedSparseAttention
    elif compress_ratio > 1:
        inner_attention_cls = HeavilyCompressedAttention
    else:
        inner_attention_cls = SlidingWindowAttention
    aux_loss_cfg = (
        SparseIndexerLoss.Config(
            coeff=0.01,
            reduce_mesh="loss",
            softmax_scale=softmax_scale,
            num_heads=n_heads,
        )
        if compress_ratio == 4
        else None
    )
    inner_attention_cfg = inner_attention_cls.Config(
        window_size=window_size,
        compress_ratio=compress_ratio,
        softmax_scale=softmax_scale,
        sharding_config=dsa_inner_attention_sharding_config(
            compress_ratio=compress_ratio
        ),
        aux_loss=aux_loss_cfg,
    )
    replicated_input_layout = dense_activation_placement(tp=spmd.R, cp=spmd.S(0))

    return DeepSeekV4Attention.Config(
        dim=dim,
        n_heads=n_heads,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        q_lora_rank=q_lora_rank,
        o_lora_rank=o_lora_rank,
        n_groups=n_groups,
        compress_ratio=compress_ratio,
        norm_eps=norm_eps,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        n_layers=n_layers,
        layer_id=layer_id,
        inner_attention=inner_attention_cfg,
        rope=dataclasses.replace(rope, sharding_config=rope_cache_sharding_config()),
        wq_a=Linear.Config(
            in_features=dim,
            out_features=q_lora_rank,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=replicated_state_sharding_config("weight"),
        ),
        q_norm=RMSNorm.Config(
            normalized_shape=q_lora_rank,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=replicated_state_sharding_config("weight"),
        ),
        wq_b=Linear.Config(
            in_features=q_lora_rank,
            out_features=n_heads * hd,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=colwise_sharding_config(
                input_layout=replicated_input_layout
            ),
        ),
        wkv=Linear.Config(
            in_features=dim,
            out_features=hd,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=replicated_state_sharding_config("weight"),
        ),
        kv_norm=RMSNorm.Config(
            normalized_shape=hd,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=replicated_state_sharding_config("weight"),
        ),
        wo_a=Linear.Config(
            in_features=per_group_in,
            out_features=per_group_out,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=wo_a_sharding_config(),
        ),
        wo_b=RowParallelLinear.Config(
            in_features=per_group_out,
            out_features=dim,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=rowwise_sharding_config(
                output_layout=residual_activation_placement(enable_sp=enable_sp)
            ),
        ),
        # attn_sink uses a Linear wrapper to hold a (n_heads, 1) weight; the
        # forward path squeezes it back to (n_heads,) to match the original
        # parameter semantics.
        attn_sink=Linear.Config(
            in_features=1,
            out_features=n_heads,
            bias=False,
            param_init=_LINEAR_INIT,
            preserve_dtype_params=("weight",),
            sharding_config=attn_sink_sharding_config(),
        ),
        compressor=compressor_cfg,
        compressor_128=compressor_128_cfg,
        indexer=indexer_cfg,
        sharding_config=attention_sharding_config(enable_sp=enable_sp),
    )


def _make_v4_moe_config(
    *,
    layer_id: int,
    dim: int,
    moe_inter_dim: int,
    num_experts: int,
    num_shared_experts: int,
    top_k: int,
    vocab_size: int,
    n_hash_layers: int,
    route_norm: bool,
    route_scale: float,
    swiglu_limit: float | None,
    load_balance_coeff: float,
    enable_sp: bool,
    enable_ep: bool,
):
    routed_experts = make_routed_experts_config(
        dim=dim,
        hidden_dim=moe_inter_dim,
        num_experts=num_experts,
        top_k=top_k,
        param_init=_depth_experts_init(layer_id),
        enable_ep=enable_ep,
    )
    shared_experts = (
        make_shared_expert_ffn_config(
            dim=dim,
            hidden_dim=moe_inter_dim * num_shared_experts,
            w13_param_init=_LINEAR_INIT,
            w2_param_init=_depth_init(layer_id),
            enable_sp=enable_sp,
        )
        if num_shared_experts > 0
        else None
    )
    if swiglu_limit is not None:
        routed_experts.activation_fn = LimitedSwiGLU.Config(limit=swiglu_limit)
        if shared_experts is not None:
            shared_experts.activation_fn = LimitedSwiGLU.Config(limit=swiglu_limit)

    return MoE.Config(
        num_experts=num_experts,
        router=DeepSeekV4Router.Config(
            num_experts=num_experts,
            gate=HiMidLoLinear.Config(
                in_features=dim,
                out_features=num_experts,
                backward_mode="hi_mid_lo",
                bias=False,
                param_init=_depth_init(layer_id),
                sharding_config=router_gate_sharding_config(),
            ),
            top_k=top_k,
            score_func=SqrtSoftplus.Config(),
            route_scale=route_scale,
            route_norm=route_norm,
            vocab_size=vocab_size,
            n_hash_layers=n_hash_layers,
            layer_id=layer_id,
            sharding_config=deepseek_v4_router_sharding_config(
                layer_id=layer_id, n_hash_layers=n_hash_layers
            ),
        ),
        routed_experts=routed_experts,
        shared_experts=shared_experts,
        load_balance_coeff=load_balance_coeff,
        sharding_config=moe_sharding_config(enable_sp=enable_sp),
    )


def _make_v4_dense_config(
    *,
    layer_id: int,
    dim: int,
    hidden_dim: int,
    enable_sp: bool,
) -> DenseFeedForward.Config:
    return make_ffn_config(
        dim=dim,
        hidden_dim=hidden_dim,
        w13_param_init=_LINEAR_INIT,
        w2_param_init=_depth_init(layer_id),
        enable_sp=enable_sp,
    )


def _build_v4_layers(
    *,
    n_layers: int,
    layer_offset: int = 0,
    dim: int,
    n_heads: int,
    head_dim: int,
    rope_head_dim: int,
    q_lora_rank: int,
    o_lora_rank: int,
    n_groups: int,
    compress_ratios: tuple[int, ...],
    window_size: int,
    norm_eps: float,
    index_n_heads: int,
    index_head_dim: int,
    index_topk: int,
    moe_inter_dim: int,
    num_experts: int,
    num_shared_experts: int,
    top_k: int,
    vocab_size: int,
    n_hash_layers: int,
    route_norm: bool,
    route_scale: float,
    load_balance_coeff: float,
    rope: RoPE.Config,
    rope_compress: RoPE.Config,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    hc_eps: float = 1e-6,
    dense_hidden_dim: int | None = None,
    dense_layers: set[int] | None = None,
    swiglu_limit: float | None = None,
    enable_sp: bool,
    enable_ep: bool,
) -> list[DeepSeekV4TransformerBlock.Config]:
    if dense_layers is None:
        dense_layers = set()
    if dense_hidden_dim is None:
        dense_hidden_dim = moe_inter_dim * 4
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)
    hc_pre_sharding = hc_pre_sharding_config(enable_sp=enable_sp)

    layers = []
    for layer_id in range(n_layers):
        actual_layer_id = layer_offset + layer_id
        cr = compress_ratios[layer_id] if layer_id < len(compress_ratios) else 1

        attn_cfg = _make_v4_attn_config(
            layer_id=actual_layer_id,
            dim=dim,
            n_heads=n_heads,
            head_dim=head_dim,
            rope_head_dim=rope_head_dim,
            q_lora_rank=q_lora_rank,
            o_lora_rank=o_lora_rank,
            n_groups=n_groups,
            compress_ratio=cr,
            window_size=window_size,
            norm_eps=norm_eps,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            n_layers=n_layers,
            rope=rope_compress if cr > 1 else rope,
            enable_sp=enable_sp,
        )

        ffn_cfg: FeedForward.Config
        if layer_id in dense_layers:
            ffn_cfg = _make_v4_dense_config(
                layer_id=actual_layer_id,
                dim=dim,
                hidden_dim=dense_hidden_dim,
                enable_sp=enable_sp,
            )
        else:
            ffn_cfg = _make_v4_moe_config(
                layer_id=actual_layer_id,
                dim=dim,
                moe_inter_dim=moe_inter_dim,
                num_experts=num_experts,
                num_shared_experts=num_shared_experts,
                top_k=top_k,
                vocab_size=vocab_size,
                n_hash_layers=n_hash_layers,
                route_norm=route_norm,
                route_scale=route_scale,
                swiglu_limit=swiglu_limit,
                load_balance_coeff=load_balance_coeff,
                enable_sp=enable_sp,
                enable_ep=enable_ep,
            )

        layers.append(
            DeepSeekV4TransformerBlock.Config(
                attention=attn_cfg,
                attention_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=_NORM_INIT,
                    sharding_config=norm_sharding,
                ),
                ffn_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=_NORM_INIT,
                    sharding_config=norm_sharding,
                ),
                feed_forward=ffn_cfg,
                hc_attn_pre=HcPre.Config(
                    hc_mult=hc_mult,
                    dim=dim,
                    sinkhorn_iters=sinkhorn_iters,
                    eps=hc_eps,
                    norm_eps=norm_eps,
                    param_init=_HC_INIT,
                    sharding_config=hc_pre_sharding,
                ),
                hc_ffn_pre=HcPre.Config(
                    hc_mult=hc_mult,
                    dim=dim,
                    sinkhorn_iters=sinkhorn_iters,
                    eps=hc_eps,
                    norm_eps=norm_eps,
                    param_init=_HC_INIT,
                    sharding_config=hc_pre_sharding,
                ),
                hc_post=HcPost.Config(
                    sharding_config=hc_post_sharding_config(enable_sp=enable_sp)
                ),
            )
        )
    return layers


def _make_mtp_inner_block(
    inner_cfg: DeepSeekV4TransformerBlock.Config,
    rope: RoPE.Config,
) -> DeepSeekV4TransformerBlock.Config:
    block_cfg = copy.deepcopy(inner_cfg)
    attn_cfg = block_cfg.attention
    inner_attn_cfg = attn_cfg.inner_attention
    attn_cfg.compress_ratio = 1
    attn_cfg.compressor = None
    attn_cfg.compressor_128 = None
    attn_cfg.indexer = None
    attn_cfg.rope = dataclasses.replace(
        rope, sharding_config=rope_cache_sharding_config()
    )
    attn_cfg.inner_attention = SlidingWindowAttention.Config(
        window_size=inner_attn_cfg.window_size,
        compress_ratio=1,
        softmax_scale=inner_attn_cfg.softmax_scale,
        sharding_config=dsa_inner_attention_sharding_config(compress_ratio=1),
        aux_loss=None,
    )
    return block_cfg


def _build_mtp_layers(
    inner_cfg: DeepSeekV4TransformerBlock.Config,
    *,
    dim: int,
    n_main_layers: int,
    num_mtp_layers: int,
    enable_sp: bool,
    hc_mult: int = 4,
    norm_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    rope: RoPE.Config,
) -> list[DeepSeekV4MTPBlock.Config]:
    mtp_layers = []
    for depth in range(num_mtp_layers):
        layer_id = n_main_layers + depth
        block_cfg = _make_mtp_inner_block(inner_cfg, rope)
        if isinstance(block_cfg.feed_forward, MoE.Config):
            router_cfg = block_cfg.feed_forward.router
            assert isinstance(router_cfg, DeepSeekV4Router.Config)
            router_cfg.gate.param_init = _depth_init(layer_id)
            router_cfg.layer_id = layer_id
            router_cfg.sharding_config = deepseek_v4_router_sharding_config(
                layer_id=layer_id, n_hash_layers=router_cfg.n_hash_layers
            )
            expert_init = _depth_experts_init(layer_id)
            block_cfg.feed_forward.routed_experts.w13.param_init = (
                fused_grouped_gate_up_param_init(expert_init)
            )
            block_cfg.feed_forward.routed_experts.w2.param_init = {
                "weight": expert_init["w2_EDF"]
            }
            if block_cfg.feed_forward.shared_experts is not None:
                depth_init = _depth_init(layer_id)
                block_cfg.feed_forward.shared_experts.w2.param_init = depth_init
                block_cfg.feed_forward.shared_experts.w13.param_init = (
                    fused_gate_up_param_init(_LINEAR_INIT, _LINEAR_INIT)
                )
        mtp_layers.append(
            DeepSeekV4MTPBlock.Config(
                attention=block_cfg.attention,
                attention_norm=block_cfg.attention_norm,
                ffn_norm=block_cfg.ffn_norm,
                feed_forward=block_cfg.feed_forward,
                hc_attn_pre=block_cfg.hc_attn_pre,
                hc_ffn_pre=block_cfg.hc_ffn_pre,
                hc_post=block_cfg.hc_post,
                e_proj=Linear.Config(
                    in_features=dim,
                    out_features=dim,
                    bias=False,
                    param_init=_LINEAR_INIT,
                    sharding_config=mtp_input_sharding_config(
                        enable_sp=enable_sp, hc_branches=False
                    ),
                ),
                h_proj=Linear.Config(
                    in_features=dim,
                    out_features=dim,
                    bias=False,
                    param_init=_LINEAR_INIT,
                    sharding_config=mtp_input_sharding_config(
                        enable_sp=enable_sp, hc_branches=True
                    ),
                ),
                enorm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=_NORM_INIT,
                    sharding_config=mtp_input_sharding_config(
                        enable_sp=enable_sp, hc_branches=False
                    ),
                ),
                hnorm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=_NORM_INIT,
                    sharding_config=mtp_input_sharding_config(
                        enable_sp=enable_sp, hc_branches=True
                    ),
                ),
                mtp_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=_NORM_INIT,
                    sharding_config=norm_sharding_config(enable_sp=enable_sp),
                ),
                hc_head=HcHead.Config(
                    hc_mult=hc_mult,
                    dim=dim,
                    norm_eps=norm_eps,
                    eps=hc_eps,
                    param_init=_HC_INIT,
                    sharding_config=hc_head_sharding_config(enable_sp=enable_sp),
                ),
                param_init=_HC_INIT,
                sharding_config=mtp_block_sharding_config(enable_sp=enable_sp),
            )
        )
    return mtp_layers


def _debugmodel(
    n_mtp_layers: int = 0,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> DeepSeekV4Model.Config:
    dim = 256
    n_layers = 4
    vocab_size = 2048
    n_heads = 16
    head_dim = 256
    rope_head_dim = 32
    q_lora_rank = 128
    o_lora_rank = 128
    n_groups = 2
    compress_ratios = (0, 0, 4, 128)
    window_size = 16
    norm_eps = 1e-6
    index_n_heads = 8
    index_head_dim = 64
    index_topk = 16
    moe_inter_dim = 256
    num_experts = 4
    num_shared_experts = 1
    top_k = 3
    n_hash_layers = 2
    route_norm = False
    route_scale = 1.5
    load_balance_coeff = 1e-3
    hc_mult = 4
    sinkhorn_iters = 20
    hc_eps = 1e-6
    dense_layers = set()
    compress_rope_theta = 40000.0
    original_seq_len = 65536

    rope = ComplexRoPE.Config(
        dim=rope_head_dim,
        max_context_length=seq_len,
        theta=10000.0,
    )
    rope_compress = ComplexRoPE.Config(
        dim=rope_head_dim,
        max_context_length=seq_len,
        theta=compress_rope_theta,
        scaling=YaRNScalingConfig(factor=4.0, original_seq_len=original_seq_len),
    )

    layers = _build_v4_layers(
        n_layers=n_layers,
        dim=dim,
        n_heads=n_heads,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        q_lora_rank=q_lora_rank,
        o_lora_rank=o_lora_rank,
        n_groups=n_groups,
        compress_ratios=compress_ratios,
        window_size=window_size,
        norm_eps=norm_eps,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        moe_inter_dim=moe_inter_dim,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        top_k=top_k,
        vocab_size=vocab_size,
        n_hash_layers=n_hash_layers,
        route_norm=route_norm,
        route_scale=route_scale,
        load_balance_coeff=load_balance_coeff,
        rope=rope,
        rope_compress=rope_compress,
        hc_mult=hc_mult,
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
        dense_layers=dense_layers,
        enable_sp=parallelism.enable_sequence_parallel,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )

    return DeepSeekV4Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        norm_eps=norm_eps,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        hc_mult=hc_mult,
        compress_ratios=compress_ratios,
        n_layers=n_layers,
        hc_head=HcHead.Config(
            hc_mult=hc_mult,
            dim=dim,
            norm_eps=norm_eps,
            eps=hc_eps,
            param_init=_HC_INIT,
            sharding_config=hc_head_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        n_mtp_layers=n_mtp_layers,
        mtp_layers=(
            _build_mtp_layers(
                layers[-1],
                dim=dim,
                num_mtp_layers=n_mtp_layers,
                n_main_layers=n_layers,
                enable_sp=parallelism.enable_sequence_parallel,
                hc_mult=hc_mult,
                norm_eps=norm_eps,
                hc_eps=hc_eps,
                rope=rope,
            )
            if n_mtp_layers > 0
            else []
        ),
    )


def _deepseek_v4_flash(
    n_mtp_layers: int = 0,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> DeepSeekV4Model.Config:
    dim = 4096
    n_layers = 43
    vocab_size = 129280
    n_heads = 64
    head_dim = 512
    rope_head_dim = 64
    q_lora_rank = 1024
    o_lora_rank = 1024
    n_groups = 8
    compress_ratios = (1, 1) + (4, 128) * 20 + (4,)
    window_size = 128
    norm_eps = 1e-6
    index_n_heads = 64
    index_head_dim = 128
    index_topk = 512
    moe_inter_dim = 2048
    num_experts = 256
    num_shared_experts = 1
    top_k = 6
    n_hash_layers = 3
    route_norm = True
    route_scale = 1.5
    swiglu_limit = 10.0
    load_balance_coeff = 1e-3
    hc_mult = 4
    sinkhorn_iters = 20
    hc_eps = 1e-6
    dense_layers = set()
    compress_rope_theta = 160000.0
    original_seq_len = 65536

    rope = ComplexRoPE.Config(
        dim=rope_head_dim,
        max_context_length=seq_len,
        theta=10000.0,
    )
    rope_compress = ComplexRoPE.Config(
        dim=rope_head_dim,
        max_context_length=seq_len,
        theta=compress_rope_theta,
        scaling=YaRNScalingConfig(factor=16.0, original_seq_len=original_seq_len),
    )

    layers = _build_v4_layers(
        n_layers=n_layers,
        dim=dim,
        n_heads=n_heads,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        q_lora_rank=q_lora_rank,
        o_lora_rank=o_lora_rank,
        n_groups=n_groups,
        compress_ratios=compress_ratios,
        window_size=window_size,
        norm_eps=norm_eps,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        moe_inter_dim=moe_inter_dim,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        top_k=top_k,
        vocab_size=vocab_size,
        n_hash_layers=n_hash_layers,
        route_norm=route_norm,
        route_scale=route_scale,
        swiglu_limit=swiglu_limit,
        load_balance_coeff=load_balance_coeff,
        rope=rope,
        rope_compress=rope_compress,
        hc_mult=hc_mult,
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
        dense_layers=dense_layers,
        enable_sp=parallelism.enable_sequence_parallel,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )

    return DeepSeekV4Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        norm_eps=norm_eps,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        hc_mult=hc_mult,
        compress_ratios=compress_ratios,
        n_layers=n_layers,
        hc_head=HcHead.Config(
            hc_mult=hc_mult,
            dim=dim,
            norm_eps=norm_eps,
            eps=hc_eps,
            param_init=_HC_INIT,
            sharding_config=hc_head_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        n_mtp_layers=n_mtp_layers,
        mtp_layers=(
            _build_mtp_layers(
                layers[-1],
                dim=dim,
                num_mtp_layers=n_mtp_layers,
                n_main_layers=n_layers,
                enable_sp=parallelism.enable_sequence_parallel,
                hc_mult=hc_mult,
                norm_eps=norm_eps,
                hc_eps=hc_eps,
                rope=rope,
            )
            if n_mtp_layers > 0
            else []
        ),
    )


def _deepseek_v4_pro(
    n_mtp_layers: int = 0,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> DeepSeekV4Model.Config:
    dim = 7168
    n_layers = 61
    vocab_size = 129280
    n_heads = 128
    head_dim = 512
    rope_head_dim = 64
    q_lora_rank = 1536
    o_lora_rank = 1024
    n_groups = 16
    compress_ratios = (128,) + (128, 4) * 30
    window_size = 128
    norm_eps = 1e-6
    index_n_heads = 64
    index_head_dim = 128
    index_topk = 1024
    moe_inter_dim = 3072
    num_experts = 384
    num_shared_experts = 1
    top_k = 6
    n_hash_layers = 3
    route_norm = True
    route_scale = 2.5
    swiglu_limit = 10.0
    load_balance_coeff = 1e-3
    hc_mult = 4
    sinkhorn_iters = 20
    hc_eps = 1e-6
    dense_layers = set()
    compress_rope_theta = 160000.0
    original_seq_len = 65536

    rope = ComplexRoPE.Config(
        dim=rope_head_dim,
        max_context_length=seq_len,
        theta=10000.0,
    )
    rope_compress = ComplexRoPE.Config(
        dim=rope_head_dim,
        max_context_length=seq_len,
        theta=compress_rope_theta,
        scaling=YaRNScalingConfig(factor=16.0, original_seq_len=original_seq_len),
    )

    layers = _build_v4_layers(
        n_layers=n_layers,
        dim=dim,
        n_heads=n_heads,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        q_lora_rank=q_lora_rank,
        o_lora_rank=o_lora_rank,
        n_groups=n_groups,
        compress_ratios=compress_ratios,
        window_size=window_size,
        norm_eps=norm_eps,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        moe_inter_dim=moe_inter_dim,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        top_k=top_k,
        vocab_size=vocab_size,
        n_hash_layers=n_hash_layers,
        route_norm=route_norm,
        route_scale=route_scale,
        swiglu_limit=swiglu_limit,
        load_balance_coeff=load_balance_coeff,
        rope=rope,
        rope_compress=rope_compress,
        hc_mult=hc_mult,
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
        dense_layers=dense_layers,
        enable_sp=parallelism.enable_sequence_parallel,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )

    return DeepSeekV4Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        norm_eps=norm_eps,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        hc_mult=hc_mult,
        compress_ratios=compress_ratios,
        n_layers=n_layers,
        hc_head=HcHead.Config(
            hc_mult=hc_mult,
            dim=dim,
            norm_eps=norm_eps,
            eps=hc_eps,
            param_init=_HC_INIT,
            sharding_config=hc_head_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        n_mtp_layers=n_mtp_layers,
        mtp_layers=(
            _build_mtp_layers(
                layers[-1],
                dim=dim,
                num_mtp_layers=n_mtp_layers,
                n_main_layers=n_layers,
                enable_sp=parallelism.enable_sequence_parallel,
                hc_mult=hc_mult,
                norm_eps=norm_eps,
                hc_eps=hc_eps,
                rope=rope,
            )
            if n_mtp_layers > 0
            else []
        ),
    )


MODEL_FLAVORS = {
    "debugmodel": (_debugmodel, 16384),
    "deepseek_v4_flash": (_deepseek_v4_flash, 4096),
    "deepseek_v4_pro": (_deepseek_v4_pro, 4096),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    n_mtp_layers: int = 0,
    indexer_loss_coeff: float = 0.01,
    indexer_loss_mass_weighted: bool = False,
    indexer_loss_chunk_size: int = 128,
) -> DeepSeekV4Model.Config:
    if flavor not in MODEL_FLAVORS:
        raise ValueError(
            f"Unknown deepseek_v4 flavor: {flavor}. "
            f"Available: {list(MODEL_FLAVORS.keys())}"
        )
    get_config, max_context_len = MODEL_FLAVORS[flavor]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    config = get_config(
        n_mtp_layers=n_mtp_layers,
        seq_len=context_len,
        parallelism=parallelism,
    )
    if indexer_loss_coeff < 0 or indexer_loss_chunk_size <= 0:
        raise ValueError(
            "Indexer loss coefficient must be nonnegative and chunk size positive."
        )
    for layer in config.layers:
        inner_attention = layer.attention.inner_attention
        if inner_attention.aux_loss is not None:
            inner_attention.aux_loss = (
                dataclasses.replace(
                    inner_attention.aux_loss,
                    coeff=indexer_loss_coeff,
                    mass_weighted=indexer_loss_mass_weighted,
                    chunk_size=indexer_loss_chunk_size,
                )
                if indexer_loss_coeff > 0
                else None
            )
    return config
