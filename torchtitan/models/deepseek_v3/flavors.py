# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V3 model flavors."""

import copy
import dataclasses
from collections.abc import Callable
from functools import partial
from typing import Any

import spmd_types as spmd
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ComplexRoPE,
    FeedForward,
    HiMidLoLinear,
    Linear,
    RMSNorm,
    RoPE,
    RowParallelLinear,
    Sigmoid,
    Softmax,
    UnaryActivationFn,
    VocabParallelEmbedding,
)
from torchtitan.models.common.attention import InnerAttention, MLAAttention
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
    make_shared_expert_ffn_config,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    mla_attention_local_spmd_sharding_config,
    mla_kv_projection_sharding_config,
    norm_sharding_config,
    replicated_input_colwise_sharding_config,
    replicated_state_sharding_config,
    residual_activation_placement,
    rope_cache_sharding_config,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.moe import TokenChoiceTopKRouter
from torchtitan.models.common.moe.sharding import (
    router_gate_sharding_config,
    router_sharding_config,
)
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.common.rope import YaRNScalingConfig

from .attention import DeepSeekMLAAttention
from .model import DeepSeekV3Model, DeepSeekV3TransformerBlock
from .moe import DeepSeekV3Router
from .mtp import DeepSeekV3MTPBlock
from .sharding import (
    mla_attention_sharding_config,
    mtp_block_sharding_config,
    mtp_projection_sharding_config,
)

__all__ = [
    "DeepSeekV3Model",
    "DeepSeekV3Router",
    "DeepSeekV3MTPBlock",
    "MODEL_FLAVORS",
    "build_model_config",
]


_LINEAR_INIT = {
    "weight": partial(nn.init.trunc_normal_, std=0.02),
    "bias": nn.init.zeros_,
}
_NORM_INIT = {"weight": nn.init.ones_}
_EMBEDDING_INIT = {"weight": partial(nn.init.normal_, std=1.0)}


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


def make_deepseek_v3_router_config(
    *,
    dim: int,
    num_experts: int,
    gate_param_init: dict[str, Callable],
    top_k: int = 1,
    score_func: UnaryActivationFn.Config | None = None,
    route_norm: bool = False,
    route_scale: float = 1.0,
    num_expert_groups: int | None = None,
    num_limited_groups: int | None = None,
    bias: bool = False,
) -> DeepSeekV3Router.Config:
    return DeepSeekV3Router.Config(
        num_experts=num_experts,
        gate=HiMidLoLinear.Config(
            in_features=dim,
            out_features=num_experts,
            backward_mode="hi_mid_lo",
            bias=bias,
            param_init=gate_param_init,
            sharding_config=router_gate_sharding_config(),
        ),
        top_k=top_k,
        score_func=Sigmoid.Config() if score_func is None else score_func,
        route_norm=route_norm,
        route_scale=route_scale,
        num_expert_groups=num_expert_groups,
        num_limited_groups=num_limited_groups,
        sharding_config=router_sharding_config(),
    )


def make_mla_attention_config(
    *,
    layer_id: int,
    dim: int,
    n_heads: int,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    mscale: float = 1.0,
    attn_backend: str,
    linear_init: dict[str, Callable],
    norm_init: dict[str, Callable],
    depth_init: Callable[[int], dict[str, Callable]],
    rope: RoPE.Config,
    attention_config_factory: Callable[
        [str], InnerAttention.Config
    ] = get_attention_config,
    enable_sp: bool,
) -> DeepSeekMLAAttention.Config:
    """Build a fully-specified, sharded ``DeepSeekMLAAttention.Config``.

    All Linear and RMSNorm sub-configs have their dimensional fields set. When
    ``q_lora_rank == 0``, sets ``wq`` (not ``wq_a``/``wq_b``); when
    ``q_lora_rank > 0``, sets ``wq_a``/``wq_b`` (not ``wq``).

    Low-rank projections (``wkv_a``, ``wq_a``) and their norms keep replicated
    weights on TP; up-projections are column-parallel and ``wo`` is
    row-parallel back to the residual layout selected by ``enable_sp``.
    """
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    wkv_b = Linear.Config(
        in_features=kv_lora_rank,
        out_features=n_heads * (qk_nope_head_dim + v_head_dim),
        param_init=linear_init,
        sharding_config=mla_kv_projection_sharding_config(cp=spmd.S(0)),
    )
    inner_attention = MLAAttention.Config(
        wkv_b=wkv_b,
        packed_kv_head_dim=qk_nope_head_dim + v_head_dim,
        inner_attention=attention_config_factory(attn_backend),
        sharding_config=mla_attention_local_spmd_sharding_config(),
    )

    if q_lora_rank == 0:
        wq = Linear.Config(
            in_features=dim,
            out_features=n_heads * qk_head_dim,
            param_init=linear_init,
            sharding_config=replicated_input_colwise_sharding_config(),
        )
        wq_a = None
        wq_b = None
        # q_norm is unused when q_lora_rank == 0 (never built), but the field is
        # required on DeepSeekMLAAttention.Config so we supply a placeholder.
        q_norm = RMSNorm.Config(normalized_shape=1, eps=1e-6, param_init=norm_init)
    else:
        wq = None
        wq_a = Linear.Config(
            in_features=dim,
            out_features=q_lora_rank,
            param_init=linear_init,
            sharding_config=replicated_state_sharding_config("weight"),
        )
        wq_b = Linear.Config(
            in_features=q_lora_rank,
            out_features=n_heads * qk_head_dim,
            param_init=linear_init,
            sharding_config=replicated_input_colwise_sharding_config(),
        )
        q_norm = RMSNorm.Config(
            normalized_shape=q_lora_rank,
            eps=1e-6,
            param_init=norm_init,
            sharding_config=replicated_state_sharding_config("weight"),
        )

    return DeepSeekMLAAttention.Config(
        dim=dim,
        n_heads=n_heads,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        mscale=mscale,
        wq=wq,
        wq_a=wq_a,
        wq_b=wq_b,
        q_norm=q_norm,
        wkv_a=Linear.Config(
            in_features=dim,
            out_features=kv_lora_rank + qk_rope_head_dim,
            param_init=linear_init,
            sharding_config=replicated_state_sharding_config("weight"),
        ),
        kv_norm=RMSNorm.Config(
            normalized_shape=kv_lora_rank,
            eps=1e-6,
            param_init=norm_init,
            sharding_config=replicated_state_sharding_config("weight"),
        ),
        wo=RowParallelLinear.Config(
            in_features=n_heads * v_head_dim,
            out_features=dim,
            param_init=depth_init(layer_id),
            sharding_config=rowwise_sharding_config(
                output_layout=residual_activation_placement(enable_sp=enable_sp)
            ),
        ),
        inner_attention=inner_attention,
        rope=dataclasses.replace(rope, sharding_config=rope_cache_sharding_config()),
        sharding_config=mla_attention_sharding_config(enable_sp=enable_sp),
    )


def build_mla_moe_layers(
    *,
    n_layers: int,
    n_dense_layers: int,
    dim: int,
    n_heads: int,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    mscale: float,
    dense_hidden_dim: int,
    moe_hidden_dim: int,
    num_experts: int,
    num_shared_experts: int,
    router_top_k: int,
    router_score_func: UnaryActivationFn.Config,
    router_route_scale: float = 1.0,
    router_route_norm: bool = False,
    aux_loss_coeff: float | None = None,
    attn_backend: str,
    linear_init: dict[str, Callable],
    norm_init: dict[str, Callable],
    depth_init: Callable[[int], dict[str, Callable]],
    depth_experts_init: Callable[[int], dict[str, Callable]],
    rope: RoPE.Config,
    attention_config_factory: Callable[
        [str], InnerAttention.Config
    ] = get_attention_config,
    router_config_factory: Callable[
        ..., TokenChoiceTopKRouter.Config
    ] = make_router_config,
    norm_eps: float = 1e-6,
    enable_sp: bool,
    enable_ep: bool,
) -> list[DeepSeekV3TransformerBlock.Config]:
    """Build the sharded per-layer ``DeepSeekV3TransformerBlock`` configs.

    Layers with layer_id < n_dense_layers get a DenseFeedForward.
    Layers with layer_id >= n_dense_layers get an MoE.

    Router and expert inits are constructed per-layer so depth-scaled
    initializers are correct for each layer's position. The router factory lets
    architecture variants select their routing policy without changing this
    shared layer builder; it must return a sharded router config. ``norm_eps`` is the
    epsilon of each block's ``attention_norm`` and ``ffn_norm`` (HF
    ``rms_norm_eps``); the MLA q/kv norms keep 1e-6.
    """
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)
    layers = []
    for layer_id in range(n_layers):
        attn_cfg = make_mla_attention_config(
            layer_id=layer_id,
            dim=dim,
            n_heads=n_heads,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            mscale=mscale,
            attn_backend=attn_backend,
            linear_init=linear_init,
            norm_init=norm_init,
            depth_init=depth_init,
            rope=rope,
            attention_config_factory=attention_config_factory,
            enable_sp=enable_sp,
        )

        ffn_cfg: FeedForward.Config
        if layer_id < n_dense_layers:
            ffn_cfg = make_ffn_config(
                dim=dim,
                hidden_dim=dense_hidden_dim,
                w13_param_init=linear_init,
                w2_param_init=depth_init(layer_id),
                enable_sp=enable_sp,
            )
        else:
            ffn_cfg = make_moe_config(
                num_experts=num_experts,
                router=router_config_factory(
                    dim=dim,
                    num_experts=num_experts,
                    gate_param_init=depth_init(layer_id),
                    top_k=router_top_k,
                    score_func=copy.deepcopy(router_score_func),
                    route_scale=router_route_scale,
                    route_norm=router_route_norm,
                ),
                routed_experts=make_routed_experts_config(
                    dim=dim,
                    hidden_dim=moe_hidden_dim,
                    num_experts=num_experts,
                    top_k=router_top_k,
                    param_init=depth_experts_init(layer_id),
                    enable_ep=enable_ep,
                ),
                shared_experts=make_shared_expert_ffn_config(
                    dim=dim,
                    hidden_dim=moe_hidden_dim * num_shared_experts,
                    w13_param_init=linear_init,
                    w2_param_init=depth_init(layer_id),
                    enable_sp=enable_sp,
                ),
                load_balance_coeff=1e-3,
                aux_loss_coeff=aux_loss_coeff,
                enable_sp=enable_sp,
            )

        layers.append(
            DeepSeekV3TransformerBlock.Config(
                attention=attn_cfg,
                attention_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=norm_init,
                    sharding_config=norm_sharding,
                ),
                ffn_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=norm_init,
                    sharding_config=norm_sharding,
                ),
                feed_forward=ffn_cfg,
            )
        )
    return layers


def _build_dsv3_layers(
    *,
    router_num_expert_groups: int | None = None,
    router_num_limited_groups: int | None = None,
    **kwargs,
) -> list[DeepSeekV3TransformerBlock.Config]:
    """Thin wrapper: ``build_mla_moe_layers`` with DeepSeek V3's own inits."""
    return build_mla_moe_layers(
        **kwargs,
        linear_init=_LINEAR_INIT,
        norm_init=_NORM_INIT,
        depth_init=_depth_init,
        depth_experts_init=_depth_experts_init,
        router_config_factory=partial(
            make_deepseek_v3_router_config,
            num_expert_groups=router_num_expert_groups,
            num_limited_groups=router_num_limited_groups,
        ),
    )


def _build_mtp_layers(
    inner_cfg: DeepSeekV3TransformerBlock.Config,
    *,
    dim: int,
    num_mtp_layers: int,
    enable_sp: bool,
) -> list[DeepSeekV3MTPBlock.Config]:
    """Build MTP blocks from copies of the (already sharded) ``inner_cfg``."""
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)
    mtp_layers = []
    for _ in range(num_mtp_layers):
        mtp_layers.append(
            DeepSeekV3MTPBlock.Config(
                attention=copy.deepcopy(inner_cfg.attention),
                feed_forward=copy.deepcopy(inner_cfg.feed_forward),
                attention_norm=copy.deepcopy(inner_cfg.attention_norm),
                ffn_norm=copy.deepcopy(inner_cfg.ffn_norm),
                enorm=RMSNorm.Config(
                    normalized_shape=dim, eps=1e-6, sharding_config=norm_sharding
                ),
                hnorm=RMSNorm.Config(
                    normalized_shape=dim, eps=1e-6, sharding_config=norm_sharding
                ),
                eh_proj=Linear.Config(
                    in_features=dim * 2,
                    out_features=dim,
                    bias=False,
                    sharding_config=mtp_projection_sharding_config(enable_sp=enable_sp),
                ),
                mtp_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=1e-6,
                    sharding_config=norm_sharding_config(enable_sp=enable_sp),
                ),
                sharding_config=mtp_block_sharding_config(enable_sp=enable_sp),
            )
        )
    return mtp_layers


def _debugmodel(
    attn_backend: str,
    num_mtp_layers: int = 0,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> DeepSeekV3Model.Config:
    dim = 256
    n_layers = 6
    vocab_size = 2048
    n_heads = 16
    moe_hidden_dim = 256
    num_shared_experts = 2
    dense_hidden_dim = 1024
    rope_dim = 64
    num_experts = 8
    n_dense_layers = 1

    enable_sp = parallelism.enable_sequence_parallel
    layers = _build_dsv3_layers(
        n_layers=n_layers,
        n_dense_layers=n_dense_layers,
        dim=dim,
        n_heads=n_heads,
        q_lora_rank=0,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=rope_dim,
        v_head_dim=128,
        mscale=0.70,
        dense_hidden_dim=dense_hidden_dim,
        moe_hidden_dim=moe_hidden_dim,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        router_top_k=3,
        router_score_func=Sigmoid.Config(),
        router_route_norm=True,
        aux_loss_coeff=1e-3,
        attn_backend=attn_backend,
        rope=ComplexRoPE.Config(
            dim=rope_dim,
            max_context_length=seq_len,
            theta=10000.0,
            scaling=YaRNScalingConfig(factor=40.0),
        ),
        enable_sp=enable_sp,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )
    return DeepSeekV3Model.Config(
        max_context_length=seq_len,
        vocab_size=vocab_size,
        dim=dim,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=1e-6,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        mtp_layers=_build_mtp_layers(
            layers[-1],
            dim=dim,
            num_mtp_layers=num_mtp_layers,
            enable_sp=enable_sp,
        ),
    )


def _16b(
    attn_backend: str,
    num_mtp_layers: int = 0,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> DeepSeekV3Model.Config:
    dim = 2048
    n_layers = 27
    vocab_size = 102400
    n_heads = 16
    moe_hidden_dim = 1408
    num_shared_experts = 2
    dense_hidden_dim = 10944
    rope_dim = 64
    num_experts = 64
    n_dense_layers = 1

    enable_sp = parallelism.enable_sequence_parallel
    layers = _build_dsv3_layers(
        n_layers=n_layers,
        n_dense_layers=n_dense_layers,
        dim=dim,
        n_heads=n_heads,
        q_lora_rank=0,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=rope_dim,
        v_head_dim=128,
        mscale=0.70,
        dense_hidden_dim=dense_hidden_dim,
        moe_hidden_dim=moe_hidden_dim,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        router_top_k=6,
        router_score_func=Sigmoid.Config(),
        router_route_norm=True,
        aux_loss_coeff=1e-3,
        attn_backend=attn_backend,
        rope=ComplexRoPE.Config(
            dim=rope_dim,
            max_context_length=seq_len,
            theta=10000.0,
            scaling=YaRNScalingConfig(factor=40.0),
        ),
        enable_sp=enable_sp,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )
    return DeepSeekV3Model.Config(
        max_context_length=seq_len,
        vocab_size=vocab_size,
        dim=dim,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=1e-6,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        mtp_layers=_build_mtp_layers(
            layers[-1],
            dim=dim,
            num_mtp_layers=num_mtp_layers,
            enable_sp=enable_sp,
        ),
    )


def _236b(
    attn_backend: str,
    num_mtp_layers: int = 0,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> DeepSeekV3Model.Config:
    dim = 5120
    n_layers = 60
    vocab_size = 102400
    n_heads = 128
    q_lora_rank = 1536
    moe_hidden_dim = 1536
    num_shared_experts = 2
    dense_hidden_dim = 12288
    rope_dim = 64
    num_experts = 160
    n_dense_layers = 1

    enable_sp = parallelism.enable_sequence_parallel
    layers = _build_dsv3_layers(
        n_layers=n_layers,
        n_dense_layers=n_dense_layers,
        dim=dim,
        n_heads=n_heads,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=rope_dim,
        v_head_dim=128,
        mscale=1.0,
        dense_hidden_dim=dense_hidden_dim,
        moe_hidden_dim=moe_hidden_dim,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        router_top_k=6,
        router_score_func=Softmax.Config(),
        router_num_expert_groups=8,
        router_num_limited_groups=3,
        router_route_scale=16.0,
        aux_loss_coeff=1e-3,
        attn_backend=attn_backend,
        rope=ComplexRoPE.Config(
            dim=rope_dim,
            max_context_length=seq_len,
            theta=10000.0,
            scaling=YaRNScalingConfig(factor=40.0),
        ),
        enable_sp=enable_sp,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )
    return DeepSeekV3Model.Config(
        max_context_length=seq_len,
        vocab_size=vocab_size,
        dim=dim,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=1e-6,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        mtp_layers=_build_mtp_layers(
            layers[-1],
            dim=dim,
            num_mtp_layers=num_mtp_layers,
            enable_sp=enable_sp,
        ),
    )


def _671b(
    attn_backend: str,
    num_mtp_layers: int = 0,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> DeepSeekV3Model.Config:
    dim = 7168
    n_layers = 61
    vocab_size = 129280
    n_heads = 128
    q_lora_rank = 1536
    moe_hidden_dim = 2048
    num_shared_experts = 1
    dense_hidden_dim = 18432
    rope_dim = 64
    num_experts = 256
    n_dense_layers = 3

    enable_sp = parallelism.enable_sequence_parallel
    layers = _build_dsv3_layers(
        n_layers=n_layers,
        n_dense_layers=n_dense_layers,
        dim=dim,
        n_heads=n_heads,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=rope_dim,
        v_head_dim=128,
        mscale=1.0,
        dense_hidden_dim=dense_hidden_dim,
        moe_hidden_dim=moe_hidden_dim,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        router_top_k=8,
        router_score_func=Sigmoid.Config(),
        router_num_expert_groups=8,
        router_num_limited_groups=4,
        router_route_scale=2.5,
        router_route_norm=True,
        aux_loss_coeff=1e-3,
        attn_backend=attn_backend,
        rope=ComplexRoPE.Config(
            dim=rope_dim,
            max_context_length=seq_len,
            theta=10000.0,
            scaling=YaRNScalingConfig(factor=40.0),
        ),
        enable_sp=enable_sp,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )
    return DeepSeekV3Model.Config(
        max_context_length=seq_len,
        vocab_size=vocab_size,
        dim=dim,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=1e-6,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        mtp_layers=_build_mtp_layers(
            layers[-1],
            dim=dim,
            num_mtp_layers=num_mtp_layers,
            enable_sp=enable_sp,
        ),
    )


MODEL_FLAVORS = {
    "debugmodel": (_debugmodel, 16384),
    "16B": (_16b, 16384),
    "236B": (_236b, 16384),
    "671B": (_671b, 16384),
}


def _build_from_hf_config(
    hf_config: Any,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None,
    attn_backend: str,
    num_mtp_layers: int,
) -> DeepSeekV3Model.Config:
    text = hf_config.get_text_config()
    n_layers = text.num_hidden_layers
    if type(n_layers) is not int or n_layers < 1:
        raise ValueError(f"Invalid num_hidden_layers {n_layers!r}")
    max_context_len = text.max_position_embeddings
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max_position_embeddings "
            f"{max_context_len}"
        )

    num_experts = text.n_routed_experts
    top_k = text.num_experts_per_tok
    if type(num_experts) is not int or num_experts <= top_k:
        raise ValueError(
            f"Invalid n_routed_experts {num_experts!r} for num_experts_per_tok={top_k}"
        )
    if num_experts % parallelism.expert_parallel_degree != 0:
        raise ValueError(
            f"n_routed_experts {num_experts} must be divisible by "
            f"expert_parallel_degree {parallelism.expert_parallel_degree}"
        )
    num_expert_groups = getattr(text, "n_group", None)
    num_limited_groups = getattr(text, "topk_group", None)

    scoring_func = text.scoring_func
    if scoring_func == "sigmoid":
        router_score_func: UnaryActivationFn.Config = Sigmoid.Config()
    elif scoring_func == "softmax":
        router_score_func = Softmax.Config()
    else:
        raise ValueError(f"Unsupported scoring_func {scoring_func!r}")

    rope_parameters = getattr(text, "rope_parameters", None)
    rope_theta = (
        rope_parameters["rope_theta"]
        if isinstance(rope_parameters, dict) and "rope_theta" in rope_parameters
        else text.rope_theta
    )
    rope_scaling = (
        rope_parameters
        if isinstance(rope_parameters, dict)
        else getattr(text, "rope_scaling", None)
    )
    scaling = None
    mscale = 1.0
    if isinstance(rope_scaling, dict):
        rope_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
        if rope_type == "yarn":
            yarn_kwargs: dict[str, Any] = {"factor": float(rope_scaling["factor"])}
            if "original_max_position_embeddings" in rope_scaling:
                yarn_kwargs["original_seq_len"] = int(
                    rope_scaling["original_max_position_embeddings"]
                )
            if "beta_fast" in rope_scaling:
                yarn_kwargs["beta_fast"] = float(rope_scaling["beta_fast"])
            if "beta_slow" in rope_scaling:
                yarn_kwargs["beta_slow"] = float(rope_scaling["beta_slow"])
            scaling = YaRNScalingConfig(**yarn_kwargs)
            mscale = float(rope_scaling.get("mscale", 1.0))
        elif rope_type not in (None, "default"):
            raise ValueError(f"Unsupported rope_type {rope_type!r}")

    norm_eps = float(text.rms_norm_eps)
    dim = text.hidden_size
    vocab_size = text.vocab_size
    rope_dim = text.qk_rope_head_dim
    enable_sp = parallelism.enable_sequence_parallel
    layers = _build_dsv3_layers(
        n_layers=n_layers,
        n_dense_layers=text.first_k_dense_replace,
        dim=dim,
        n_heads=text.num_attention_heads,
        q_lora_rank=getattr(text, "q_lora_rank", None) or 0,
        kv_lora_rank=text.kv_lora_rank,
        qk_nope_head_dim=text.qk_nope_head_dim,
        qk_rope_head_dim=rope_dim,
        v_head_dim=text.v_head_dim,
        mscale=mscale,
        dense_hidden_dim=text.intermediate_size,
        moe_hidden_dim=text.moe_intermediate_size,
        num_experts=num_experts,
        num_shared_experts=text.n_shared_experts,
        router_top_k=top_k,
        router_score_func=router_score_func,
        router_num_expert_groups=num_expert_groups,
        router_num_limited_groups=num_limited_groups,
        router_route_scale=float(text.routed_scaling_factor),
        router_route_norm=bool(text.norm_topk_prob),
        aux_loss_coeff=1e-3,
        attn_backend=attn_backend,
        rope=ComplexRoPE.Config(
            dim=rope_dim,
            max_context_length=context_len,
            theta=float(rope_theta),
            scaling=scaling,
        ),
        norm_eps=norm_eps,
        enable_sp=enable_sp,
        enable_ep=parallelism.expert_parallel_degree > 1,
    )
    return DeepSeekV3Model.Config(
        max_context_length=context_len,
        vocab_size=vocab_size,
        dim=dim,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        mtp_layers=_build_mtp_layers(
            layers[-1],
            dim=dim,
            num_mtp_layers=num_mtp_layers,
            enable_sp=enable_sp,
        ),
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    num_mtp_layers: int = 0,
    hf_config: Any | None = None,
) -> DeepSeekV3Model.Config:
    if hf_config is not None:
        return _build_from_hf_config(
            hf_config,
            parallelism=parallelism,
            seq_len=seq_len,
            attn_backend=attn_backend,
            num_mtp_layers=num_mtp_layers,
        )
    get_config, max_context_len = MODEL_FLAVORS[flavor]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    config = get_config(
        attn_backend=attn_backend,
        num_mtp_layers=num_mtp_layers,
        seq_len=context_len,
        parallelism=parallelism,
    )
    return config
