# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native Inkling 2 Small and shared-depth Mini decoder configurations."""

from dataclasses import dataclass, replace
from functools import partial

from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import Linear, Sigmoid, SiTUGLU, VocabParallelEmbedding
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    replicated_state_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import MoE, RoutedExperts, TokenChoiceTopKRouter
from torchtitan.models.common.moe.sharding import (
    moe_sharding_config,
    routed_expert_linear_sharding_config,
    routed_experts_sharding_config,
    router_gate_sharding_config,
    router_sharding_config,
)
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

from .attention import (
    Inkling2Attention,
    Inkling2FlexAttention,
    Inkling2ShortConvolution,
    Inkling2SlidingWindowFlexAttention,
)
from .model import (
    Inkling2,
    Inkling2Block,
    Inkling2LMHead,
    Inkling2Loop,
    Inkling2MessageGate,
    Inkling2Mini,
    Inkling2RMSNorm,
)
from .moe import Inkling2RouterGate


@dataclass(kw_only=True, frozen=True)
class _Shape:
    dim: int
    num_layers: int
    num_heads: int
    num_experts: int
    expert_hidden_dim: int
    num_kv_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window: int = 1024
    full_attention_every: int = 6
    log_scaling_n_floor: int = 8192
    block_size: int = 6
    top_k: int = 8
    vocab_size: int = 201024
    output_vocab_size: int = 200058
    loop: Inkling2Loop | None = None
    message_gate_rank: int | None = None


_DEBUG = _Shape(
    dim=64,
    num_layers=4,
    num_heads=4,
    num_kv_heads=2,
    head_dim=16,
    d_rel=4,
    rel_extent=8,
    sliding_window=4,
    full_attention_every=2,
    log_scaling_n_floor=128000,
    block_size=2,
    num_experts=4,
    expert_hidden_dim=32,
    top_k=2,
    vocab_size=2020,
    output_vocab_size=2020,
)
MODEL_FLAVORS = {
    "2-small": _Shape(
        dim=4608, num_layers=48, num_heads=48, num_experts=384, expert_hidden_dim=2304
    ),
    "2-mini": _Shape(
        dim=2304,
        num_layers=24,
        num_heads=24,
        num_experts=128,
        expert_hidden_dim=1152,
        loop=Inkling2Loop(start=6, end=18, passes=3),
        message_gate_rank=64,
    ),
    "debug-small": _DEBUG,
    "debug-mini": replace(
        _DEBUG,
        num_layers=8,
        loop=Inkling2Loop(start=2, end=6, passes=2),
        message_gate_rank=4,
    ),
}

_NORMAL = partial(nn.init.normal_, std=0.02)
_CONV_KERNEL = 4
_MAX_CONTEXT = 1048576


def _linear(
    in_features: int, out_features: int, *, preserve_dtype: bool = False
) -> Linear.Config:
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        param_init={"weight": _NORMAL},
        preserve_dtype_params=("weight",) if preserve_dtype else (),
        sharding_config=replicated_state_sharding_config("weight"),
    )


def _norm(dim: int) -> Inkling2RMSNorm.Config:
    return Inkling2RMSNorm.Config(
        normalized_shape=dim,
        eps=1e-6,
        param_init={"weight": nn.init.ones_},
        sharding_config=norm_sharding_config(enable_sp=False),
    )


def _attention(shape: _Shape, *, full: bool) -> Inkling2Attention.Config:
    dim = shape.dim
    q_width = shape.num_heads * shape.head_dim
    kv_width = shape.num_kv_heads * shape.head_dim
    num_taps = shape.num_kv_heads * _CONV_KERNEL
    init = {
        "q_scale": nn.init.ones_,
        "rel_scale": nn.init.ones_,
        "rel_proj": _NORMAL,
        "k_conv_weight": nn.init.zeros_ if full else _NORMAL,
        "v_conv_weight": nn.init.zeros_ if full else _NORMAL,
    }
    return Inkling2Attention.Config(
        n_heads=shape.num_heads,
        n_kv_heads=shape.num_kv_heads,
        head_dim=shape.head_dim,
        d_rel=shape.d_rel,
        rel_extent=shape.rel_extent if full else shape.sliding_window,
        log_scaling_n_floor=shape.log_scaling_n_floor,
        inner_attention=(
            Inkling2FlexAttention.Config()
            if full
            else Inkling2SlidingWindowFlexAttention.Config(
                sliding_window_size=shape.sliding_window
            )
        ),
        k_short_conv=Inkling2ShortConvolution.Config(),
        v_short_conv=Inkling2ShortConvolution.Config(),
        wq=_linear(dim, q_width),
        wk=_linear(dim, kv_width),
        wv=_linear(dim, kv_width),
        wo=_linear(q_width, dim),
        wr=_linear(dim, shape.num_heads * shape.d_rel),
        wgate=_linear(dim, q_width),
        wsink=_linear(dim, shape.num_heads),
        wk_taps=_linear(dim, num_taps) if full else None,
        wv_taps=_linear(dim, num_taps) if full else None,
        conv_kernel_size=_CONV_KERNEL,
        param_init=init,
        preserve_dtype_params=() if full else ("k_conv_weight", "v_conv_weight"),
        sharding_config=replicated_state_sharding_config(*init),
    )


def _moe(shape: _Shape, *, enable_ep: bool) -> MoE.Config:
    expert_layout = routed_expert_linear_sharding_config(enable_ep=enable_ep)
    return MoE.Config(
        num_experts=shape.num_experts,
        load_balance_coeff=1e-3,
        router=TokenChoiceTopKRouter.Config(
            num_experts=shape.num_experts,
            gate=Inkling2RouterGate.Config(
                in_features=shape.dim,
                out_features=shape.num_experts,
                param_init={"weight": _NORMAL},
                sharding_config=router_gate_sharding_config(),
            ),
            score_func=Sigmoid.Config(),
            top_k=shape.top_k,
            route_norm=True,
            route_scale=8.0,
            sharding_config=router_sharding_config(),
        ),
        routed_experts=RoutedExperts.Config(
            w13=GroupedLinear.Config(
                group_size=shape.num_experts,
                in_features=shape.dim,
                out_features=shape.expert_hidden_dim,
                num_linears=2,
                param_init={"weight": _NORMAL},
                sharding_config=expert_layout,
            ),
            w2=GroupedLinear.Config(
                group_size=shape.num_experts,
                in_features=shape.expert_hidden_dim,
                out_features=shape.dim,
                param_init={"weight": _NORMAL},
                sharding_config=expert_layout,
            ),
            token_dispatcher=AllToAllTokenDispatcher.Config(
                num_experts=shape.num_experts, top_k=shape.top_k
            ),
            activation_fn=SiTUGLU.Config(beta=4.0, linear_beta=25.0),
            sharding_config=routed_experts_sharding_config(),
        ),
        sharding_config=moe_sharding_config(enable_sp=False),
    )


def _block(shape: _Shape, *, index: int, enable_ep: bool) -> Inkling2Block.Config:
    message_gate = None
    if shape.loop is not None and shape.loop.start <= index < shape.loop.end:
        rank = shape.message_gate_rank
        assert rank is not None
        message_gate = Inkling2MessageGate.Config(
            down_proj=_linear(2 * shape.dim, rank),
            forget_gate_proj=_linear(rank, shape.dim, preserve_dtype=True),
            message_gate_proj=_linear(rank, shape.dim, preserve_dtype=True),
        )
    init = {"mlp_query": nn.init.zeros_, "attention_conv": _NORMAL, "ffn_conv": _NORMAL}
    if index > 0:
        init["attn_query"] = nn.init.zeros_
    return Inkling2Block.Config(
        layer_idx=index,
        block_size=shape.block_size,
        conv_kernel_size=_CONV_KERNEL,
        message_gate=message_gate,
        attention_short_conv=Inkling2ShortConvolution.Config(),
        ffn_short_conv=Inkling2ShortConvolution.Config(),
        attention=_attention(shape, full=(index + 1) % shape.full_attention_every == 0),
        attention_norm=_norm(shape.dim),
        ffn_norm=_norm(shape.dim),
        feed_forward=_moe(shape, enable_ep=enable_ep),
        param_init=init,
        preserve_dtype_params=tuple(init),
        sharding_config=replicated_state_sharding_config(*init),
    )


def build_model_config(
    flavor: str, *, parallelism: ParallelismConfig, seq_len: int | None = None
) -> Inkling2.Config:
    """Build native Inkling 2 with data parallelism and optional expert parallelism."""
    shape = MODEL_FLAVORS[flavor]
    ep = parallelism.expert_parallel_degree
    if seq_len is not None and not 1 <= seq_len <= _MAX_CONTEXT:
        raise ValueError(f"seq_len must be in [1, {_MAX_CONTEXT}], got {seq_len}.")
    init = {"final_query": nn.init.zeros_}
    if shape.loop is not None:
        init["message_query"] = nn.init.zeros_
        model_config = partial(Inkling2Mini.Config, loop=shape.loop)
    else:
        model_config = Inkling2.Config
    return model_config(
        dim=shape.dim,
        vocab_size=shape.vocab_size,
        max_context_length=seq_len if seq_len is not None else _MAX_CONTEXT,
        layers=[
            _block(shape, index=i, enable_ep=ep > 1) for i in range(shape.num_layers)
        ],
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=shape.vocab_size,
            embedding_dim=shape.dim,
            param_init={"weight": _NORMAL},
            sharding_config=token_embedding_sharding_config(enable_sp=False),
        ),
        embed_norm=_norm(shape.dim),
        norm=_norm(shape.dim),
        lm_head=Inkling2LMHead.Config(
            in_features=shape.dim,
            out_features=shape.output_vocab_size,
            softcap=30.0,
            param_init={"weight": _NORMAL},
            sharding_config=lm_head_sharding_config(),
        ),
        param_init=init,
        sharding_config=replicated_state_sharding_config(*init),
    )
