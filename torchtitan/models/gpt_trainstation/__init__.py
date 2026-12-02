# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GptTrainstation: a GQA decoder with muP, mixing dense MLP and MoE layers.

Every layer uses GQA (CosSin RoPE, QK norm). Flavors:

``debugmodel`` repeats a four-layer FFN pattern so that every pipeline stage of
a 2-stage split sees every FFN type:

    layer % 4 == 0: dense MLP
    layer % 4 == 1: MoE, softmax router, routed experts only
    layer % 4 == 2: MoE, sigmoid router, shared experts, aux loss
    layer % 4 == 3: dense MLP

``130m`` is a dense 24-layer model with about 130M non-embedding parameters.
``2b`` is a dense 32-layer model with about 2.2B non-embedding parameters,
without muP.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch.nn as nn

from torchtitan.components.optimizer import register_moe_load_balancing_hook
from torchtitan.config.transform import (
    ModelConfigConverter,
    validate_converter_compatibility,
)
from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.models.common import (
    CosSinRoPE,
    Embedding,
    Linear,
    RMSNorm,
    Sigmoid,
    Softmax,
)
from torchtitan.models.common.aux_loss import register_aux_loss_zero_hook
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
)
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.moe import MoE
from torchtitan.models.qwen3.parallelize import parallelize_qwen3
from torchtitan.protocols.model_spec import ModelSpec

from .model import GptTrainstationModel, GptTrainstationTransformerBlock

__all__ = [
    "GptTrainstationModel",
    "MuPConfig",
    "GptTrainstationTransformerBlock",
    "gpt_trainstation_configs",
    "model_registry",
]


_NORM_INIT = {"weight": nn.init.ones_}
_EPS = 1e-6

# The deepseek-v4-d1 tokenizer's 128,148 ids padded to a multiple of 128.
DENSE_VOCAB_SIZE = 128256


@dataclass(kw_only=True, slots=True)
class MuPConfig:
    """muP multipliers, following lm-engine.

    Token embeddings are scaled by ``m_emb``, each residual branch by
    ``m_residual``, and logits by ``1 / m_width`` (``m_width = dim / base_dim``).
    Hidden matrices init with std ``initializer_range / sqrt(m_width)`` and train at
    ``lr / m_width`` (see ``config_registry.mup_adamw_optimizer``).
    """

    m_width: float
    m_emb: float | None = None
    m_residual: float | None = None


# Arbitrary (untuned) values; the debug model only needs muP exercised.
_DEBUG_MUP = MuPConfig(m_width=2, m_emb=12, m_residual=0.22)


def _normal_init(std: float) -> dict[str, Callable]:
    return {"weight": partial(nn.init.normal_, std=std), "bias": nn.init.zeros_}


def _ffn(
    *,
    dim: int,
    hidden_dim: int,
    hidden_init: dict[str, Callable],
    out_proj_init: dict[str, Callable],
) -> FeedForward.Config:
    # make_ffn_config ties the up (w3) init to w2; lm-engine inits up like gate.
    ffn = make_ffn_config(
        dim=dim,
        hidden_dim=hidden_dim,
        w1_param_init=hidden_init,
        w2w3_param_init=hidden_init,
    )
    ffn.w2.param_init = out_proj_init
    return ffn


def _experts_init(
    hidden_init: dict[str, Callable], out_proj_init: dict[str, Callable]
) -> dict[str, Callable]:
    return {
        "w1_EFD": hidden_init["weight"],
        "w2_EDF": out_proj_init["weight"],
        "w3_EFD": hidden_init["weight"],
    }


def _mup_inits(
    *, initializer_range: float, mup: MuPConfig | None, n_layers: int
) -> tuple[dict[str, Callable], dict[str, Callable]]:
    """lm-engine "mup" init, or its "normal" init when ``mup`` is None.

    Both are plain normal (not truncated). Returns ``(hidden_init,
    out_proj_init)``: hidden matrices use std ``initializer_range /
    sqrt(m_width)`` (``initializer_range`` without muP), and output projections
    (attention wo, FFN and expert down projections) additionally divide by
    ``sqrt(2 * n_layers)``. The embedding and LM head use std
    ``initializer_range`` (see ``_model_config``).
    """
    hidden_std = initializer_range
    if mup is not None:
        hidden_std /= math.sqrt(mup.m_width)
    out_proj_std = hidden_std / math.sqrt(2 * n_layers)
    return _normal_init(hidden_std), _normal_init(out_proj_std)


def _model_config(
    *,
    dim: int,
    vocab_size: int,
    layers: list[GptTrainstationTransformerBlock.Config],
    mup: MuPConfig | None,
    initializer_range: float,
    enable_weight_tying: bool = False,
) -> GptTrainstationModel.Config:
    return GptTrainstationModel.Config(
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=Embedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init={"weight": partial(nn.init.normal_, std=initializer_range)},
        ),
        norm=_norm(dim),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_normal_init(initializer_range),
        ),
        layers=layers,
        m_emb=mup.m_emb if mup is not None else None,
        m_width=mup.m_width if mup is not None else None,
        enable_weight_tying=enable_weight_tying,
    )


def _norm(dim: int) -> RMSNorm.Config:
    return RMSNorm.Config(normalized_shape=dim, eps=_EPS, param_init=_NORM_INIT)


def _moe(
    *,
    dim: int,
    hidden_dim: int,
    num_experts: int,
    top_k: int,
    with_shared_experts: bool,
    hidden_init: dict[str, Callable],
    out_proj_init: dict[str, Callable],
    moe_comm_backend: str,
    non_blocking_capacity_factor: float | None,
) -> MoE.Config:
    """MoE in one of two styles.

    ``with_shared_experts=False``: softmax top-k router, routed experts only.
    ``with_shared_experts=True``: sigmoid top-k router, shared experts, and a
    microbatch-wise auxiliary load-balancing loss.
    """
    router = make_router_config(
        dim=dim,
        num_experts=num_experts,
        gate_param_init=hidden_init,
        top_k=top_k,
        score_func=Sigmoid.Config() if with_shared_experts else Softmax.Config(),
        route_norm=True,
    )
    return make_moe_config(
        num_experts=num_experts,
        router=router,
        routed_experts=make_routed_experts_config(
            dim=dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            param_init=_experts_init(hidden_init, out_proj_init),
            comm_backend=moe_comm_backend,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
        ),
        shared_experts=(
            _ffn(
                dim=dim,
                hidden_dim=hidden_dim,
                hidden_init=hidden_init,
                out_proj_init=out_proj_init,
            )
            if with_shared_experts
            else None
        ),
        aux_loss_coeff=1e-3 if with_shared_experts else None,
    )


def _debugmodel(
    attn_backend: str,
    moe_comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
    *,
    seq_len: int,
    initializer_range: float,
    attention_multiplier: float | None,
) -> GptTrainstationModel.Config:
    dim = 256
    n_layers = 8
    vocab_size = 2048
    n_heads = 16
    head_dim = 64
    dense_hidden_dim = 768
    moe_hidden_dim = 256
    num_experts = 8
    top_k = 2

    inner_attention = get_attention_config(attn_backend)
    rope = CosSinRoPE.Config(dim=head_dim, max_context_length=seq_len, theta=1000000.0)
    hidden_init, out_proj_init = _mup_inits(
        initializer_range=initializer_range, mup=_DEBUG_MUP, n_layers=n_layers
    )

    layers = []
    for layer_id in range(n_layers):
        kind = layer_id % 4
        attention = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=8,
            head_dim=head_dim,
            wqkv_param_init=hidden_init,
            wo_param_init=out_proj_init,
            inner_attention=inner_attention,
            rope=rope,
            qk_norm=_norm(head_dim),
            attention_multiplier=attention_multiplier,
        )

        if kind in (0, 3):
            feed_forward = _ffn(
                dim=dim,
                hidden_dim=dense_hidden_dim,
                hidden_init=hidden_init,
                out_proj_init=out_proj_init,
            )
            moe = None
        else:
            feed_forward = None
            moe = _moe(
                dim=dim,
                hidden_dim=moe_hidden_dim,
                num_experts=num_experts,
                top_k=top_k,
                with_shared_experts=kind == 2,
                hidden_init=hidden_init,
                out_proj_init=out_proj_init,
                moe_comm_backend=moe_comm_backend,
                non_blocking_capacity_factor=non_blocking_capacity_factor,
            )

        layers.append(
            GptTrainstationTransformerBlock.Config(
                attention=attention,
                attention_norm=_norm(dim),
                ffn_norm=_norm(dim),
                feed_forward=feed_forward,
                moe=moe,
                m_residual=_DEBUG_MUP.m_residual,
            )
        )

    return _model_config(
        dim=dim,
        vocab_size=vocab_size,
        layers=layers,
        mup=_DEBUG_MUP,
        initializer_range=initializer_range,
    )


def _dense(
    attn_backend: str,
    moe_comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
    *,
    seq_len: int,
    initializer_range: float,
    attention_multiplier: float | None,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    hidden_dim: int,
    mup: MuPConfig | None,
    vocab_size: int = DENSE_VOCAB_SIZE,
) -> GptTrainstationModel.Config:
    """Dense model sized for the deepseek-v4-d1 tokenizer.

    ``mup=None`` builds a standard-parametrization model (no muP multipliers,
    lm-engine's "normal" init). The embedding is tied to the LM head. The
    default vocab is the tokenizer's 128,148 ids padded to a multiple of 128.
    """
    if moe_comm_backend != "standard" or non_blocking_capacity_factor is not None:
        raise ValueError(
            "Dense flavors have no MoE layers; moe_comm_backend and "
            "non_blocking_capacity_factor do not apply."
        )
    inner_attention = get_attention_config(attn_backend)
    rope = CosSinRoPE.Config(dim=head_dim, max_context_length=seq_len, theta=1000000.0)
    hidden_init, out_proj_init = _mup_inits(
        initializer_range=initializer_range, mup=mup, n_layers=n_layers
    )

    layers = [
        GptTrainstationTransformerBlock.Config(
            attention=make_gqa_config(
                dim=dim,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                wqkv_param_init=hidden_init,
                wo_param_init=out_proj_init,
                inner_attention=inner_attention,
                rope=rope,
                qk_norm=_norm(head_dim),
                attention_multiplier=attention_multiplier,
            ),
            attention_norm=_norm(dim),
            ffn_norm=_norm(dim),
            feed_forward=_ffn(
                dim=dim,
                hidden_dim=hidden_dim,
                hidden_init=hidden_init,
                out_proj_init=out_proj_init,
            ),
            moe=None,
            m_residual=mup.m_residual if mup is not None else None,
        )
        for _ in range(n_layers)
    ]

    return _model_config(
        dim=dim,
        vocab_size=vocab_size,
        layers=layers,
        mup=mup,
        initializer_range=initializer_range,
        enable_weight_tying=True,
    )


# 24 layers: 129.8M non-embedding params plus an 82.1M tied embedding.
_dense_130m = partial(
    _dense,
    dim=640,
    n_layers=24,
    n_heads=10,
    n_kv_heads=5,
    head_dim=64,
    hidden_dim=2176,
    mup=None,
)

# 32 layers: 2.22B non-embedding params plus a 328.3M tied embedding. Standard
# parametrization (no muP).
_dense_2b = partial(
    _dense,
    dim=2560,
    n_layers=32,
    n_heads=20,
    n_kv_heads=5,
    head_dim=128,
    hidden_dim=6912,
    mup=None,
)


_dense_7b = partial(
    _dense,
    dim=4096,
    n_layers=40,
    n_heads=32,
    n_kv_heads=8,
    head_dim=128,
    hidden_dim=11008,
    mup=None,
)


gpt_trainstation_configs = {
    "debugmodel": (_debugmodel, 4096),
    "130m": (_dense_130m, 4096),
    "2b": (_dense_2b, 4096),
    "7b": (_dense_7b, 4096),
}


def _post_optimizer_build_fn(optimizers, model_parts, parallel_dims):
    """Register step pre-hooks for load balancing and aux-loss accumulators."""
    register_moe_load_balancing_hook(optimizers, model_parts, parallel_dims)
    register_aux_loss_zero_hook(optimizers, model_parts, parallel_dims)


def model_registry(
    flavor: str,
    *,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    moe_comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
    initializer_range: float = 0.02,
    attention_multiplier: float | None = None,
    mup_override: MuPConfig | None = None,
    vocab_size: int | None = None,
    converters: list[ModelConfigConverter.Config] | None = None,
) -> ModelSpec:
    """Build a flavor's ModelSpec.

    ``mup_override`` replaces a dense flavor's built-in muP multipliers; ``None``
    keeps the flavor's own (which is no muP for ``2b`` and ``7b``).
    ``vocab_size`` replaces a dense flavor's vocab size, used as given (no
    padding); ``None`` keeps ``DENSE_VOCAB_SIZE``.
    """
    get_config, max_context_len = gpt_trainstation_configs[flavor]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    dense_overrides = {}
    if mup_override is not None:
        dense_overrides["mup"] = mup_override
    if vocab_size is not None:
        dense_overrides["vocab_size"] = vocab_size
    if dense_overrides and flavor == "debugmodel":
        raise ValueError("mup_override and vocab_size apply only to the dense flavors.")
    config = get_config(
        attn_backend=attn_backend,
        moe_comm_backend=moe_comm_backend,
        non_blocking_capacity_factor=non_blocking_capacity_factor,
        seq_len=context_len,
        initializer_range=initializer_range,
        attention_multiplier=attention_multiplier,
        **dense_overrides,
    )
    if converters is not None:
        validate_converter_compatibility(converters)
        for c in converters:
            config = c.build().convert(config)
    return ModelSpec(
        name="gpt_trainstation",
        flavor=flavor,
        model=config,
        max_context_length=context_len,
        # Nothing model-specific happens at parallelize time: per-layer
        # sharding is set in ``update_from_config``, so Qwen3's generic
        # Decoder parallelize (AC, compile, FSDP) applies unchanged.
        parallelize_fn=parallelize_qwen3,
        pipelining_fn=pipeline_llm,
        post_optimizer_build_fn=_post_optimizer_build_fn,
        # No released checkpoint, so there is no HF format to convert.
        state_dict_adapter=None,
    )
