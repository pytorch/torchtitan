# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Construct the complete decoder config, including TP and CP layouts."""

from dataclasses import replace
from functools import partial

import spmd_types as spmd
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
)
from torchtitan.models.common.decoder_sharding import (
    dense_param_placement,
    inner_attention_local_spmd_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    rope_cache_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.common.rope import ComplexRoPE

from ..infra.parallelize import projection_sharding
from .model import (
    ModalityLinear,
    ModalityNorm,
    MoTAttention,
    MoTBlock,
    MoTDecoder,
    MoTFeedForward,
)


def build_model_config(
    *,
    parallelism: ParallelismConfig,
    dim: int,
    hidden_dim: int,
    num_heads: int,
    num_layers: int,
    vocab_size: int,
    latent_dim: int,
    max_context_length: int,
    num_modalities: int = 2,
) -> MoTDecoder.Config:
    """Build a packed decoder with one text stream and equal-width continuous experts."""
    if min(dim, hidden_dim, vocab_size, latent_dim, max_context_length) <= 0:
        raise ValueError("Model dimensions and context length must be positive")
    tp = parallelism.tensor_parallel_degree
    if num_heads <= 0 or dim % (2 * num_heads):
        raise ValueError("RoPE requires a positive head count and an even head width")
    if num_heads % tp or hidden_dim % tp or vocab_size % tp:
        raise ValueError("TP must divide the head count, FFN width and vocabulary size")
    if tp > 1 and parallelism.enable_sequence_parallel:
        raise ValueError("This decoder requires enable_sequence_parallel=False with TP")
    if (
        parallelism.pipeline_parallel_degree > 1
        or parallelism.expert_parallel_degree > 1
    ):
        raise ValueError("This decoder supports FSDP2, TP and CP only")

    def norm():
        return ModalityNorm.Config(
            num_modalities=num_modalities,
            dim=dim,
            param_init={"weight": nn.init.ones_},
            sharding_config=replace(
                norm_sharding_config(enable_sp=False), local_spmd=True
            ),
        )

    def projection(in_features, out_features, *, columnwise, std):
        return ModalityLinear.Config(
            group_size=num_modalities,
            in_features=in_features,
            out_features=out_features,
            param_init={"weight": partial(nn.init.trunc_normal_, std=std)},
            sharding_config=projection_sharding(columnwise=columnwise),
        )

    def latent_projection(in_features, out_features):
        return Linear.Config(
            in_features=in_features,
            out_features=out_features,
            inplace_wgrad_accum=False,
            param_init={
                "weight": partial(nn.init.trunc_normal_, std=in_features**-0.5)
            },
            sharding_config=ShardingConfig(
                state_shardings={"weight": dense_param_placement(tp=spmd.I)}
            ),
        )

    head_dim = dim // num_heads
    backend = (
        AllGatherKVFlexInnerAttention
        if parallelism.context_parallel_degree > 1
        else FlexInnerAttention
    )
    layers = []
    for layer_id in range(num_layers):
        std = depth_scaled_std(0.02, layer_id)
        layers.append(
            MoTBlock.Config(
                attention_norm=norm(),
                ffn_norm=norm(),
                attention=MoTAttention.Config(
                    n_heads=num_heads,
                    head_dim=head_dim,
                    qkv=projection(dim, 3 * dim, columnwise=True, std=0.02),
                    wo=projection(dim, dim, columnwise=False, std=std),
                    rope=ComplexRoPE.Config(
                        dim=head_dim,
                        max_context_length=max_context_length,
                        sharding_config=rope_cache_sharding_config(),
                    ),
                    inner_attention=backend.Config(
                        sharding_config=inner_attention_local_spmd_sharding_config()
                    ),
                ),
                feed_forward=MoTFeedForward.Config(
                    w1=projection(dim, hidden_dim, columnwise=True, std=0.02),
                    w3=projection(dim, hidden_dim, columnwise=True, std=0.02),
                    w2=projection(hidden_dim, dim, columnwise=False, std=std),
                ),
            )
        )
    return MoTDecoder.Config(
        dim=dim,
        vocab_size=vocab_size,
        max_context_length=max_context_length,
        layers=layers,
        norm=norm(),
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init={"weight": nn.init.normal_},
            sharding_config=token_embedding_sharding_config(enable_sp=False),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            inplace_wgrad_accum=False,
            param_init={"weight": partial(nn.init.trunc_normal_, std=dim**-0.5)},
            sharding_config=lm_head_sharding_config(),
        ),
        latent_in=latent_projection(latent_dim, dim),
        latent_out=latent_projection(dim, latent_dim),
    )
