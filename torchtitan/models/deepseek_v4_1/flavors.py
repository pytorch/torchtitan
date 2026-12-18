# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The released Flash architecture and a feature-preserving debug architecture."""

import copy
from collections.abc import Callable
from dataclasses import fields, replace
from functools import partial
from typing import Any, Literal

import spmd_types as spmd
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ColumnParallelLinear,
    ComplexRoPE,
    HiMidLoLinear,
    Linear,
    RMSNorm,
    RowParallelLinear,
    SqrtSoftplus,
    VocabParallelEmbedding,
)
from torchtitan.models.common.attention import DeterministicVarlenInnerAttention
from torchtitan.models.common.config_utils import (
    make_routed_experts_config,
    make_shared_expert_ffn_config,
)
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    dense_activation_placement,
    lm_head_sharding_config,
    norm_sharding_config,
    replicated_state_sharding_config,
    residual_activation_placement,
    rope_cache_sharding_config,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.moe.sharding import router_gate_sharding_config
from torchtitan.models.common.rope import CosSinVisionRoPE, YaRNScalingConfig
from torchtitan.models.common.row_sharded_embedding import (
    row_sharded_embedding_sharding_config,
    RowShardedEmbedding,
)
from torchtitan.models.common.vision_encoder import VisionAttention
from torchtitan.models.common.vision_encoder_sharding import (
    invariant_norm_sharding_config,
    vision_attention_sharding_config,
    vision_colwise_sharding_config,
    vision_inner_attention_sharding_config,
    vision_invariant_linear_sharding_config,
    vision_rope_sharding_config,
    vision_rowwise_sharding_config,
)
from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss
from torchtitan.models.deepseek_v4.mhc import HcPost
from torchtitan.models.deepseek_v4.sharding import (
    attn_sink_sharding_config,
    hc_post_sharding_config,
    wo_a_sharding_config,
)

from .attention import Compressor, CSA2InnerAttention, DeepSeekV41Attention, Indexer
from .dspark import ConfidenceHead, DSparkAttention, DSparkBlock, MarkovHead
from .engram import compressed_token_map, Engram, EngramHash, hash_primes
from .mhc import HcCoefficients
from .model import (
    DeepSeekV41Model,
    DeepSeekV41MultimodalModel,
    DeepSeekV41TransformerBlock,
)
from .moe import Float32LimitedSwiGLU, ModalityMoE, ModalityRouter
from .reference_attention import ReferenceVarlenInnerAttention
from .sharding import (
    compressor_sharding_config,
    csa2_inner_sharding_config,
    hc_coefficients_sharding_config,
    indexer_sharding_config,
    modality_moe_sharding_config,
    modality_router_sharding_config,
    residual_state_sharding_config,
    shared_attention_sharding_config,
    vision_gate_up_sharding_config,
)
from .vision import Aligner, VisionEncoder, VisionTransformerBlock

_LINEAR_INIT = {
    "weight": partial(nn.init.trunc_normal_, std=0.02),
    "bias": nn.init.zeros_,
}
_NORM_INIT = {"weight": nn.init.ones_}
_HC_INIT = {
    "hc_fn": partial(nn.init.trunc_normal_, std=0.02),
    "hc_base": nn.init.zeros_,
    "hc_scale": partial(nn.init.constant_, val=0.01),
}


# DP ranks own equal row shards of each Engram table; the released tables
# (384M rows, 8 x an odd number) are padded so power-of-two DP degrees up to
# 1024 divide them.
_ENGRAM_ROW_ALIGNMENT = 1024


def _replicated_linear(in_features, out_features, *, fp32=False):
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        bias=False,
        inplace_wgrad_accum=False,
        param_init=_LINEAR_INIT,
        preserve_dtype_params=("weight",) if fp32 else (),
        sharding_config=replicated_state_sharding_config("weight"),
    )


def _norm_config(dim, eps, *, sharding=None):
    return RMSNorm.Config(
        normalized_shape=dim,
        eps=eps,
        param_init=_NORM_INIT,
        preserve_dtype_params=("weight",),
        sharding_config=sharding or replicated_state_sharding_config("weight"),
    )


# The reference image processor caps an image at 1024 aligned tokens, so a
# single-row image is at most (1024 - 3) * 3 patches wide.
_VISION_MAX_COORDINATE = 3072


def _vision_configs(*, dim, released, attention_backend):
    vision_dim, heads, num_layers, intermediate, patch = (
        (1024, 16, 32, 2816, 14) if released else (64, 4, 2, 128, 2)
    )

    def linear(in_features, out_features, *, sharding, bias=True):
        return Linear.Config(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            param_init=_LINEAR_INIT,
            sharding_config=sharding,
        )

    norm = _norm_config(vision_dim, 1e-6, sharding=invariant_norm_sharding_config())
    blocks = []
    for _ in range(num_layers):
        blocks.append(
            VisionTransformerBlock.Config(
                norm1=replace(norm),
                norm2=replace(norm),
                attn=VisionAttention.Config(
                    dim=vision_dim,
                    num_heads=heads,
                    rope=CosSinVisionRoPE.Config(
                        dim=vision_dim // heads,
                        max_context_length=_VISION_MAX_COORDINATE,
                        theta=10000.0,
                        sharding_config=vision_rope_sharding_config(),
                    ),
                    wq=linear(
                        vision_dim,
                        vision_dim,
                        sharding=vision_colwise_sharding_config(input_tp=spmd.R),
                    ),
                    wk=linear(
                        vision_dim,
                        vision_dim,
                        sharding=vision_colwise_sharding_config(input_tp=spmd.R),
                    ),
                    wv=linear(
                        vision_dim,
                        vision_dim,
                        sharding=vision_colwise_sharding_config(input_tp=spmd.R),
                    ),
                    proj=RowParallelLinear.Config(
                        in_features=vision_dim,
                        out_features=vision_dim,
                        bias=True,
                        param_init=_LINEAR_INIT,
                        sharding_config=vision_rowwise_sharding_config(),
                    ),
                    inner_attention=(
                        DeterministicVarlenInnerAttention
                        if attention_backend == "fused"
                        else ReferenceVarlenInnerAttention
                    ).Config(sharding_config=vision_inner_attention_sharding_config()),
                    sharding_config=vision_attention_sharding_config(
                        positions_dp=spmd.V
                    ),
                ),
                mlp=DenseFeedForward.Config(
                    w13=ColumnParallelLinear.Config(
                        in_features=vision_dim,
                        out_features=intermediate,
                        num_linears=2,
                        bias=False,
                        param_init=_LINEAR_INIT,
                        sharding_config=vision_gate_up_sharding_config(),
                    ),
                    w2=RowParallelLinear.Config(
                        in_features=intermediate,
                        out_features=vision_dim,
                        bias=False,
                        param_init=_LINEAR_INIT,
                        sharding_config=vision_rowwise_sharding_config(),
                    ),
                ),
            )
        )
    vision = VisionEncoder.Config(
        patch_embed=linear(
            3 * patch**2,
            vision_dim,
            sharding=vision_invariant_linear_sharding_config(),
        ),
        layers=blocks,
        norm=norm,
        aligner=Aligner.Config(
            downsample_ratio=3,
            w1=linear(
                9 * vision_dim, dim, sharding=vision_invariant_linear_sharding_config()
            ),
            w2=linear(dim, dim, sharding=vision_invariant_linear_sharding_config()),
        ),
    )
    # Image start, newline and end markers; the model reads the rows directly.
    image_embeddings = VocabParallelEmbedding.Config(
        num_embeddings=3,
        embedding_dim=dim,
        param_init={"weight": partial(nn.init.normal_, std=0.02)},
        sharding_config=replicated_state_sharding_config("weight"),
    )
    return vision, image_embeddings


# The released drafter's draft positions per block (HF dspark_block_size).
_DSPARK_BLOCK_SIZE = 5


def _dspark_layers(template, *, dim, vocab_size, seq_len, released, enable_ep):
    """Three sliding-window blocks with their own experts, like ``template``.

    Each block deep-copies the template's sub-configs, so freezing the backbone
    never shares a config with the trainable drafter.
    """
    num_experts, top_k = (128, 3) if released else (4, 2)
    markov_rank = 256 if released else 32
    norm_eps = template.attention_norm.eps
    blocks = []
    for index in range(3):
        base = copy.deepcopy(template)
        attention = base.attention
        attention.rope.max_context_length = seq_len + _DSPARK_BLOCK_SIZE
        attention.inner_attention.window_size = 0
        attention.inner_attention.index_topk = 0
        router = replace(
            base.feed_forward.router,
            num_experts=num_experts,
            top_k=top_k,
            gate=replace(base.feed_forward.router.gate, out_features=num_experts),
        )
        experts = make_routed_experts_config(
            dim=dim,
            hidden_dim=base.feed_forward.routed_experts.w2.in_features,
            num_experts=num_experts,
            top_k=top_k,
            param_init={
                "w1_EFD": _LINEAR_INIT["weight"],
                "w3_EFD": _LINEAR_INIT["weight"],
                "w2_EDF": _LINEAR_INIT["weight"],
            },
            enable_ep=enable_ep,
        )
        experts.activation_fn = base.feed_forward.routed_experts.activation_fn
        last = index == 2
        blocks.append(
            DSparkBlock.Config(
                attention=DSparkAttention.Config(
                    **{
                        field.name: getattr(attention, field.name)
                        for field in fields(attention)
                        if field.init
                    },
                ),
                attention_norm=base.attention_norm,
                ffn_norm=base.ffn_norm,
                feed_forward=replace(
                    base.feed_forward,
                    num_experts=num_experts,
                    router=router,
                    routed_experts=experts,
                ),
                hc_attn=base.hc_attn,
                hc_ffn=base.hc_ffn,
                hc_post=base.hc_post,
                main_proj=_replicated_linear(3 * dim, dim) if index == 0 else None,
                main_norm=_norm_config(dim, norm_eps) if index == 0 else None,
                norm=_norm_config(dim, norm_eps) if last else None,
                markov_head=MarkovHead.Config(
                    embed=VocabParallelEmbedding.Config(
                        num_embeddings=vocab_size,
                        embedding_dim=markov_rank,
                        param_init={"weight": partial(nn.init.normal_, std=0.02)},
                        sharding_config=replicated_state_sharding_config("weight"),
                    ),
                    head=_replicated_linear(markov_rank, vocab_size),
                )
                if last
                else None,
                # The released checkpoint stores this projection in BF16; the
                # confidence logits are computed in FP32.
                confidence_head=ConfidenceHead.Config(
                    proj=_replicated_linear(dim + markov_rank, 1, fp32=True)
                )
                if last
                else None,
            )
        )
    return blocks


def _make_config(
    *,
    seq_len,
    parallelism,
    released,
    tokenizer_path,
    quantize,
    indexer_loss_coeff,
    multimodal,
    dspark,
    attention_backend,
):
    enable_sp = parallelism.enable_sequence_parallel
    enable_ep = parallelism.expert_parallel_degree > 1
    if parallelism.context_parallel_degree > 1:
        raise ValueError(
            "CSA2 shared pools currently require context_parallel_degree=1."
        )
    if parallelism.tensor_parallel_degree > parallelism.expert_parallel_degree:
        raise ValueError(
            "V4.1 requires expert_parallel_degree >= tensor_parallel_degree."
        )
    dim, vocab_size = (5120, 129280) if released else (128, 2048)
    num_layers, num_encoder_layers = (40, 20) if released else (12, 8)
    num_heads, head_dim, rope_dim = (64, 512, 64) if released else (8, 64, 16)
    q_rank, o_rank, num_groups = (1280, 1024, 8) if released else (64, 32, 2)
    index_heads, index_dim, index_topk = (32, 128, 512) if released else (4, 32, 4)
    window, num_experts, top_k, inter_dim = (
        (128, 384, 6, 2304) if released else (8, 8, 2, 128)
    )
    ratios = (
        (0, 0)
        + (2,) * (num_encoder_layers - 2)
        + (1,) * (num_layers - num_encoder_layers)
    )
    kv_sources = (2, 8, 14, 20) if released else (2, 5, 8)
    index_sources = (2, 8, 14, 20, 24, 28, 32, 36) if released else (2, 5, 8, 10)
    candidate_source = num_encoder_layers
    engram_layers = (1, 14) if released else (1, 5)
    engram_heads, engram_dim, bucket_size = (
        (8, 256, 16000000) if released else (2, 32, 128)
    )
    hc_mult, norm_eps = 4, 1e-20
    if (
        num_heads % parallelism.tensor_parallel_degree
        or num_groups % parallelism.tensor_parallel_degree
    ):
        raise ValueError(
            "Tensor parallel degree must divide attention heads and output groups."
        )
    primes = hash_primes(
        num_layers=len(engram_layers),
        max_ngram_size=4,
        num_heads=engram_heads,
        bucket_size=bucket_size,
    )
    if tokenizer_path is not None:
        from transformers import AutoTokenizer

        token_map, compressed_vocab = compressed_token_map(
            AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        )
        if len(token_map) != vocab_size or (released and compressed_vocab != 99092):
            raise ValueError(
                "Tokenizer does not match the V4.1 Flash Engram vocabulary."
            )
    else:
        token_map, compressed_vocab = (
            ((), 99092) if released else (tuple(range(vocab_size)), vocab_size)
        )
    hash_config = EngramHash.Config(
        layer_ids=engram_layers,
        primes=primes,
        max_ngram_size=4,
        compressed_vocab_size=compressed_vocab,
        pad_id=2,
        token_map=token_map,
    )
    replicated = dense_activation_placement(tp=spmd.R, cp=spmd.S(0))
    layers = []
    for layer_id, ratio in enumerate(ratios):
        rope = ComplexRoPE.Config(
            dim=rope_dim,
            max_context_length=seq_len,
            theta=160000.0 if ratio else 10000.0,
            scaling=(
                YaRNScalingConfig(
                    factor=16.0, beta_fast=32.0, beta_slow=1.0, original_seq_len=65536
                )
                if ratio
                else None
            ),
            sharding_config=rope_cache_sharding_config(),
        )
        compressor = None
        if layer_id in kv_sources:
            compressor = Compressor.Config(
                ratio=ratio,
                # Ratio-two pooling projections are stored and computed in FP32.
                wkv=_replicated_linear(dim, head_dim, fp32=ratio == 2),
                wgate=(
                    _replicated_linear(dim, head_dim, fp32=True) if ratio == 2 else None
                ),
                norm=_norm_config(head_dim, norm_eps),
                sharding_config=compressor_sharding_config(),
            )
        indexer = None
        if layer_id in index_sources:
            indexer = Indexer.Config(
                impl=attention_backend,
                num_heads=index_heads,
                head_dim=index_dim,
                rope_head_dim=rope_dim,
                ratio=ratio,
                topk=index_topk,
                wq_b=_replicated_linear(q_rank, index_heads * index_dim),
                weights_proj=_replicated_linear(dim, index_heads),
                wk=_replicated_linear(head_dim, index_dim)
                if layer_id in kv_sources
                else None,
                k_norm=_norm_config(index_dim, norm_eps)
                if layer_id in kv_sources
                else None,
                rope=replace(rope),
                candidate_source=layer_id == candidate_source,
                uses_candidates=layer_id > candidate_source,
                num_candidate_blocks=2048 if released else 4,
                candidate_block_size=8 if released else 2,
                quantize=quantize,
                sharding_config=indexer_sharding_config(),
            )
        inner = CSA2InnerAttention.Config(
            impl=attention_backend,
            window_size=window,
            compress_ratio=ratio or 1,
            softmax_scale=head_dim**-0.5,
            index_topk=index_topk,
            aux_loss=SparseIndexerLoss.Config(
                coeff=indexer_loss_coeff,
                reduce_mesh="loss",
                softmax_scale=head_dim**-0.5,
                num_heads=num_heads,
                compress_ratio=ratio,
            )
            # DSpark training freezes the backbone, so its indexer gets no
            # gradient.
            if ratio and indexer_loss_coeff and not dspark else None,
            sharding_config=csa2_inner_sharding_config(),
        )
        attention = DeepSeekV41Attention.Config(
            n_heads=num_heads,
            head_dim=head_dim,
            rope_head_dim=rope_dim,
            num_groups=num_groups,
            o_lora_rank=o_rank,
            ratio=ratio,
            rope=rope,
            inner_attention=inner,
            wq_a=_replicated_linear(dim, q_rank),
            q_norm=_norm_config(q_rank, norm_eps),
            wq_b=Linear.Config(
                in_features=q_rank,
                out_features=num_heads * head_dim,
                bias=False,
                param_init=_LINEAR_INIT,
                sharding_config=colwise_sharding_config(input_layout=replicated),
            ),
            wkv=_replicated_linear(dim, head_dim),
            kv_norm=_norm_config(head_dim, norm_eps),
            wo_a=Linear.Config(
                in_features=num_heads * head_dim // num_groups,
                out_features=num_groups * o_rank,
                bias=False,
                param_init=_LINEAR_INIT,
                sharding_config=wo_a_sharding_config(),
            ),
            wo_b=RowParallelLinear.Config(
                in_features=num_groups * o_rank,
                out_features=dim,
                bias=False,
                param_init=_LINEAR_INIT,
                sharding_config=rowwise_sharding_config(
                    output_layout=residual_activation_placement(enable_sp=enable_sp)
                ),
            ),
            attn_sink=Linear.Config(
                in_features=1,
                out_features=num_heads,
                bias=False,
                param_init={"weight": nn.init.zeros_},
                preserve_dtype_params=("weight",),
                sharding_config=attn_sink_sharding_config(),
            ),
            compressor=compressor,
            indexer=indexer,
            quantize=quantize,
            sharding_config=shared_attention_sharding_config(enable_sp=enable_sp),
        )
        router = ModalityRouter.Config(
            num_experts=num_experts,
            top_k=top_k,
            gate=HiMidLoLinear.Config(
                in_features=dim,
                out_features=num_experts,
                bias=False,
                backward_mode="hi_mid_lo",
                param_init=_LINEAR_INIT,
                preserve_dtype_params=("weight",),
                sharding_config=router_gate_sharding_config(),
            ),
            score_func=SqrtSoftplus.Config(),
            route_norm=True,
            route_scale=1.5,
            sharding_config=modality_router_sharding_config(),
        )
        expert_init: dict[str, Callable] = {
            "w1_EFD": _LINEAR_INIT["weight"],
            "w3_EFD": _LINEAR_INIT["weight"],
            "w2_EDF": _LINEAR_INIT["weight"],
        }
        experts = make_routed_experts_config(
            dim=dim,
            hidden_dim=inter_dim,
            num_experts=num_experts,
            top_k=top_k,
            param_init=expert_init,
            enable_ep=enable_ep,
        )
        experts.activation_fn = Float32LimitedSwiGLU.Config(limit=10.0)
        shared = make_shared_expert_ffn_config(
            dim=dim,
            hidden_dim=inter_dim,
            w13_param_init=_LINEAR_INIT,
            w2_param_init=_LINEAR_INIT,
            enable_sp=enable_sp,
        )
        shared.activation_fn = Float32LimitedSwiGLU.Config(limit=10.0)
        moe = ModalityMoE.Config(
            num_experts=num_experts,
            router=router,
            routed_experts=experts,
            shared_experts=shared,
            load_balance_coeff=1e-3,
            sharding_config=modality_moe_sharding_config(enable_sp=enable_sp),
        )
        hc = HcCoefficients.Config(
            dim=dim,
            hc_mult=hc_mult,
            sinkhorn_iters=20,
            eps=1e-6,
            norm_eps=norm_eps,
            param_init=_HC_INIT,
            sharding_config=hc_coefficients_sharding_config(enable_sp=enable_sp),
        )
        engram = None
        if layer_id in engram_layers:
            layout = primes[engram_layers.index(layer_id)]
            rows = sum(sum(order) for order in layout)
            engram = Engram.Config(
                dim=dim,
                hc_mult=hc_mult,
                norm_eps=norm_eps,
                num_hash_rows=rows,
                embed=RowShardedEmbedding.Config(
                    num_embeddings=-(-rows // _ENGRAM_ROW_ALIGNMENT)
                    * _ENGRAM_ROW_ALIGNMENT,
                    embedding_dim=engram_dim,
                    param_init={"weight": partial(nn.init.normal_, std=0.02)},
                    sharding_config=row_sharded_embedding_sharding_config(),
                ),
                wkv=replace(
                    _replicated_linear(
                        3 * engram_heads * engram_dim, (hc_mult + 1) * dim
                    ),
                    sharding_config=residual_state_sharding_config(
                        "weight", enable_sp=enable_sp
                    ),
                ),
                quantize=quantize,
                param_init={"q_weight": nn.init.ones_, "k_weight": nn.init.ones_},
                sharding_config=residual_state_sharding_config(
                    "q_weight", "k_weight", enable_sp=enable_sp
                ),
            )
        layers.append(
            DeepSeekV41TransformerBlock.Config(
                attention=attention,
                attention_norm=_norm_config(
                    dim, norm_eps, sharding=norm_sharding_config(enable_sp=enable_sp)
                ),
                ffn_norm=_norm_config(
                    dim, norm_eps, sharding=norm_sharding_config(enable_sp=enable_sp)
                ),
                feed_forward=moe,
                hc_attn=hc,
                hc_ffn=replace(hc),
                hc_post=HcPost.Config(
                    sharding_config=hc_post_sharding_config(enable_sp=enable_sp)
                ),
                engram=engram,
            )
        )
    model_config_cls = DeepSeekV41Model.Config
    extra_fields: dict[str, Any] = {}
    if dspark:
        if parallelism.tensor_parallel_degree > 1:
            raise ValueError("DSpark does not support tensor parallelism yet.")
        if parallelism.pipeline_parallel_degree > 1:
            # The drafter reads the last three blocks' inputs, which the
            # pipeline stages do not carry.
            raise ValueError("DSpark does not support pipeline parallelism yet.")
        extra_fields |= dict(
            mtp_layers=_dspark_layers(
                layers[0],
                dim=dim,
                vocab_size=vocab_size,
                seq_len=seq_len,
                released=released,
                enable_ep=enable_ep,
            ),
            # The released drafter reads the inputs of the last three layers.
            dspark_target_layer_ids=tuple(range(num_layers - 3, num_layers)),
            dspark_noise_token_id=128799 if released else vocab_size - 1,
            dspark_block_size=_DSPARK_BLOCK_SIZE,
            dspark_window=window,
        )
    if multimodal and parallelism.pipeline_parallel_degree > 1:
        raise ValueError(
            "DeepSeek V4.1 pipeline parallelism supports the text model only."
        )
    if multimodal:
        model_config_cls = DeepSeekV41MultimodalModel.Config
        vision, image_embeddings = _vision_configs(
            dim=dim, released=released, attention_backend=attention_backend
        )
        extra_fields |= {"vision": vision, "image_embeddings": image_embeddings}
    return model_config_cls(
        dim=dim,
        vocab_size=vocab_size,
        max_context_length=seq_len,
        layers=layers,
        hc_mult=hc_mult,
        num_encoder_layers=num_encoder_layers,
        compress_ratios=ratios,
        kv_source_layers=kv_sources,
        index_source_layers=index_sources,
        engram_layer_ids=engram_layers,
        engram_hash=hash_config,
        **extra_fields,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init={"weight": partial(nn.init.normal_, std=1.0)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=_norm_config(
            dim,
            norm_eps,
            sharding=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=lm_head_sharding_config(),
        ),
    )


def _debugmodel(**kwargs):
    return _make_config(released=False, **kwargs)


def _deepseek_v4_1_flash(**kwargs):
    return _make_config(released=True, **kwargs)


MODEL_FLAVORS = {
    "debugmodel": (partial(_debugmodel, multimodal=False, dspark=False), 16384),
    "debugmodel_mm": (partial(_debugmodel, multimodal=True, dspark=False), 16384),
    # The text backbone plus the DSpark drafter, for drafter training.
    "debugmodel_dspark": (
        partial(_debugmodel, multimodal=False, dspark=True),
        16384,
    ),
    # The released decoder without the ViT, for text-only training.
    "deepseek_v4_1_flash": (
        partial(_deepseek_v4_1_flash, multimodal=False, dspark=False),
        1048576,
    ),
    "deepseek_v4_1_flash_mm": (
        partial(_deepseek_v4_1_flash, multimodal=True, dspark=False),
        1048576,
    ),
    "deepseek_v4_1_flash_dspark": (
        partial(_deepseek_v4_1_flash, multimodal=False, dspark=True),
        1048576,
    ),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    tokenizer_path: str | None = None,
    quantize: bool = True,
    indexer_loss_coeff: float = 0.01,
    attention_backend: Literal["fused", "reference"] = "fused",
):
    if flavor not in MODEL_FLAVORS:
        raise ValueError(
            f"Unknown deepseek_v4_1 flavor {flavor}; available: {list(MODEL_FLAVORS)}"
        )
    factory, max_context_length = MODEL_FLAVORS[flavor]
    context_length = max_context_length if seq_len is None else seq_len
    if not 0 < context_length <= max_context_length:
        raise ValueError(f"seq_len must be in [1, {max_context_length}].")
    if indexer_loss_coeff < 0:
        raise ValueError("indexer_loss_coeff must be nonnegative.")
    config = factory(
        seq_len=context_length,
        parallelism=parallelism,
        tokenizer_path=tokenizer_path,
        quantize=quantize,
        indexer_loss_coeff=indexer_loss_coeff,
        attention_backend=attention_backend,
    )
    return config
