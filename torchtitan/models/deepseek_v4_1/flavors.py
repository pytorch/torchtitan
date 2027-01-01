# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The released Flash architecture and a feature-preserving debug architecture."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import spmd_types as spmd
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ComplexRoPE,
    HiMidLoLinear,
    Linear,
    RMSNorm,
    RowParallelLinear,
    SqrtSoftplus,
    VocabParallelEmbedding,
)
from torchtitan.models.common.attention.sparse_indexer import SparseIndexerLoss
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
from torchtitan.models.common.moe import TokenChoiceTopKRouter
from torchtitan.models.common.moe.sharding import (
    router_gate_sharding_config,
    router_sharding_config,
)
from torchtitan.models.common.rope import YaRNScalingConfig
from torchtitan.models.common.row_sharded_embedding import (
    row_sharded_embedding_sharding_config,
    RowShardedEmbedding,
)
from torchtitan.models.deepseek_v4.mhc import HcPost, HcPre
from torchtitan.models.deepseek_v4.sharding import (
    attn_sink_sharding_config,
    hc_post_sharding_config,
    hc_pre_sharding_config,
    wo_a_sharding_config,
)

from .attention import (
    CandidateIndexer,
    CandidateSourceIndexer,
    Compressor,
    CSA2InnerAttention,
    DeepSeekV41Attention,
    Indexer,
    InnerIndexer,
)
from .engram import compressed_token_map, Engram, EngramGate, EngramHash, hash_primes
from .model import DeepSeekV41Model, DeepSeekV41TransformerBlock
from .moe import Float32LimitedSwiGLU, ModalityMoE
from .sharding import (
    compressor_sharding_config,
    csa2_inner_sharding_config,
    indexer_sharding_config,
    modality_moe_sharding_config,
    shared_attention_sharding_config,
)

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


@dataclass(kw_only=True, frozen=True)
class _Shape:
    """Sizes and layout of a flavor; the defaults are the released Flash model."""

    max_context_length: int = 1048576
    dim: int = 5120
    vocab_size: int = 129280
    num_layers: int = 40
    # Blocks [0, num_encoder_layers) compress two tokens per pool entry; the
    # rest keep one entry per token.
    num_encoder_layers: int = 20
    num_heads: int = 64
    head_dim: int = 512
    rope_dim: int = 64
    q_rank: int = 1280
    o_rank: int = 1024
    num_groups: int = 8
    index_heads: int = 32
    index_dim: int = 128
    index_topk: int = 512
    window: int = 128
    num_experts: int = 384
    top_k: int = 6
    inter_dim: int = 2304
    kv_sources: tuple[int, ...] = (2, 8, 14, 20)
    index_sources: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    num_candidate_blocks: int = 2048
    candidate_block_size: int = 8
    engram_layers: tuple[int, ...] = (1, 14)
    engram_heads: int = 8
    engram_dim: int = 256
    bucket_size: int = 16000000
    # Engram's compressed tokenizer vocabulary; None maps each token to itself.
    compressed_vocab_size: int | None = 99092


_DEBUG = _Shape(
    max_context_length=16384,
    dim=128,
    vocab_size=2048,
    num_layers=12,
    num_encoder_layers=8,
    num_heads=8,
    head_dim=64,
    rope_dim=16,
    q_rank=64,
    o_rank=32,
    num_groups=2,
    index_heads=4,
    index_dim=32,
    index_topk=4,
    window=8,
    num_experts=8,
    top_k=2,
    inter_dim=128,
    kv_sources=(2, 5, 8),
    index_sources=(2, 5, 8, 10),
    num_candidate_blocks=4,
    candidate_block_size=2,
    engram_layers=(1, 5),
    engram_heads=2,
    engram_dim=32,
    bucket_size=128,
    compressed_vocab_size=None,
)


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
        sharding_config=sharding or replicated_state_sharding_config("weight"),
    )


def _make_config(
    shape: _Shape,
    *,
    seq_len,
    parallelism,
    tokenizer_path,
    post_training_qat,
    candidate_restriction,
    indexer_loss_coeff,
):
    if (
        parallelism.tensor_parallel_degree > 1
        or parallelism.pipeline_parallel_degree > 1
    ):
        raise ValueError("V4.1 currently supports FSDP and EP with TP=PP=1.")
    enable_sp = parallelism.enable_sequence_parallel
    enable_ep = parallelism.expert_parallel_degree > 1
    if parallelism.context_parallel_degree > 1:
        raise ValueError(
            "CSA2 shared pools currently require context_parallel_degree=1."
        )
    ratios = (
        (0, 0)
        + (2,) * (shape.num_encoder_layers - 2)
        + (1,) * (shape.num_layers - shape.num_encoder_layers)
    )
    candidate_source = shape.num_encoder_layers
    hc_mult, norm_eps = 4, 1e-20
    primes = hash_primes(
        num_layers=len(shape.engram_layers),
        max_ngram_size=4,
        num_heads=shape.engram_heads,
        bucket_size=shape.bucket_size,
    )
    if tokenizer_path is not None:
        from transformers import AutoTokenizer

        token_map, compressed_vocab = compressed_token_map(
            AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        )
        if len(token_map) != shape.vocab_size or (
            shape.compressed_vocab_size is not None
            and compressed_vocab != shape.compressed_vocab_size
        ):
            raise ValueError(
                "Tokenizer does not match the V4.1 Flash Engram vocabulary."
            )
    else:
        token_map, compressed_vocab = (
            (tuple(range(shape.vocab_size)), shape.vocab_size)
            if shape.compressed_vocab_size is None
            else ((), shape.compressed_vocab_size)
        )
    hash_config = EngramHash.Config(
        layer_ids=shape.engram_layers,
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
            dim=shape.rope_dim,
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
        if layer_id in shape.kv_sources:
            compressor = Compressor.Config(
                ratio=ratio,
                # Ratio-two pooling projections are stored and computed in FP32.
                wkv=_replicated_linear(shape.dim, shape.head_dim, fp32=ratio == 2),
                wgate=(
                    _replicated_linear(shape.dim, shape.head_dim, fp32=True)
                    if ratio == 2
                    else None
                ),
                norm=_norm_config(shape.head_dim, norm_eps),
                sharding_config=compressor_sharding_config(),
            )
        indexer = None
        if layer_id in shape.index_sources:
            if not candidate_restriction or layer_id < candidate_source:
                inner_indexer = InnerIndexer.Config(ratio=ratio, topk=shape.index_topk)
            else:
                candidate_cls = (
                    CandidateSourceIndexer
                    if layer_id == candidate_source
                    else CandidateIndexer
                )
                inner_indexer = candidate_cls.Config(
                    ratio=ratio,
                    topk=shape.index_topk,
                    num_candidate_blocks=shape.num_candidate_blocks,
                    candidate_block_size=shape.candidate_block_size,
                )
            indexer = Indexer.Config(
                num_heads=shape.index_heads,
                head_dim=shape.index_dim,
                rope_head_dim=shape.rope_dim,
                wq_b=_replicated_linear(
                    shape.q_rank, shape.index_heads * shape.index_dim
                ),
                weights_proj=_replicated_linear(shape.dim, shape.index_heads),
                wk=_replicated_linear(shape.head_dim, shape.index_dim)
                if layer_id in shape.kv_sources
                else None,
                k_norm=_norm_config(shape.index_dim, norm_eps)
                if layer_id in shape.kv_sources
                else None,
                rope=replace(rope),
                inner_indexer=inner_indexer,
                sharding_config=indexer_sharding_config(),
            )
        inner = CSA2InnerAttention.Config(
            window_size=shape.window,
            compress_ratio=ratio,
            softmax_scale=shape.head_dim**-0.5,
            index_topk=shape.index_topk,
            aux_loss=SparseIndexerLoss.Config(
                coeff=indexer_loss_coeff,
                reduce_mesh="loss",
                softmax_scale=shape.head_dim**-0.5,
                num_heads=shape.num_heads,
            )
            if ratio and indexer_loss_coeff
            else None,
            sharding_config=csa2_inner_sharding_config(),
        )
        attention = DeepSeekV41Attention.Config(
            n_heads=shape.num_heads,
            head_dim=shape.head_dim,
            rope_head_dim=shape.rope_dim,
            num_groups=shape.num_groups,
            o_lora_rank=shape.o_rank,
            rope=rope,
            inner_attention=inner,
            wq_a=_replicated_linear(shape.dim, shape.q_rank),
            q_norm=_norm_config(shape.q_rank, norm_eps),
            wq_b=Linear.Config(
                in_features=shape.q_rank,
                out_features=shape.num_heads * shape.head_dim,
                bias=False,
                param_init=_LINEAR_INIT,
                sharding_config=colwise_sharding_config(input_layout=replicated),
            ),
            wkv=_replicated_linear(shape.dim, shape.head_dim),
            kv_norm=_norm_config(shape.head_dim, norm_eps),
            wo_a=Linear.Config(
                in_features=shape.num_heads * shape.head_dim // shape.num_groups,
                out_features=shape.num_groups * shape.o_rank,
                bias=False,
                param_init=_LINEAR_INIT,
                sharding_config=wo_a_sharding_config(),
            ),
            wo_b=RowParallelLinear.Config(
                in_features=shape.num_groups * shape.o_rank,
                out_features=shape.dim,
                bias=False,
                param_init=_LINEAR_INIT,
                sharding_config=rowwise_sharding_config(
                    output_layout=residual_activation_placement(enable_sp=enable_sp)
                ),
            ),
            attn_sink=Linear.Config(
                in_features=1,
                out_features=shape.num_heads,
                bias=False,
                param_init={"weight": nn.init.zeros_},
                preserve_dtype_params=("weight",),
                sharding_config=attn_sink_sharding_config(),
            ),
            compressor=compressor,
            indexer=indexer,
            post_training_qat=post_training_qat,
            sharding_config=shared_attention_sharding_config(enable_sp=enable_sp),
        )
        router = TokenChoiceTopKRouter.Config(
            num_experts=shape.num_experts,
            top_k=shape.top_k,
            gate=HiMidLoLinear.Config(
                in_features=shape.dim,
                out_features=shape.num_experts,
                bias=False,
                backward_mode="hi_mid_lo",
                param_init=_LINEAR_INIT,
                preserve_dtype_params=("weight",),
                sharding_config=router_gate_sharding_config(),
            ),
            score_func=SqrtSoftplus.Config(),
            route_norm=True,
            route_scale=1.5,
            sharding_config=router_sharding_config(),
        )
        expert_init: dict[str, Callable] = {
            "w1_EFD": _LINEAR_INIT["weight"],
            "w3_EFD": _LINEAR_INIT["weight"],
            "w2_EDF": _LINEAR_INIT["weight"],
        }
        experts = make_routed_experts_config(
            dim=shape.dim,
            hidden_dim=shape.inter_dim,
            num_experts=shape.num_experts,
            top_k=shape.top_k,
            param_init=expert_init,
            enable_ep=enable_ep,
        )
        experts.activation_fn = Float32LimitedSwiGLU.Config(limit=10.0)
        shared = make_shared_expert_ffn_config(
            dim=shape.dim,
            hidden_dim=shape.inter_dim,
            w13_param_init=_LINEAR_INIT,
            w2_param_init=_LINEAR_INIT,
            enable_sp=enable_sp,
        )
        shared.activation_fn = Float32LimitedSwiGLU.Config(limit=10.0)
        moe = ModalityMoE.Config(
            num_experts=shape.num_experts,
            router=router,
            routed_experts=experts,
            shared_experts=shared,
            load_balance_coeff=1e-3,
            sharding_config=modality_moe_sharding_config(enable_sp=enable_sp),
        )
        hc = HcPre.Config(
            dim=shape.dim,
            hc_mult=hc_mult,
            sinkhorn_iters=20,
            eps=1e-6,
            norm_eps=norm_eps,
            param_init=_HC_INIT,
            sharding_config=hc_pre_sharding_config(enable_sp=enable_sp),
        )
        engram = None
        if layer_id in shape.engram_layers:
            layout = primes[shape.engram_layers.index(layer_id)]
            rows = sum(sum(order) for order in layout)
            engram = Engram.Config(
                dim=shape.dim,
                hc_mult=hc_mult,
                num_hash_rows=rows,
                embed=RowShardedEmbedding.Config(
                    num_embeddings=-(-rows // _ENGRAM_ROW_ALIGNMENT)
                    * _ENGRAM_ROW_ALIGNMENT,
                    embedding_dim=shape.engram_dim,
                    param_init={"weight": partial(nn.init.normal_, std=0.02)},
                    sharding_config=row_sharded_embedding_sharding_config(),
                ),
                wkv=_replicated_linear(
                    3 * shape.engram_heads * shape.engram_dim, (hc_mult + 1) * shape.dim
                ),
                gate=EngramGate.Config(
                    dim=shape.dim,
                    hc_mult=hc_mult,
                    norm_eps=norm_eps,
                    param_init={"q_weight": nn.init.ones_, "k_weight": nn.init.ones_},
                    sharding_config=replicated_state_sharding_config(
                        "q_weight", "k_weight"
                    ),
                ),
            )
        layers.append(
            DeepSeekV41TransformerBlock.Config(
                attention=attention,
                attention_norm=_norm_config(
                    shape.dim,
                    norm_eps,
                    sharding=norm_sharding_config(enable_sp=enable_sp),
                ),
                ffn_norm=_norm_config(
                    shape.dim,
                    norm_eps,
                    sharding=norm_sharding_config(enable_sp=enable_sp),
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
    return DeepSeekV41Model.Config(
        dim=shape.dim,
        vocab_size=shape.vocab_size,
        max_context_length=seq_len,
        layers=layers,
        hc_mult=hc_mult,
        engram_hash=hash_config,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=shape.vocab_size,
            embedding_dim=shape.dim,
            param_init={"weight": partial(nn.init.normal_, std=1.0)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=_norm_config(
            shape.dim,
            norm_eps,
            sharding=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=shape.dim,
            out_features=shape.vocab_size,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=lm_head_sharding_config(),
        ),
    )


MODEL_FLAVORS = {
    "debugmodel": _DEBUG,
    "deepseek_v4_1_flash": _Shape(),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    tokenizer_path: str | None = None,
    post_training_qat: bool = False,
    candidate_restriction: bool = False,
    indexer_loss_coeff: float = 0.01,
):
    if flavor not in MODEL_FLAVORS:
        raise ValueError(
            f"Unknown deepseek_v4_1 flavor {flavor}; available: {list(MODEL_FLAVORS)}"
        )
    shape = MODEL_FLAVORS[flavor]
    context_length = shape.max_context_length if seq_len is None else seq_len
    if not 0 < context_length <= shape.max_context_length:
        raise ValueError(f"seq_len must be in [1, {shape.max_context_length}].")
    if indexer_loss_coeff < 0:
        raise ValueError("indexer_loss_coeff must be nonnegative.")
    config = _make_config(
        shape,
        seq_len=context_length,
        parallelism=parallelism,
        tokenizer_path=tokenizer_path,
        post_training_qat=post_training_qat,
        candidate_restriction=candidate_restriction,
        indexer_loss_coeff=indexer_loss_coeff,
    )
    return config
