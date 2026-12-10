# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pretraining throughput benchmarks matched to published reference configurations.

Each recipe copies the GPU count, model, batch shape and training settings of one
published reference and lists what it does not copy. Compare tokens/sec/GPU:
frameworks count FLOPs differently. Launch with:

    MODULE=torchtitan_recipes.perf_benchmark.pretrain \\
    CONFIG=deepseek_v3_671b_mlperf_256gpu ./run_train.sh

Recipes:

    recipe                                reference                 GPUs
    deepseek_v3_671b_mlperf_256gpu        MLPerf v6.1 deepseekv3    256 GB300
    qwen3_5_397b_a17b_mxfp8_4k_128gpu     Megatron-LM #8427         128 GB300
    qwen3_5_397b_a17b_mxfp8_64k_128gpu    Megatron-LM #8427         128 GB300
"""

from dataclasses import replace
from typing import cast

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    ContextParallelTransform,
    convert_config_type,
    ModelConfigTransform,
    MXFP8LinearTransform,
    transform_model_config_,
)
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    BlockRematOverride,
)
from torchtitan.distributed.context_parallel import HeadTailCPLoadBalancer
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models import deepseek_v3, qwen3_5
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVVarlenInnerAttention,
)
from torchtitan.models.common.attention.cp_gdn import ContextParallelInnerGDN
from torchtitan.models.common.attention.gdn import InnerGDN
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.moe import (
    MoE,
    RoundRobinTokenChoiceTopKRouter,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.mtp import MTPLossWrapper
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import FixedLengthDocumentsConfig
from torchtitan_recipes.dist_moe import require_dist_moe


def deepseek_v3_671b_mlperf_256gpu() -> Trainer.Config:
    """MLPerf ``deepseekv3`` reference on 256 GB300: GBS 15360 x 4K tokens, BF16, one MTP layer.

    Reference: MLPerf Training v6.1 ``llm_moe_pretraining/nemo``
    (https://github.com/mlcommons/training/tree/master/llm_moe_pretraining/nemo):
    ``config_GB300_64x4x240xtp1pp4cp1.sh`` (GBS 15360, the smallest the benchmark
    allows), ``pretrain_deepseek_v3_671b.py`` and ``run_deepseek_v3_671b.sh``,
    on Megatron-Bridge v0.3.0's ``deepseek_v3_pretrain_config()``. ``hf_assets_path``
    must hold the reference's two inputs: the MLCommons warmed DeepSeek-V3 HF
    checkpoint and the Llama 3.1 8B tokenizer files (torchtitan reads both from
    that one directory).

    Copied from the reference (reference key -> this recipe):

        NNODES 64 x GPUS_PER_NODE 4                256 GPUs
        DeepSeek-V3, mtp_num_layers 1,             deepseek_v3 "671B", one MTP layer,
          mtp_loss_scaling_factor 0.1                MTP loss scale 0.1
        GBS 15360, MBS 1, sequence_length 4096     15360 x 4096 tokens per step, one
                                                     4096-token row per microbatch
        EP 64, TP 1, CP 1, ETP 1                   EP 64, TP 1, CP 1
        moe_token_dispatcher_type alltoall,        all-to-all token dispatcher and
          moe_grouped_gemm True                      grouped GEMM (the defaults)
        moe_router_force_load_balancing False,     learned routing from the checkpoint,
          moe_aux_loss_coeff 0.01                    aux loss coeff 0.01 (per microbatch,
                                                     which MBS 1 makes per sequence)
        bf16, main params fp32, main grads bf16,   fp32 master weights, bf16 compute
          Adam moments bf16,                         and gradient reduction, bf16 Adam
          grad_reduce_in_fp32 False                  moments
        distributed optimizer, overlap_grad_reduce gradients accumulate unsharded and
          (one reduce-scatter per step)              are reduced once per step
        adam, MAX_LR 2.3238e-5, betas              AdamW, lr 2.3238e-5, betas
          (0.9, 0.95), adam_eps 1e-8                 (0.9, 0.95), eps 1e-8
        weight decay 0.033 (end_weight_decay,      weight decay 0.033, none on norms
          constant), none on biases and norms        and biases
        clip_grad 1.0                              max_norm 1.0 (the default)
        WARMUP_STEPS 4, cosine to MIN_LR 1e-8      warmup 4, cosine to 1e-8 over
          over LR_DECAY_STEPS 11996                  11996 steps
        MAX_STEPS 100                              100 steps
        recompute_modules mlp                      dense FFN (layers 0-2) recomputed
        cuda_graph_implementation none             no CUDA graphs
        C4 en 3.0.1, Llama 3.1 8B tokenizer,       C4 en, Llama 3.1 8B tokenizer,
          reset_attention_mask False                 documents joined into 4096-token
                                                     rows that attention spans whole
        checkpoint.load, save None                 HF load only, never save

    Not copied:

    - PP4 x DP64 becomes FSDP256, no PP. torchtitan does not run MTP with PP
      (torchtitan/models/deepseek_v3/MTP.md), so keeping the model's MTP layer
      rules out PP. The reference's distributed optimizer shards only optimizer
      state over its 64 DP ranks, so it needs PP for bf16 weights and gradients;
      FSDP shards weights, gradients and optimizer state over 256 ranks. Each rank
      accumulates 60 microbatches per step instead of PP's 240.
    - recompute_modules moe_act (the routed experts' activation alone) has no
      torchtitan region, so routed experts keep all their saved activations.
    - Warmup: torchtitan's first step runs at 1/4 of the peak LR, the reference's
      at 0 (lr_warmup_init 0.0).
    - Data: the reference reads the Megatron-preprocessed shard c4-train.en_6 in
      its own shuffled order; this recipe tokenizes the HF ``allenai/c4`` ``en``
      train split as it streams. Same corpus and tokenizer, different order.
    - Validation (every step from step 43, on 1024 sequences) is off: this recipe
      measures training throughput.
    """
    seq_len = 4096
    global_batch_size = 15360
    lr = 2.3238e-5
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=256,
        expert_parallel_degree=64,
        storage_sharding=FullyShardConfig(defer_gradient_reduction=True),
    )
    model = deepseek_v3.build_model_config(
        "671B", seq_len=seq_len, parallelism=parallelism, num_mtp_layers=1
    )
    for _, moe, _, _ in model.traverse(MoE.Config):
        assert moe.router.aux_loss is not None
        moe.router.aux_loss = replace(moe.router.aux_loss, coeff=0.01)
    adamw = AdamW.Config(
        pattern=r".*",
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.033,
        moment_dtype="bfloat16",
    )
    return Trainer.Config(
        model=model,
        hf_assets_path="./assets/hf/DeepSeek-V3-MLPerf",
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(
                dataset=FixedLengthDocumentsConfig(dataset=DATASETS["c4"])
            ),
            max_num_documents=1,
            num_mtp_layers=1,
        ),
        loss=MTPLossWrapper.Config(
            mtp_scale=0.1,
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model)
            ),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    replace(
                        adamw,
                        pattern=r"(?:^|\.)(?:[^.]*norm\.weight|bias)$",
                        weight_decay=0.0,
                    ),
                    adamw,
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=4,
                total_steps=11996,
                decay_type="cosine",
                min_lr_factor=1e-8 / lr,
            ),
        ),
        precision=PrecisionConfig(
            dtype="float32", param_dtype="bfloat16", reduce_dtype="bfloat16"
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=seq_len,
            num_tokens_per_train_step=global_batch_size * seq_len,
            steps=100,
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        activation_remat=ActivationRematConfig(
            save_regions=["*"],
            block_overrides=[
                BlockRematOverride(
                    blocks=["layers.0", "layers.1", "layers.2"],
                    recompute_regions=["feed_forward.*"],
                )
            ],
        ),
        checkpointer=CheckpointManager.Config(initial_load_in_hf=True, load_only=True),
        validator=None,
    )


# Megatron's default parameter groups exempt biases and 1-D parameters from weight
# decay. In Qwen3.5 those are the norm weights and GDN's A_log and dt_bias.
_QWEN3_5_NO_WEIGHT_DECAY_PATTERN = r"(?:^|\.)(?:[^.]*norm\.weight|bias|A_log|dt_bias)$"


def _qwen3_5_397b_a17b_mxfp8_128gpu(
    *, seq_len: int, context_parallel_degree: int, num_documents_per_microbatch: int
) -> Trainer.Config:
    """Qwen3.5-397B-A17B on 128 GB300 with the model and batch of Megatron-LM #8427.

    Shared by the 4K and 64K recipes below; the 4K docstring lists the sources.
    No pipeline parallelism: FSDP over all 128 ranks, EP64, MXFP8.
    """
    require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform
    from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime

    num_gpus = 128
    # 16,777,216 tokens per step: the batch of every DeepSeek-V4 row in #8427.
    num_tokens_per_train_step = 4096 * 4096
    lr = 3e-4
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=num_gpus // context_parallel_degree,
        context_parallel_degree=context_parallel_degree,
        context_parallel_load_balancer=(
            HeadTailCPLoadBalancer.Config() if context_parallel_degree > 1 else None
        ),
        expert_parallel_degree=64,
        # Weights stay gathered and gradients stay unsharded across the step's
        # microbatches, so each step all-gathers and reduce-scatters once. On 128
        # GB300 in two NVLink domains, both collectives cross InfiniBand.
        storage_sharding=FullyShardConfig(
            reshard_after_forward="never", defer_gradient_reduction=True
        ),
    )
    model = qwen3_5.build_model_config(
        "397B-A17B", seq_len=seq_len, attn_backend="varlen", parallelism=parallelism
    )
    for _, router, parent, attr in list(model.traverse(TokenChoiceTopKRouter.Config)):
        assert parent is not None and isinstance(attr, str)
        setattr(
            parent, attr, convert_config_type(router, RoundRobinTokenChoiceTopKRouter)
        )
    transforms: list[ModelConfigTransform] = [
        # Megatron's MXFP8 recipe covers every Transformer Engine linear layer:
        # attention and GDN projections, shared and routed experts. The router,
        # the shared-expert gate and the output layer stay BF16.
        MXFP8LinearTransform(
            fqns=["attention.", "shared_experts.w13", "shared_experts.w2"]
        ),
        DistMoeTransform(expert_precision="mxfp8"),
    ]
    if context_parallel_degree > 1:
        transforms.append(
            ContextParallelTransform(
                inner_attention_map={
                    VarlenInnerAttention: AllGatherKVVarlenInnerAttention,
                    InnerGDN: ContextParallelInnerGDN,
                }
            )
        )
    # Trainer.Config checks at construction that accelerator graphs have a
    # graph-safe expert dispatcher, so transform the model first.
    model = cast(qwen3_5.Qwen35Model.Config, transform_model_config_(model, transforms))
    adamw = AdamW.Config(
        pattern=r".*", lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.033
    )
    return Trainer.Config(
        model=model,
        hf_assets_path="./assets/hf/Qwen3.5-397B-A17B",
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(
                dataset=FixedLengthDocumentsConfig(dataset=DATASETS["c4"])
            ),
            max_num_documents=num_documents_per_microbatch,
        ),
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model)
            ),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    replace(
                        adamw,
                        pattern=_QWEN3_5_NO_WEIGHT_DECAY_PATTERN,
                        weight_decay=0.0,
                    ),
                    adamw,
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=10, decay_type="cosine", min_lr_factor=0.1
            ),
        ),
        precision=PrecisionConfig(
            dtype="float32", param_dtype="bfloat16", reduce_dtype="float32"
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=num_documents_per_microbatch
            * seq_len,
            num_tokens_per_train_step=num_tokens_per_train_step,
            steps=50,
        ),
        parallelism=parallelism,
        # Both recipes fit without recompute (peak 210 and 214 GiB of 276.6 GiB
        # in fake-PG runs). Recomputing the attention and GDN cores costs 5% of
        # compute at 4K in those runs.
        activation_remat=None,
        # Round-robin routing balances experts exactly, so the default scratch
        # (balanced routing) holds every route.
        dist_moe_runtime=DistMoeRuntime.Config(),
        checkpointer=None,
        validator=None,
    )


def qwen3_5_397b_a17b_mxfp8_4k_128gpu() -> Trainer.Config:
    """Megatron-LM #8427 Qwen3.5-397B-A17B 4K on 128 GB300: 4096 x 4K tokens, FSDP128/EP64, MXFP8.

    Reference: the "397B 4K" row of the Qwen3.5 table in Megatron-LM's MegaMoE
    roadmap (https://github.com/NVIDIA/Megatron-LM/issues/8427, 2026-12-09):
    native MoE (run 685010) 649.8 TFLOP/sec/GPU with 156.3 GiB peak allocated;
    the MOK megakernel (run 784644, MOK 05d7db7) 751.3 TFLOP/sec/GPU with 164.3
    GiB. With Megatron's FLOP formula (``num_floating_point_operations`` on the
    dev branch, no MTP) this model costs 101.38 GFLOP per 4K-context token, so
    6,409 and 7,410 tokens/sec/GPU. The recipe keeps the row's hardware, model,
    context length and precision but not its parallel layout (see "Layout"). The
    issue publishes no recipe file; settings not in its row come from NVIDIA's
    other Qwen3.5-397B configurations, cited below. The model starts from random
    weights, so ``hf_assets_path`` needs only the Qwen3.5 tokenizer files.

    Copied from #8427 (reference key -> this recipe):

        128 GB300                                  128 GPUs
        397B, MoE H4096/I1024/E512/top-k 10        qwen3_5 "397B-A17B", text only
        4K context                                 4096-token documents
        TP1, EP64, ETP1                            no TP, EP64
        main grad FP32                             fp32 gradient reduction
        MXFP8 (inferred, see below)                MXFP8 attention, GDN and shared-
                                                     expert projections and expert
                                                     GEMMs; router, shared-expert gate
                                                     and lm_head BF16

    #8427 does not state the precision. Its MOK settings for run 784644 (64/64
    communication SMs, minibatch 8192, macrobatch 65536) are its MXFP8 recommendation
    for 4,096 tokens per rank at EP64, and the issue lists comparisons with other
    changes separately.

    Layout: chosen by a roofline search over 128-GB300 layouts, following
    https://anijain2305.github.io/posts/kimi-k3-roofline/ (per-rank compute and
    memory measured in fake-process-group runs, communication modeled). It
    predicts 12.8 s per step for this layout and 15.9 s for #8427's layout run
    in torchtitan:

        PP2, VPP2                                  no PP: FSDP over all 128 ranks,
                                                     EP64 inside each NVLink domain;
                                                     no pipeline bubble
        4,096 tokens per rank per microbatch       two 4096-token documents (8,192
                                                     tokens) per microbatch: 13% less
                                                     compute per step than 4,096
        recompute_modules [core_attn,              no recompute: fits in 210 GiB,
          gdn_norm_out] (Megatron-Bridge 397B        saves 5% of compute
          GB300 MXFP8 recipe)

    Copied from other NVIDIA configurations:

        16,777,216 tokens per step, the batch of   4096 x 4096 tokens per step, 16
          every DeepSeek-V4 row in #8427             microbatches per DP rank
        moe_router_force_load_balancing True       round-robin routing (exact balance)
          (Megatron-Bridge Qwen3.5-VL perf
          recipes, ``_qwen35_vl_common``)
        adam, params_dtype float32, precision-     AdamW, fp32 master weights and
          aware optimizer with fp32 moments,         moments
          mtp_num_layers 0 (MLPerf v6.1
          qwen35_397b_grpo, NeMo-RL f987c05)
        distributed optimizer, overlap_grad_reduce gradients reduced once per step
          (same MLPerf config)
        max_lr 3e-4, min_lr 3e-5, betas            AdamW, lr 3e-4, betas (0.9, 0.95),
          (0.9, 0.95), adam_eps 1e-8, weight         eps 1e-8, weight decay 0.033,
          decay 0.033, clip_grad 1.0 (Bridge         max_norm 1.0 (the default)
          ``qwen35_vl_397b_a17b`` pretrain)
        no weight decay on biases and 1-D          none on norm weights, A_log and
          parameters (Megatron default)              dt_bias
        train_iters 50, lr_warmup_iters 10, decay  50 steps, warmup 10, cosine to
          over 50 (Bridge ``_benchmark_common``)     0.1 x lr
        Transformer Engine fused cross entropy     chunked lm_head + loss
          (Bridge ``_benchmark_common``)
        no checkpoint load or save, no eval        random init, no checkpoint, no
                                                     validation

    Not copied:

    - Expert execution: Megatron's native path runs Transformer Engine grouped
      GEMMs behind a token dispatcher, and MOK fuses dispatch, experts and combine
      in one kernel. Here Dist-MoE runs dispatch, MXFP8 grouped GEMMs and combine;
      it is torchtitan's expert path that replays in accelerator graphs.
    - CUDA graphs: #8427 does not say. Bridge's Qwen3.5 recipes graph attention
      and the router with Transformer Engine; this recipe graphs whole
      microbatches.
    - Routing: Megatron's forced balancing routes by random logits, balanced in
      expectation; round-robin routing is exactly balanced.
    - The reference's distributed optimizer shards only optimizer state over its
      64 DP ranks; FSDP over 128 ranks also shards weights and gradients between
      steps.
    - Warmup: torchtitan's first step runs at 1/10 of the peak LR, Megatron's at 0.
    - Data: C4 tokenized with the Qwen3.5 tokenizer, documents joined into rows
      that attention spans whole. #8427 does not state its data.
    """
    return _qwen3_5_397b_a17b_mxfp8_128gpu(
        seq_len=4096, context_parallel_degree=1, num_documents_per_microbatch=2
    )


def qwen3_5_397b_a17b_mxfp8_64k_128gpu() -> Trainer.Config:
    """Megatron-LM #8427 Qwen3.5-397B-A17B 64K on 128 GB300: 256 x 64K tokens, CP8/FSDP128/EP64, MXFP8.

    Reference: the "397B 64K" row of the Qwen3.5 table in Megatron-LM #8427:
    native MoE (run 687809) 722.5 TFLOP/sec/GPU with 233.9 GiB peak allocated;
    MOK (run 760619, MOK e73a7ad) 780.4 TFLOP/sec/GPU with 219.4 GiB. At 146.68
    GFLOP per 64K-context token (Megatron's formula, no MTP), 4,926 and 5,320
    tokens/sec/GPU. Everything not listed here is as in
    ``qwen3_5_397b_a17b_mxfp8_4k_128gpu``.

    Copied from #8427 (reference key -> this recipe):

        64K, CP8, 8,192 tokens per rank            one 65536-token document per
                                                     microbatch, CP8 (8192 tokens
                                                     per rank)
        MXFP8 (inferred)                           as in the 4K recipe

    The precision is inferred from the issue's other comparison of the same native
    run, 687809 -> 784978: its MOK settings (72/60 SMs, minibatch 8192, macrobatch
    131072) are the MXFP8 recommendation for 8,192 tokens per rank, and the listed
    other changes do not include precision.

    Layout, from the same roofline search as the 4K recipe (20.0 s per step
    predicted for this layout, 24.0 s for #8427's layout run in torchtitan):

        PP2, VPP2                                  no PP: FSDP over CP8 x DP16, 16
                                                     microbatches per DP rank
        recompute (the native run recomputes       no recompute: fits in 214 GiB
          something #8427 does not name; the
          784978 comparison removes it)

    Copied from other sources: 16,777,216 tokens per step (256 documents). For
    context parallelism, Megatron's default ``linear_cp_mode`` for GDN, chunkwise
    state passing, becomes ``ContextParallelInnerGDN``.

    Not copied:

    - Full-attention CP: Megatron's default ``cp_comm_type`` p2p (a ring) has no
      torchtitan counterpart. The 15 attention layers all-gather K/V across CP
      ranks (Megatron's ``all_gather``), with head-tail load balancing like
      Megatron's ring.
    """
    return _qwen3_5_397b_a17b_mxfp8_128gpu(
        seq_len=65536, context_parallel_degree=8, num_documents_per_microbatch=1
    )
