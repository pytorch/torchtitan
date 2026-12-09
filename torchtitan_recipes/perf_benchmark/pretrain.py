# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pretraining throughput benchmarks matched to published reference configurations.

Each recipe copies the GPU count, model, batch shape and training settings of one
published reference and lists what torchtitan cannot copy. Compare tokens/sec/GPU:
frameworks count FLOPs differently. Launch with:

    MODULE=torchtitan_recipes.perf_benchmark.pretrain \\
    CONFIG=deepseek_v3_671b_mlperf_256gpu ./run_train.sh

Recipes:

    recipe                                          reference                  GPUs
    deepseek_v3_671b_mlperf_256gpu                  MLPerf v6.1 deepseekv3     256 GB300
    qwen3_235b_a22b_megatron_bridge_mxfp8_256gpu    Megatron-Bridge 26.10.01   256 GB300
"""

from dataclasses import replace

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
from torchtitan.config.transform import apply_transforms, MXFP8LinearTransform
from torchtitan.config.transform.base import convert_config_type
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    BlockRematOverride,
)
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models import deepseek_v3, qwen3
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

# Parameters the references exempt from weight decay: biases and norm weights.
_NO_WEIGHT_DECAY_PATTERN = r"(?:^|\.)(?:[^.]*norm\.weight|bias)$"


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
                        pattern=_NO_WEIGHT_DECAY_PATTERN,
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


def qwen3_235b_a22b_megatron_bridge_mxfp8_256gpu() -> Trainer.Config:
    """Megatron-Bridge Qwen3 235B-A22B MXFP8 on 256 GB300: GBS 8192 x 4K tokens, PP4/VP12/EP32.

    Reference: the DGX-GB300 MXFP8 row of the Megatron-Bridge performance summary
    for the 26.10.01 NeMo container (Megatron-Bridge v0.7.1), 9,166 tokens/sec/GPU
    and 1,357 model TFLOP/sec/GPU
    (https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/v0.7.1/docs/performance-summary.md).
    It runs ``qwen3_235b_a22b_pretrain_256gpu_gb300_fp8mx_config``
    (``src/megatron/bridge/perf_recipes/qwen/gb300/qwen3_moe.py``), built on
    ``qwen3_235b_a22b_pretrain_256gpu_h100_bf16_config``
    (``src/megatron/bridge/recipes/qwen/h100/qwen3_moe.py``), ``_benchmark_common``
    and ``_enable_hybridep_full_iteration_mxfp8``. Like the reference, the model
    starts from random weights, so ``hf_assets_path`` needs only the Qwen3
    tokenizer files.

    Copied from the reference (reference key -> this recipe):

        256 GB300                                  256 GPUs
        Qwen/Qwen3-235B-A22B, aux_loss with        qwen3 "235B-A22B" with the flavor's
          moe_aux_loss_coeff 1e-3                    aux loss coeff 1e-3
        moe_router_force_load_balancing True       round-robin routing (exact balance)
        GBS 8192, MBS 2, seq_length 4096           8192 x 4096 tokens per step, two
                                                     4096-token rows per microbatch
        TP 1, CP 1, PP 4, VP 12, embedding and     PP 4, Interleaved1F1B, 48 stages
          loss counted as layers in the split        of two layers (the embedding and
                                                     output layer count as one each),
                                                     64 microbatches per step
        EP 32, DP 64                               EP 32, FSDP 64
        MXFP8 (e4m3) linear layers and expert      MXFP8 attention projections and
          GEMMs; output layer and router BF16        expert GEMMs; lm_head and router
                                                     BF16
        bf16 params, fp32 main params, grads and   fp32 master weights, bf16 compute
          Adam moments, grad_reduce_in_fp32 False    and gradient reduction, fp32 Adam
                                                     moments
        distributed optimizer, overlap_grad_reduce gradients reduced once per step
        adam, max_lr 3e-4, betas (0.9, 0.95),      AdamW, lr 3e-4, betas (0.9, 0.95),
          adam_eps 1e-8, weight decay 0.033          eps 1e-8, weight decay 0.033,
          (end_weight_decay), none on biases         none on norms and biases,
          and norms, clip_grad 1.0                   max_norm 1.0 (the default)
        lr_warmup_iters 10, cosine to min_lr 3e-5  warmup 10, cosine to 0.1 x lr
          over train_iters 50                        over 50 steps
        cuda_graph_impl full_iteration             accelerator graphs (the default)
        moe_expert_rank_capacity_factor 1.5        Dist-MoE scratch for 1.5x balanced
        cross_entropy_fusion_impl "te"             chunked lm_head + loss (neither
                                                     holds the full fp32 logits)
        mock data, reset_attention_mask False      C4 documents joined into 4096-token
                                                     rows that attention spans whole
        no checkpoint load or save, no eval        random init, no checkpoint, no
                                                     validation

    Not copied:

    - Expert activation memory: the reference recomputes nothing and keeps expert
      activations in a paged stash sized for 1.2x balanced routing on the GPU and
      1.0x more in host memory. Dist-MoE keeps 0.75x of balanced routing's expert
      intermediates and recomputes the rest; every other activation is kept, as
      in the reference. PP rank 0 holds 51 stage-microbatches at once, and a full
      save would need about 97% of the GPU (estimated from fake-PG runs at 0.5x
      and 0.75x), which leaves no room for communication buffers.
    - Routing: Megatron's forced balancing routes by random logits, balanced in
      expectation; round-robin routing is exactly balanced.
    - Expert execution: the reference dispatches with NCCL EP and runs Transformer
      Engine grouped GEMMs. Here Dist-MoE runs dispatch, MXFP8 grouped GEMMs and
      combine; it is torchtitan's expert path that replays in accelerator graphs
      without dropping tokens (non-blocking HybridEP drops past its capacity).
    - FP8 attention (fp8_dot_product_attention) and MXFP8 weight all-gather
      (fp8_param_gather): attention runs in BF16 and FSDP gathers BF16 weights.
    - Megatron scheduling options without a torchtitan counterpart: EP
      communication overlap (overlap_moe_expert_parallel_comm), delayed
      weight-gradient compute, the Transformer Engine op fuser, a high-priority
      all-to-all stream and manual GC.
    - The reference's distributed optimizer shards only optimizer state over its
      64 DP ranks; FSDP also shards weights and gradients.
    - Warmup: torchtitan's first step runs at 1/10 of the peak LR, the
      reference's at 0.
    - Data: C4 tokenized with the Qwen3 tokenizer instead of mock tokens.
    """
    require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform
    from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime

    seq_len = 4096
    micro_batch_size = 2
    global_batch_size = 8192
    data_parallel_degree = 64
    lr = 3e-4
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=data_parallel_degree,
        pipeline_parallel_degree=4,
        pipeline_parallel_schedule="Interleaved1F1B",
        pipeline_parallel_layers_per_stage=2,
        num_pp_microbatches=global_batch_size
        // (data_parallel_degree * micro_batch_size),
        expert_parallel_degree=32,
        storage_sharding=FullyShardConfig(defer_gradient_reduction=True),
    )
    model = qwen3.build_model_config(
        "235B-A22B", seq_len=seq_len, parallelism=parallelism
    )
    for _, router, parent, attr in list(model.traverse(TokenChoiceTopKRouter.Config)):
        assert parent is not None and isinstance(attr, str)
        setattr(
            parent, attr, convert_config_type(router, RoundRobinTokenChoiceTopKRouter)
        )
    adamw = AdamW.Config(
        pattern=r".*", lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.033
    )
    config = Trainer.Config(
        model=model,
        hf_assets_path="./assets/hf/Qwen3-235B-A22B",
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(
                dataset=FixedLengthDocumentsConfig(dataset=DATASETS["c4"])
            ),
            max_num_documents=micro_batch_size,
        ),
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model)
            ),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    replace(adamw, pattern=_NO_WEIGHT_DECAY_PATTERN, weight_decay=0.0),
                    adamw,
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=10, decay_type="cosine", min_lr_factor=0.1
            ),
        ),
        precision=PrecisionConfig(
            dtype="float32", param_dtype="bfloat16", reduce_dtype="bfloat16"
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=micro_batch_size * seq_len,
            num_tokens_per_train_step=global_batch_size * seq_len,
            steps=50,
            # Accelerator graphs need DistMoeTransform's dispatcher, which
            # apply_transforms installs below before validating again.
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        activation_remat=None,
        dist_moe_runtime=DistMoeRuntime.Config(
            scratch_capacity_factor=1.5, activation_slot_capacity_factor=0.75
        ),
    )
    config.training.disable_accelerator_graphs = False
    return apply_transforms(
        config,
        [
            MXFP8LinearTransform(fqns=["attention"]),
            DistMoeTransform(expert_precision="mxfp8"),
        ],
    )
