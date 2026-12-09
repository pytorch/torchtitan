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

    recipe                                   reference                         GPUs
    deepseek_v3_671b_mlperf_256gpu           MLPerf v6.1 deepseekv3            256 GB300
    muse_spark_816b_a42b_dist_moe_bf16_64gpu torchtitan #6134 run              64 GB300
"""

from dataclasses import replace

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    BlockRematOverride,
)
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.mtp import MTPLossWrapper
from torchtitan.models.deepseek_v3 import build_model_config
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import FixedLengthDocumentsConfig
from torchtitan_recipes.models import muse_spark as muse_spark_recipes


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
    model = build_model_config(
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


def muse_spark_816b_a42b_dist_moe_bf16_64gpu() -> Trainer.Config:
    """Muse Spark Open 816B-A42B, BF16 Dist-MoE, on 64 GB300: GBS 64 x 32K tokens.

    Reference: ``muse_spark_816b_a42b_dist_moe_bf16_spmd_64`` in
    ``torchtitan_recipes/models/muse_spark.py`` (pytorch/torchtitan#5882) and its
    published run on 64 GB300: 2,178.8 tokens/sec/GPU, the mean of steps 71-90
    of 100 steps, step-1 peak 257.81 GiB allocated and 268.66 GiB reserved (the
    "before" row of pytorch/torchtitan#6134's Performance section). Launch with
    NUMA binding (``torchrun --numa-binding=node``), since the Adam moments live
    in pinned host memory. ``hf_assets_path`` needs only the Muse Spark Open
    tokenizer files; no weights are loaded.

    This recipe is that recipe with the published run's conditions
    (published run -> this recipe):

        random init                              no checkpointer
        c4_test                                  c4_test
        max_num_documents 64 (stated for the     max_num_documents 64; the recipe
          same harness in #6135)                   sets 128
        100 steps                                100 steps

    Everything else is the recipe's: DP8 x CP8 (K/V all-gather) x EP64, TP1, one
    32K-token row per microbatch, GBS 64, FA4 varlen attention, BF16 Dist-MoE
    with learned routing, a CUDA graph per microbatch group, attention and
    Dist-MoE outputs saved for backward, and Adam moments in pinned host memory.

    Not copied: the reference launcher's other settings, which are not
    published. As in the published run, tokens/sec counts padding tokens.
    """
    config = muse_spark_recipes.muse_spark_816b_a42b_dist_moe_bf16_spmd_64()
    return replace(
        config,
        checkpointer=None,
        dataloader=replace(
            config.dataloader,
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            # Every published real run of this recipe used 64 slots. At 128,
            # #5882 ran it on real GPUs only with later memory savings.
            max_num_documents=64,
        ),
        training=replace(config.training, steps=100),
    )
