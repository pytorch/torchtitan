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
    CONFIG=deepseek_v3_671b_mlperf_pp4_256gpu ./run_train.sh

``run_train.sh`` starts one node; run the same module and config on all 64
(or 128) nodes through a multi-node ``torchrun`` or the cluster scheduler.

Recipes:

    recipe                                   reference                         GPUs
    deepseek_v3_671b_mlperf_256gpu           MLPerf v6.1 deepseekv3, FSDP256   256 GB300
    deepseek_v3_671b_mlperf_pp4_256gpu       MLPerf v6.1 deepseekv3, PP4       256 GB300
    deepseek_v3_671b_mlperf_pp2_256gpu       MLPerf v6.1 deepseekv3, PP2       256 GB300
    deepseek_v3_671b_mlperf_pp4_512gpu       MLPerf v6.1 deepseekv3, PP4       512 GB300
"""

from dataclasses import replace

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import GrainDataLoader, SingleDatasetConfig
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    OptimizersContainer,
)
from torchtitan.components.validator import Validator
from torchtitan.config.transform import apply_transforms
from torchtitan.models.common.moe import MicrobatchWiseLoadBalanceLoss, MoE
from torchtitan.models.common.mtp import MTPLossWrapper
from torchtitan.observability.metrics import TensorBoardLogger
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import PretokenizedWindowSource
from torchtitan_recipes.models import deepseek_v3 as deepseek_v3_recipes


def _deepseek_v3_671b_mlperf(
    *, num_gpus: int, pp_degree: int, expert_parallel_degree: int, seed: int
) -> Trainer.Config:
    """MLPerf ``deepseekv3`` reference on GB300: GBS 15360 x 4K tokens, one MTP layer.

    Reference: MLPerf Training v6.1 ``llm_moe_pretraining/nemo``
    (https://github.com/mlcommons/training/tree/master/llm_moe_pretraining/nemo):
    ``config_GB300_64x4x240xtp1pp4cp1.sh`` (GBS 15360, the smallest the benchmark
    allows), ``pretrain_deepseek_v3_671b.py`` and ``run_deepseek_v3_671b.sh``,
    on Megatron-Bridge v0.3.0's ``deepseek_v3_pretrain_config()``. It reads the
    reference's MLCommons downloads: the warmed DeepSeek-V3 HF checkpoint and the
    Llama 3.1 8B tokenizer files in ``hf_assets_path`` (the trainer builds a
    tokenizer, which the pre-tokenized data never uses), and the preprocessed C4
    ``.bin``/``.idx`` files in ``./assets/mlperf_c4``.

    The model, parallelism and runtime are the 671B MXFP8 Dist-MoE system of
    ``torchtitan_recipes.models.deepseek_v3``; the recipes differ only in
    ``num_gpus``, ``pp_degree`` and ``expert_parallel_degree``. This adds the reference's
    objective, optimizer, LR schedule, data and validation, and dense causal
    attention over each row.

    Copied from the reference (reference key -> this recipe):

        NNODES 64 x GPUS_PER_NODE 4                256 GPUs (512 GPUs: NNODES 128,
                                                     120 microbatches per DP rank)
        DeepSeek-V3, mtp_num_layers 1,             deepseek_v3 "671B", one MTP layer,
          mtp_loss_scaling_factor 0.1                MTP loss scale 0.1
        GBS 15360, MBS 1, sequence_length 4096     15360 x 4096 tokens per step, one
                                                     4096-token row per microbatch
        PP 4, VPP 4, EP 64, TP 1, CP 1             PP 4 or 2 with 16 stages, or no
                                                     PP; TP 1, CP 1; EP below
        moe_router_force_load_balancing False,     learned routing from the checkpoint,
          moe_aux_loss_coeff 0.01                    per-microbatch balance loss with
                                                     coeff 0.01 over the unbiased top-8,
                                                     which MBS 1 makes per sequence
        bf16, main params fp32, main grads bf16,   fp32 master weights, bf16 compute
          Adam moments bf16,                         and gradient reduction, bf16 Adam
          grad_reduce_in_fp32 False                  moments
        adam, MAX_LR 2.3238e-5, betas              AdamW, lr 2.3238e-5, betas
          (0.9, 0.95), adam_eps 1e-8                 (0.9, 0.95), eps 1e-8
        weight decay 0.033 (end_weight_decay,      weight decay 0.033, none on norms
          constant), none on biases and norms        and biases
        clip_grad 1.0                              max_norm 1.0 (the default)
        WARMUP_STEPS 4, lr_warmup_init 0,          warmup 4 from 0, cosine to 1e-8
          cosine to MIN_LR 1e-8 over                 over 11996 steps
          LR_DECAY_STEPS 11996
        c4-train.en_6, SEED (14536 in the          the same file, rows in the same
          first run)                                 order for ``seed``, which also
                                                     seeds the trainer
        c4-validation-91205-samples                the same file (see below)
        MAX_STEPS 100                              100 steps
        VAL_CHECK_INTERVAL 1, LIMIT_VAL_BATCHES 1  validation after every step on
          (1024 sequences)                           1024 rows
        checkpoint.load, save None                 HF load only, never save

    The launcher calls a recipe without arguments, so another MLPerf seed (the
    reference's runs use 14536, 10134 and 28170) takes a wrapper recipe that
    passes ``seed``.

    Not copied:

    - EP: PP4 uses EP 32, as NVIDIA's MLPerf v6.0 GB300 submission does
      (``config_GB300_64x4x240xtp1pp4ep32cp1_mxfp8_full_cg.sh``); with learned
      routing it is faster than EP 64. PP2 and no PP keep EP 64: at PP2, EP 32
      runs out of memory.
    - Precision: dense projections, the head and the routed experts run MXFP8.
    - recompute_modules mlp / moe_act: nothing is recomputed; Dist-MoE recomputes
      only routed tokens beyond its saved-activation capacity.
    - Validation starts at step 1 for train and validation loss curves; the
      reference starts at step 43. ``validator.start_step=43`` schedules the
      same steps, but with accelerator graphs eval also runs (and logs) after
      the first updates until it captures.
    - Validation metric: the reference target (log perplexity 3.6) is the main
      LM loss, logged as ``validation_metrics/mtp/main/loss/mean``. The
      headline ``validation_metrics/loss`` adds 0.1 x the MTP loss.
    - Validation rows: every validation scores the first 1024 windows of the
      validation file in ``seed``'s single-pass order. The reference requests
      more validation samples than one pass holds, so Megatron builds a
      multi-pass order, and its loader continues through it: each validation
      scores different rows.
    """
    seq_len = 4096
    lr = 2.3238e-5
    config = deepseek_v3_recipes.deepseek_v3_671b_dist_moe_mxfp8_config(
        seq_len,
        num_gpus=num_gpus,
        pp_degree=pp_degree,
        expert_parallel_degree=expert_parallel_degree,
        num_mtp_layers=1,
    )
    config.hf_assets_path = "./assets/hf/DeepSeek-V3-MLPerf"
    config.dataloader = _mlperf_loader("c4-train.en_6_text_document", seed, seq_len)
    # The trainer pulls a whole step's microbatches (rows) at once; queue them
    # all so the rows are read while the previous step computes.
    config.dataloader.num_prefetch_microbatches = (
        config.training.num_tokens_per_train_step
        // (seq_len * config.parallelism.data_parallel_shard_degree)
    )
    config.validator = Validator.Config(
        freq=1,
        steps=1,
        num_tokens_per_step=1024 * seq_len,
        dataloader=_mlperf_loader(
            "c4-validation-91205-samples.en_text_document", seed, seq_len
        ),
    )
    for _, moe, _, _ in config.model.traverse(MoE.Config):
        moe.router.aux_loss = MicrobatchWiseLoadBalanceLoss.Config(
            coeff=0.01, count_unbiased_top_k=True
        )
    assert isinstance(config.loss, MTPLossWrapper.Config)
    config.loss.mtp_scale = 0.1
    adamw = AdamW.Config(
        pattern=r".*",
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.033,
        moment_dtype="bfloat16",
    )
    config.optim.optimizer = OptimizersContainer.Config(
        optimizers=[
            replace(
                adamw,
                pattern=r"(?:^|\.)(?:[^.]*norm\.weight|bias)$",
                weight_decay=0.0,
            ),
            adamw,
        ]
    )
    config.optim.lr_scheduler = LRSchedulersContainer.Config(
        warmup_steps=4,
        warmup_start_factor=0.0,
        total_steps=11996,
        decay_type="cosine",
        min_lr_factor=1e-8 / lr,
    )
    config.training.steps = 100
    config.checkpointer = CheckpointManager.Config(
        initial_load_in_hf=True, load_only=True
    )
    config.debug.seed = seed
    config.metrics.log_freq = 1
    # The console prints LM + 0.1 x MTP; the MLPerf target is the LM loss alone
    # (validation_metrics/mtp/main/loss/mean), which only the logger records.
    config.metrics.loggers = [TensorBoardLogger.Config()]
    config.override.imports.insert(
        0, "torchtitan_recipes.overrides.dense_causal_sdpa.dense_causal_fused_mla"
    )
    return apply_transforms(
        config,
        deepseek_v3_recipes.deepseek_v3_671b_dist_moe_mxfp8_transforms(
            num_mtp_layers=1
        ),
    )


def _mlperf_loader(name: str, seed: int, seq_len: int) -> GrainDataLoader.Config:
    """Read the reference's rows of ``name`` in its order for ``seed``.

    Strided data-parallel ownership keeps each step on the same global rows at
    any data-parallel degree; each row is one document spanning the context.
    """
    return GrainDataLoader.Config(
        dataset=SingleDatasetConfig(
            source=PretokenizedWindowSource.Config(
                path_prefix=f"./assets/mlperf_c4/{name}",
                seed=seed,
                sequence_length=seq_len,
            )
        ),
        shuffle=False,
        map_dataset_dp_sharding="strided",
        max_num_documents=1,
        num_mtp_layers=1,
    )


def deepseek_v3_671b_mlperf_256gpu(seed: int = 14536) -> Trainer.Config:
    """MLPerf ``deepseekv3`` on 256 GB300 with FSDP256/EP64 and no PP."""
    return _deepseek_v3_671b_mlperf(
        num_gpus=256, pp_degree=1, expert_parallel_degree=64, seed=seed
    )


def deepseek_v3_671b_mlperf_pp4_256gpu(seed: int = 14536) -> Trainer.Config:
    """MLPerf ``deepseekv3`` on 256 GB300 with PP4/VPP4/DP64/EP32."""
    return _deepseek_v3_671b_mlperf(
        num_gpus=256, pp_degree=4, expert_parallel_degree=32, seed=seed
    )


def deepseek_v3_671b_mlperf_pp2_256gpu(seed: int = 14536) -> Trainer.Config:
    """MLPerf ``deepseekv3`` on 256 GB300 with PP2/VPP8/DP128/EP64."""
    return _deepseek_v3_671b_mlperf(
        num_gpus=256, pp_degree=2, expert_parallel_degree=64, seed=seed
    )


def deepseek_v3_671b_mlperf_pp4_512gpu(seed: int = 14536) -> Trainer.Config:
    """MLPerf ``deepseekv3`` on 512 GB300 with PP4/VPP4/DP128/EP32.

    NVIDIA's 512-GPU GB300 submission
    (``config_GB300_128x4x120xtp1pp4ep32cp1_mxfp8_full_cg.sh``) changes only the
    node count and the microbatches per data-parallel rank (240 -> 120).
    """
    return _deepseek_v3_671b_mlperf(
        num_gpus=512, pp_degree=4, expert_parallel_degree=32, seed=seed
    )
