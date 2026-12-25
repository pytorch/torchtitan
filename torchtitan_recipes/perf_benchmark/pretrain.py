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

Recipes:

    recipe                                   reference                         GPUs
    deepseek_v3_671b_mlperf_256gpu           MLPerf v6.1 deepseekv3, FSDP256   256 GB300
    deepseek_v3_671b_mlperf_pp4_256gpu       MLPerf v6.1 deepseekv3, PP4       256 GB300
    deepseek_v3_671b_mlperf_pp2_256gpu       MLPerf v6.1 deepseekv3, PP2       256 GB300
"""

from dataclasses import replace

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS, TextProcessor
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    OptimizersContainer,
)
from torchtitan.components.validator import Validator
from torchtitan.config.transform import apply_transforms
from torchtitan.models.common.moe import MicrobatchWiseLoadBalanceLoss, MoE
from torchtitan.models.common.mtp import MTPLossWrapper
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import FixedLengthDocumentsConfig
from torchtitan_recipes.models.deepseek_v3 import (
    deepseek_v3_671b_dist_moe_mxfp8_config,
    deepseek_v3_671b_dist_moe_mxfp8_transforms,
)


def _deepseek_v3_671b_mlperf(pp_degree: int) -> Trainer.Config:
    """MLPerf ``deepseekv3`` reference on 256 GB300: GBS 15360 x 4K tokens, one MTP layer.

    Reference: MLPerf Training v6.1 ``llm_moe_pretraining/nemo``
    (https://github.com/mlcommons/training/tree/master/llm_moe_pretraining/nemo):
    ``config_GB300_64x4x240xtp1pp4cp1.sh`` (GBS 15360, the smallest the benchmark
    allows), ``pretrain_deepseek_v3_671b.py`` and ``run_deepseek_v3_671b.sh``,
    on Megatron-Bridge v0.3.0's ``deepseek_v3_pretrain_config()``. ``hf_assets_path``
    must hold the reference's two inputs: the MLCommons warmed DeepSeek-V3 HF
    checkpoint and the Llama 3.1 8B tokenizer files (torchtitan reads both from
    that one directory).

    The model, parallelism and runtime are the 671B MXFP8 Dist-MoE system of
    ``torchtitan_recipes.models.deepseek_v3``; the three recipes differ only in
    ``pp_degree``. This adds the reference's objective, optimizer, LR schedule,
    data and validation, and dense causal attention over each row.

    Copied from the reference (reference key -> this recipe):

        NNODES 64 x GPUS_PER_NODE 4                256 GPUs
        DeepSeek-V3, mtp_num_layers 1,             deepseek_v3 "671B", one MTP layer,
          mtp_loss_scaling_factor 0.1                MTP loss scale 0.1
        GBS 15360, MBS 1, sequence_length 4096     15360 x 4096 tokens per step, one
                                                     4096-token row per microbatch
        PP 4, VPP 4, EP 64, TP 1, CP 1             PP 4 or 2 with 16 stages, or no
                                                     PP; EP 64, TP 1, CP 1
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
        MAX_STEPS 100                              100 steps
        VAL_CHECK_INTERVAL 1, LIMIT_VAL_BATCHES 1  validation after every step on
          (1024 sequences)                           1024 rows
        checkpoint.load, save None                 HF load only, never save

    Not copied:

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
    - Data: the reference reads the Megatron-preprocessed shard c4-train.en_6 in
      its own shuffled order; this recipe tokenizes the HF ``allenai/c4`` ``en``
      train and validation splits as they stream and cuts the documents' tokens,
      with no BOS, EOS or other separator (as in the reference stream), into
      4097-token windows whose inputs and labels are offset by one and that
      attention spans whole. Same corpus and tokenizer, different order.
    """
    seq_len = 4096
    lr = 2.3238e-5
    config = deepseek_v3_671b_dist_moe_mxfp8_config(
        seq_len, pp_degree=pp_degree, num_mtp_layers=1
    )
    config.hf_assets_path = "./assets/hf/DeepSeek-V3-MLPerf"
    config.dataloader = _mlperf_text_loader("c4")
    config.validator = Validator.Config(
        freq=1,
        steps=1,
        num_tokens_per_step=1024 * seq_len,
        dataloader=_mlperf_text_loader("c4_validation"),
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
    # The seed of the first MLPerf reference run.
    config.debug.seed = 14536
    config.metrics.log_freq = 1
    config.override.imports.insert(
        0, "torchtitan_recipes.overrides.dense_causal_sdpa.dense_causal_fused_mla"
    )
    return apply_transforms(
        config, deepseek_v3_671b_dist_moe_mxfp8_transforms(num_mtp_layers=1)
    )


def _mlperf_text_loader(dataset: str) -> GrainDataLoader.Config:
    """Join the C4 documents of ``dataset`` into one causal context per row.

    The reference's preprocessed C4 stream holds the documents' text tokens
    with no BOS or EOS, so the processor adds neither.
    """
    source = DATASETS[dataset]
    assert isinstance(source.processor, TextProcessor.Config)
    raw_text = replace(
        source,
        processor=replace(source.processor, add_bos=False, add_eos=False),
    )
    return GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(
            dataset=FixedLengthDocumentsConfig(dataset=raw_text)
        ),
        max_num_documents=1,
        num_mtp_layers=1,
    )


def deepseek_v3_671b_mlperf_256gpu() -> Trainer.Config:
    """MLPerf ``deepseekv3`` on 256 GB300 with FSDP256 and no PP."""
    return _deepseek_v3_671b_mlperf(pp_degree=1)


def deepseek_v3_671b_mlperf_pp4_256gpu() -> Trainer.Config:
    """MLPerf ``deepseekv3`` on 256 GB300 with PP4/VPP4/DP64, the reference layout."""
    return _deepseek_v3_671b_mlperf(pp_degree=4)


def deepseek_v3_671b_mlperf_pp2_256gpu() -> Trainer.Config:
    """MLPerf ``deepseekv3`` on 256 GB300 with PP2/VPP8/DP128."""
    return _deepseek_v3_671b_mlperf(pp_degree=2)
