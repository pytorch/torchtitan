# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen4-MoE training recipes."""

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexerLoss
from torchtitan.models.qwen4 import build_model_config
from torchtitan.trainer import Trainer

from torchtitan_recipes.models.qwen3_8_flash_next import (
    FlashNextTrainerConfig,
    make_dist_muon_optimizer,
)


def qwen4_35b_a3b() -> Trainer.Config:
    """Train the released 35B-A3B decoder from its HF checkpoint on 4 GB300s.

    FSDP4 + EP4 on one host places all 256 experts, 64 per rank, in one
    NVLink domain, and Dist-MoE dispatches over it. The 20.5B-parameter PLE
    table is row-sharded over the same 4 DP ranks. Each step trains on 512K
    tokens: 4 packed 32K-token microbatches per rank, with documents split at
    the model's 4K context, under full remat, the model's local_compile regions
    and one accelerator graph for forward/backward. The decoder loads from the
    multimodal checkpoint; the vision encoder is not built. The 30 steps at a
    small learning rate measure throughput; set ``training.steps`` and the
    schedule for a real run.
    """
    seq_len = 4096
    num_tokens_per_microbatch = 8 * seq_len
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=4, expert_parallel_degree=4
    )
    model_config = build_model_config(
        "35B-A3B",
        seq_len=seq_len,
        parallelism=parallelism,
        # The reference gives no KL coefficient. The KL only updates the
        # indexer (its input is detached), whose DistMuon and AdamW updates do
        # not depend on the loss scale; the coefficient matters only through
        # global gradient-norm clipping.
        indexer_loss=QSAIndexerLoss.Config(coeff=1.0, reduce_mesh="loss"),
    )
    config = FlashNextTrainerConfig(
        model=model_config,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=model_config.vocab_size),
        ),
        hf_assets_path="./assets/hf/Qwen4-35B-A3B",
        dataloader=GrainDataLoader.Config(
            # Graph replay needs a fixed document capacity. 128 is twice
            # c4_document_capacity's estimate for 32K tokens; a row that reaches
            # 128 documents is closed early and padded to 32K.
            max_num_documents=128,
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
        ),
        optim=Optim.Config(
            optimizer=make_dist_muon_optimizer(
                model_config, parallelism=parallelism, lr=1e-5
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=5,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=num_tokens_per_microbatch,
            num_tokens_per_train_step=4
            * num_tokens_per_microbatch
            * parallelism.data_parallel_shard_degree,
            steps=30,
            # Enabled below, once Dist-MoE replaces the blocking all-to-all
            # dispatcher that graph validation rejects.
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        # Loads the HF safetensors from hf_assets_path.
        checkpointer=CheckpointManager.Config(initial_load_in_hf=True),
        activation_remat=FullActivationRematConfig(),
        # Dist-MoE recomputes expert intermediates inside its own kernels; full
        # remat does not cover them. Without an activation slot it recomputes
        # all of them, which frees the memory for 32K-token microbatches and
        # measured the same throughput as a 0.25 slot with 24K microbatches.
        # Scratch covers routing of up to 3x the balanced token count to one
        # rank.
        dist_moe_runtime=DistMoeRuntime.Config(scratch_capacity_factor=3.0),
    )
    config.training.disable_accelerator_graphs = False
    # Triton hc_norm and one [down | inject] GEMM in every gated residual read;
    # the QSA indexer teacher in one pass from gather_attn's log-sum-exp.
    config.override.imports = [
        "torchtitan_recipes.overrides.flash_next_gated_residual.fused_gated_residual",
        "torchtitan_recipes.overrides.flash_next_qsa_teacher.fused_qsa_teacher",
    ]
    return apply_transforms(config, [DistMoeTransform()])
