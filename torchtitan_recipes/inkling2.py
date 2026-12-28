# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared configuration builder for native Inkling 2 text training."""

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
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.models.inkling2 import build_model_config, Inkling2Mini
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import c4_document_capacity


def build_training_config(
    flavor: str,
    *,
    hf_assets_path: str,
    seq_len: int,
    parallelism: ParallelismConfig | None,
    initial_load_path: str | None = None,
    dataset: str = "c4",
    steps: int = 10000,
    warmup_steps: int = 200,
) -> Trainer.Config:
    parallelism = parallelism or ParallelismConfig()
    model = build_model_config(flavor, seq_len=seq_len, parallelism=parallelism)
    # Default w13 remat plus attention: cheap to replay, expensive to retain.
    recompute_regions = ["*routed_experts.w13.*", "attention.inner_attention"]
    if isinstance(model, Inkling2Mini.Config):
        # Mini also replays its message gates from the block inputs; their
        # [T, 2D] input and FP32 [T, D] outputs dominate saved memory.
        recompute_regions.append("*message_gates.*")
    return Trainer.Config(
        model=model,
        hf_assets_path=hf_assets_path,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS[dataset]),
            max_num_documents=c4_document_capacity(seq_len),
        ),
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=model.lm_head.out_features
            ),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=1e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=warmup_steps),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=seq_len,
            steps=steps,
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        activation_remat=ActivationRematConfig(
            save_regions=["*"], recompute_regions=recompute_regions
        ),
        checkpointer=CheckpointManager.Config(
            initial_load_path=initial_load_path,
            initial_load_in_hf=initial_load_path is not None,
            last_save_model_only=False,
        ),
    )
