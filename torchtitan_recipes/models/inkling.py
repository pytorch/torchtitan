# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Full-parameter language-model training with the native Inkling 2 text backbones."""

from dataclasses import dataclass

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
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.inkling import build_model_config, InklingModel
from torchtitan.trainer import Trainer


@dataclass(kw_only=True, slots=True)
class _InklingTrainingConfig(Trainer.Config):
    def __post_init__(self) -> None:
        # Overrides can change parallelism after the model config was built.
        InklingModel.validate_parallelism(self.parallelism)
        Trainer.Config.__post_init__(self)


def inkling_recipe(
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
    return _InklingTrainingConfig(
        model=model,
        hf_assets_path=hf_assets_path,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS[dataset]),
            max_num_documents=1,
        ),
        loss=CrossEntropyLoss.Config(global_vocab_size=model.lm_head.out_features),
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
        activation_remat=None,
        checkpointer=CheckpointManager.Config(
            initial_load_path=initial_load_path,
            initial_load_in_hf=initial_load_path is not None,
            last_save_model_only=False,
        ),
    )


def inkling_2_small(
    *,
    hf_assets_path: str = "./assets/hf/Inkling-2-Small",
    initial_load_path: str | None = None,
    seq_len: int = 1024,
    parallelism: ParallelismConfig | None = None,
) -> Trainer.Config:
    """Starting configuration for 594B Small; not a verified training recipe."""
    return inkling_recipe(
        "2-small",
        hf_assets_path=hf_assets_path,
        initial_load_path=initial_load_path,
        seq_len=seq_len,
        parallelism=parallelism,
    )


def inkling_2_mini(
    *,
    hf_assets_path: str = "./assets/hf/Inkling-2-Mini",
    initial_load_path: str | None = None,
    seq_len: int = 1024,
    parallelism: ParallelismConfig | None = None,
) -> Trainer.Config:
    """Pretrain the recurrent Mini on C4, or fine-tune from canonical HF text weights."""
    return inkling_recipe(
        "2-mini",
        hf_assets_path=hf_assets_path,
        initial_load_path=initial_load_path,
        seq_len=seq_len,
        parallelism=parallelism,
    )
