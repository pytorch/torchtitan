# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen4-MoE training recipes."""

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import MM_DATASETS
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexerLoss
from torchtitan.models.qwen4 import (
    build_model_config,
    QWEN4_SPECIAL_TOKENS,
    QWEN4_VISION_PROCESSOR_KWARGS,
)
from torchtitan.trainer import Trainer

from torchtitan_recipes.models.qwen3_8_flash_next import (
    FlashNextTrainerConfig,
    make_dist_muon_optimizer,
)


def _qwen4_35b_a3b(*, multimodal: bool) -> Trainer.Config:
    """Train the released 35B-A3B checkpoint on eight GPUs.

    FSDP8 + EP8 keeps 32 experts per rank and row-shards the roughly
    20B-parameter PLE table over the same eight ranks. Each rank feeds two
    4K-token microbatches per step and recomputes every transformer block.
    The 30 steps at the released checkpoint's small learning rate measure
    throughput; set ``training.steps`` and the schedule for a real run.
    """
    seq_len = 4096
    num_tokens_per_microbatch = 2 * seq_len
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=8, expert_parallel_degree=8
    )
    model_config = build_model_config(
        "35B-A3B" if multimodal else "35B-A3B-text",
        seq_len=seq_len,
        parallelism=parallelism,
        # The reference gives no KL coefficient. The KL only updates the
        # indexer (its input is detached), whose DistMuon and AdamW updates do
        # not depend on the loss scale; the coefficient matters only through
        # global gradient-norm clipping.
        indexer_loss=QSAIndexerLoss.Config(coeff=1.0, reduce_mesh="loss"),
    )
    multimodal_fields = (
        {
            "tokenizer": MultiModalTokenizer.Config(**QWEN4_SPECIAL_TOKENS),
            "vision_processor": VisionProcessor.Config(
                **QWEN4_VISION_PROCESSOR_KWARGS
            ),
            "dataloader": GrainDataLoader.Config(
                dataset=MM_DATASETS["cc12m"],
                collator=MultiModalCollator.Config(build_mrope_positions=True),
                streaming_shuffle_buffer_size=128,
            ),
        }
        if multimodal
        else {
            "dataloader": GrainDataLoader.Config(
                dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
            )
        }
    )
    return FlashNextTrainerConfig(
        model=model_config,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=model_config.vocab_size),
        ),
        hf_assets_path="./assets/hf/Qwen4-35B-A3B",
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
            steps=30,
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        # Loads the HF safetensors from hf_assets_path.
        checkpointer=CheckpointManager.Config(initial_load_in_hf=True),
        activation_remat=FullActivationRematConfig(),
        **multimodal_fields,
    )


def qwen4_35b_a3b_text() -> Trainer.Config:
    """Text-only run; the decoder loads from the multimodal checkpoint."""
    return _qwen4_35b_a3b(multimodal=False)


def qwen4_35b_a3b_mm() -> Trainer.Config:
    """Image-text run with the vision tower and CC12M data."""
    return _qwen4_35b_a3b(multimodal=True)
