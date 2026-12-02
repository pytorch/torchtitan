# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Looped-depth SFT of Qwen3.8-27B on one GB300 (`torchtitan/experiments/looped_depth/README.md`).

    NGPU=1 MODULE=torchtitan_recipes.looped_depth.qwen3_8 CONFIG=looped_qwen3_8_27b_sft ./run_train.sh

Stage the base model at `./assets/hf/Qwen3.8-27B` (or set `LOOPED_DEPTH_HF_ASSETS_PATH`) and the
output of `torchtitan.experiments.looped_depth.prepare_data` at `./assets/datasets/looped_depth`
(or set `LOOPED_DEPTH_DATA_PATH`).
"""

import functools
import os
from typing import Any, cast

from renderers import Message
from renderers.configs import Qwen38RendererConfig

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.checkpointer.torch_checkpointing import (
    TorchCheckpointingManager,
)
from torchtitan.components.data import (
    DatasetConcatConfig,
    FirstFitPackingConfig,
    GrainDataLoader,
    IndexedJsonlSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import ChatProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.renderer import from_renderers
from torchtitan.components.validator import Validator
from torchtitan.config import CallableFunction, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.experiments.looped_depth.export import release_lora_targets
from torchtitan.experiments.looped_depth.lora import LoopedLoRATransform
from torchtitan.experiments.looped_depth.model import looped_config_from
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan.observability.metrics import WandBLogger
from torchtitan.trainer import Trainer

# The mix's samples have at most 4,096 tokens before the chat template; packing puts about two
# in each 8,192-token step, the release's step size.
_SEQ_LEN = 8192
# 0.74 passes over the mix.
_STEPS = 1000


def looped_qwen3_8_27b_sft() -> Trainer.Config:
    """Loop layers 24-39: entry and 16 mixers (rank 128), LoRA rank 16 on layers 24-51."""
    return _looped_sft(train_loop=True, lora_rank=16)


def looped_qwen3_8_27b_lora_only_sft() -> Trainer.Config:
    """Control: the same model with the entry and mixers frozen at zero, so only LoRA trains.

    With zero gates the second core pass is the base core with LoRA, so this is a LoRA fine-tune of
    layers 24-51. Rank 38 gives 43.85M trainable parameters, the loop's 44.11M.
    """
    return _looped_sft(train_loop=False, lora_rank=38)


def _looped_sft(*, train_loop: bool, lora_rank: int) -> Trainer.Config:
    parallelism = ParallelismConfig()
    # Any dense decoder that keeps Decoder's layer loop works. Replace the base config, `hf_assets_path`,
    # the layer range, the LoRA target names (`release_lora_targets` lists the release's) and the
    # chat renderer (`_chat_dataset`).
    model = looped_config_from(
        build_model_config("27B", seq_len=_SEQ_LEN, parallelism=parallelism),
        core_start=24,
        core_end=40,
        # The control's loop is an identity, so one extra pass is enough.
        train_num_passes=(2, 3) if train_loop else (2,),
        train_num_passes_weights=(0.65, 0.35) if train_loop else (1.0,),
    )
    transform = LoopedLoRATransform(
        rank=lora_rank,
        alpha=2.0 * lora_rank,
        target_modules=release_lora_targets(model, lora_end=52),
        # The control leaves the entry and mixers frozen at their zero-gate init.
        trainable_modules=["workspace_entry", "cross_pass_mixers"]
        if train_loop
        else [],
    )

    config = Trainer.Config(
        hf_assets_path=os.environ.get(
            "LOOPED_DEPTH_HF_ASSETS_PATH", "./assets/hf/Qwen3.8-27B"
        ),
        model=model,
        # TODO: add the release's KL to the base model (weight 0.075 on the top-128 logits) to
        # hold behavior on text the training mix does not cover.
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model)
            ),
        ),
        dataloader=GrainDataLoader.Config(
            dataset=FirstFitPackingConfig(dataset=_chat_dataset("train.jsonl"))
        ),
        validator=Validator.Config(
            freq=200,
            # The 64 validation rows fill about 14 steps of 8,192 tokens.
            steps=14,
            dataloader=GrainDataLoader.Config(
                dataset=FirstFitPackingConfig(dataset=_chat_dataset("validation.jsonl"))
            ),
        ),
        # The release's from-scratch rates: 1e-4 for entry and mixers, 3e-5 for LoRA, and MLX
        # AdamW's betas. No weight decay: TorchTitan's default 0.1 would pull the norm weights
        # and gates toward zero. The first matching pattern wins.
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r"\.lora_[ab]\.",
                        lr=3e-5,
                        betas=(0.9, 0.999),
                        weight_decay=0.0,
                    ),
                    *(
                        [
                            # The entry's and mixers' 102 gate tensors start at zero. Adam moves a
                            # value by about its lr per step (0.055 summed over 1,000 steps at 1e-4),
                            # which keeps the loop nearly shut, so the gates train 20x faster.
                            AdamW.Config(
                                pattern=r"\.(g_state|g_mix|gamma|delta_kappa|dkappa)\w*$",
                                lr=2e-3,
                                betas=(0.9, 0.999),
                                weight_decay=0.0,
                            ),
                            AdamW.Config(
                                pattern=r".*",
                                lr=1e-4,
                                betas=(0.9, 0.999),
                                weight_decay=0.0,
                            ),
                        ]
                        if train_loop
                        else []
                    ),
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=_STEPS // 20,
                decay_ratio=0.95,
                decay_type="cosine",
                min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=_SEQ_LEN,
            steps=_STEPS,
            # One captured graph can't replay both 2 and 3 passes.
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=cast(
            CheckpointManager.Config,
            TorchCheckpointingManager.Config(
                folder="looped_depth" if train_loop else "looped_depth_lora_only",
                interval=_STEPS,
                initial_load_model_only=True,
                initial_load_in_hf=True,
                # A model-only save writes every parameter; this one writes only the adapter
                # (NEW in the checkpoint map) and its optimizer state.
                last_save_model_only=False,
                keep_latest_k=2,
                model_param_checkpoint_type_map=CallableFunction.Config(
                    fn=transform.param_checkpoint_type
                ),
            ),
        ),
        # The looped model raises on activation remat. Without it a 27B step at 8,192 tokens and
        # 3 passes fits one GB300.
        activation_remat=None,
    )
    config.metrics.log_freq = 1
    config.metrics.loggers = [WandBLogger.Config()]

    return apply_transforms(config, [transform])


def _chat_dataset(file_name: str) -> DatasetConcatConfig:
    """Rows of `prepare_data`'s `file_name`, each rendered at its own reasoning effort."""
    path = os.path.join(
        os.environ.get("LOOPED_DEPTH_DATA_PATH", "./assets/datasets/looped_depth"),
        file_name,
    )
    renderers = {
        "none": Qwen38RendererConfig(enable_thinking=False),
        **{
            effort: Qwen38RendererConfig(reasoning_effort=effort)
            for effort in ("low", "medium", "xhigh")
        },
    }
    return DatasetConcatConfig(
        datasets=tuple(
            SingleDatasetConfig(
                source=IndexedJsonlSource.Config(patterns=(path,)),
                pre_filters=(functools.partial(_has_reasoning_effort, effort=effort),),
                processor=ChatProcessor.Config(
                    messages_fn=_messages, renderer=from_renderers(renderer)
                ),
                post_filters=(_is_rendered,),
            )
            for effort, renderer in renderers.items()
        )
    )


def _has_reasoning_effort(row: dict[str, Any], *, effort: str) -> bool:
    return row["reasoning_effort"] == effort


def _messages(row: dict[str, Any]) -> list[Message]:
    return row["messages"]


def _is_rendered(sample: Any) -> bool:
    """`ChatProcessor` returns None for a sample longer than the context."""
    return sample is not None
