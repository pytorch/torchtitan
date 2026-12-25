# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer 1.5 debug and 30B training configurations."""

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from torchtitan.components.data import GrainDataLoader
from torchtitan.components.data.dataset import DatasetMixConfig, WeightedDataset
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    VisionSampleProcessor,
)
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.common.config_utils import (
    decoder_vocab_size,
    DEFAULT_DEBUG_MODEL_SEQ_LEN,
)

from torchtitan.models.muse_glimmer1_5 import (
    build_model_config,
    MUSE_GLIMMER1_5_30B_SPECIAL_TOKENS,
    MUSE_GLIMMER1_5_30B_VISION_PROCESSOR_KWARGS,
    MUSE_GLIMMER1_5_DEBUG_SPECIAL_TOKENS,
    MUSE_GLIMMER1_5_DEBUG_VISION_PROCESSOR_KWARGS,
)
from torchtitan.models.muse_glimmer1_5.tokenizer import MuseGlimmerTokenizer
from torchtitan.models.muse_glimmer1_5.video import (
    process_video_text_sample,
    VIDEO_SAMPLE_FPS,
)
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_recipes.tests.datasets.synthetic_multimodal import (
    load_npy_video_frames,
    SYNTHETIC_MM_DATASETS,
)


def _muse_glimmer_mm_dataloader(dataset_name: str) -> GrainDataLoader.Config:
    """Build the shared multimodal dataloader config. The trainer config also
    needs a ``vision_processor``, e.g. built from
    ``MUSE_GLIMMER1_5_DEBUG_VISION_PROCESSOR_KWARGS``.
    """
    return GrainDataLoader.Config(
        dataset=MM_DATASETS[dataset_name],
        collator=MultiModalCollator.Config(
            max_images_per_microbatch=8,
        ),
    )


def _synthetic_video_text_sample(
    sample: dict[str, Any],
    tokenizer: MuseGlimmerTokenizer,
    vision_processor: VisionProcessor,
    *,
    video_root: Path,
) -> dict[str, Any] | None:
    frames = load_npy_video_frames(video_root / sample["video_path"])
    # The fixtures are a few frames each: treat them as already sampled.
    timestamps = [index / VIDEO_SAMPLE_FPS for index in range(frames.shape[0])]
    return process_video_text_sample(
        sample["text"], frames, timestamps, tokenizer, vision_processor
    )


def _glimmer_synthetic_video_dataset():
    """The synthetic video fixtures, rendered with Glimmer's timestamped
    placeholders."""
    dataset = SYNTHETIC_MM_DATASETS["synthetic-video-text"]
    (pattern,) = dataset.source.patterns
    return replace(
        dataset,
        processor=VisionSampleProcessor.Config(
            sample_processor=partial(
                _synthetic_video_text_sample, video_root=Path(pattern).parent
            ),
        ),
    )


def muse_glimmer1_5_debugmodel_mm(
    seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN,
    *,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Multimodal debug training config.

    Trains the ``debugmodel_mm`` flavor (debug text decoder that owns a
    scaled-down vision encoder + adapter) end-to-end on an equal mix of the
    ``cc12m-test`` image fixture and the synthetic video fixtures. The shared
    Grain data pipeline emits packed ``pixel_values`` / ``pixel_values_videos``
    with their grids and ``special_tokens``; preprocessing builds image and
    video bank indices from the placeholder tokens. Vision-placeholder positions are
    already ``IGNORE_INDEX`` in the labels, so a standard ``CrossEntropyLoss``
    (wrapped in ``ChunkedLossWrapper``) is used.

    The integration smoke suite covers the TP+CP+PP+SP path.
    """
    parallelism = ParallelismConfig()
    mm_model_spec = build_model_config(
        "debugmodel_mm",
        seq_len=seq_len,
        attn_backend=attn_backend,
        parallelism=parallelism,
    )
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(mm_model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        tokenizer=MuseGlimmerTokenizer.Config(**MUSE_GLIMMER1_5_DEBUG_SPECIAL_TOKENS),
        metrics=MetricsProcessor.Config(log_freq=1),
        model=mm_model_spec,
        vision_processor=VisionProcessor.Config(
            **MUSE_GLIMMER1_5_DEBUG_VISION_PROCESSOR_KWARGS
        ),
        dataloader=replace(
            _muse_glimmer_mm_dataloader("cc12m-test"),
            dataset=DatasetMixConfig(
                datasets=(
                    WeightedDataset(dataset=MM_DATASETS["cc12m-test"]),
                    WeightedDataset(dataset=_glimmer_synthetic_video_dataset()),
                )
            ),
            # Each video frame pair counts as one vision entry.
            collator=MultiModalCollator.Config(max_images_per_microbatch=128),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=4 * mm_model_spec.max_context_length,
            steps=10,
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=DefaultActivationRematConfig(),
    )


def muse_glimmer1_5_30b_mm(seq_len: int | None = None) -> Trainer.Config:
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=-1,
        tensor_parallel_degree=1,
        context_parallel_degree=1,
        pipeline_parallel_degree=1,
    )
    model_config = build_model_config(
        "30B_mm", seq_len=seq_len, parallelism=parallelism
    )
    return Trainer.Config(
        # ChunkedLossWrapper avoids materializing the full [T, vocab] logits;
        # the soft-cap is in the SoftCappedLinear lm_head, so it is still applied
        # per-chunk.
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        hf_assets_path="./assets/hf/Muse-Glimmer-1.5-30B",
        tokenizer=MuseGlimmerTokenizer.Config(**MUSE_GLIMMER1_5_30B_SPECIAL_TOKENS),
        model=model_config,
        # The released image and video processor, not the debug pixel budget.
        vision_processor=VisionProcessor.Config(
            **MUSE_GLIMMER1_5_30B_VISION_PROCESSOR_KWARGS
        ),
        dataloader=_muse_glimmer_mm_dataloader("cc12m"),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=3e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=200),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=1 * model_config.max_context_length,
            steps=1000,
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=FullActivationRematConfig(),
    )
