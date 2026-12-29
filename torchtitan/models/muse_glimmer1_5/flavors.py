# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer 1.5 model flavors: the Muse Glimmer flavors, with video for the
multimodal ones."""

from dataclasses import fields, replace
from typing import Any

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.muse_glimmer.flavors import (
    MODEL_FLAVORS as _MUSE_GLIMMER_FLAVORS,
    MUSE_GLIMMER_30B_SPECIAL_TOKENS,
    MUSE_GLIMMER_30B_VISION_PROCESSOR_KWARGS,
    MUSE_GLIMMER_DEBUG_SPECIAL_TOKENS,
    MUSE_GLIMMER_DEBUG_VISION_PROCESSOR_KWARGS,
)
from torchtitan.models.muse_glimmer.model import (
    MuseGlimmerModel,
    MuseGlimmerMultimodalModel,
)

from .model import MuseGlimmer15MultimodalModel
from .video import MAX_VIDEO_FRAME_TOKENS, MuseGlimmerVideoResize

__all__ = [
    "MUSE_GLIMMER1_5_30B_SPECIAL_TOKENS",
    "MUSE_GLIMMER1_5_30B_VISION_PROCESSOR_KWARGS",
    "MUSE_GLIMMER1_5_DEBUG_SPECIAL_TOKENS",
    "MUSE_GLIMMER1_5_DEBUG_VISION_PROCESSOR_KWARGS",
    "MODEL_FLAVORS",
    "MuseGlimmer15MultimodalModel",
    "MuseGlimmerModel",
    "build_model_config",
]


# The debug tokenizer asset (``./tests/assets/tokenizer``) defines these (IDs
# 2016-2018, < debugmodel_mm's vocab_size=2048) as stand-ins for the released
# ``<|vid_start|>``, ``<|vid_frame_separator|>`` and ``<|vid_end|>``.
MUSE_GLIMMER1_5_DEBUG_SPECIAL_TOKENS = {
    **MUSE_GLIMMER_DEBUG_SPECIAL_TOKENS,
    "video_start_token": "<|media_begin|>",
    "video_frame_separator_token": "<|media_pad|>",
    "video_end_token": "<|media_end|>",
}

MUSE_GLIMMER1_5_30B_SPECIAL_TOKENS = {
    **MUSE_GLIMMER_30B_SPECIAL_TOKENS,
    "video_start_token": "<|vid_start|>",
    "video_frame_separator_token": "<|vid_frame_separator|>",
    "video_end_token": "<|vid_end|>",
}

MUSE_GLIMMER1_5_DEBUG_VISION_PROCESSOR_KWARGS: dict[str, Any] = {
    **MUSE_GLIMMER_DEBUG_VISION_PROCESSOR_KWARGS,
    "video_resize": MuseGlimmerVideoResize.Config(max_image_tokens=4),
}

# The released Muse Glimmer 1.5 processor: the Muse Glimmer image processor, plus
# 56-px tiles up to 256 LLM tokens per video frame pair.
MUSE_GLIMMER1_5_30B_VISION_PROCESSOR_KWARGS: dict[str, Any] = {
    **MUSE_GLIMMER_30B_VISION_PROCESSOR_KWARGS,
    "video_resize": MuseGlimmerVideoResize.Config(
        max_image_tokens=MAX_VIDEO_FRAME_TOKENS
    ),
}


# The text decoder is unchanged in 1.5, so the text-only flavors are Muse
# Glimmer's as is; build_model_config adds video to the multimodal ones.
MODEL_FLAVORS = {
    name: _MUSE_GLIMMER_FLAVORS[name]
    for name in ("debugmodel", "30B", "debugmodel_mm", "30B_mm")
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
) -> MuseGlimmerModel.Config:
    get_config, max_context_len = MODEL_FLAVORS[flavor]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    config = get_config(
        attn_backend=attn_backend,
        seq_len=context_len,
        parallelism=parallelism,
    )
    if not isinstance(config, MuseGlimmerMultimodalModel.Config):
        return config
    # The Muse Glimmer builders return the 1.0 config class; copy its fields into
    # the 1.5 class, which adds video.
    return MuseGlimmer15MultimodalModel.Config(
        **{
            field.name: getattr(config, field.name)
            for field in fields(config)
            if field.init and field.name != "vision_encoder"
        },
        # 1.5 was trained with raster (ij) vision positions; set here so a change
        # to the Muse Glimmer default does not change 1.5.
        vision_encoder=replace(config.vision_encoder, pos_emb_grid_order="raster"),
    )
