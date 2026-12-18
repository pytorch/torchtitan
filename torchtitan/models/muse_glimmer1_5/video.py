# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer 1.5 video preprocessing (CPU, per sample).

1. ``sample_frame_indices``: frames at 2 fps, at most 600, an even count.
2. ``MuseGlimmerVideoResize``: resize frames to whole 56-px tiles (112 px at
   compression ratio 16), at most 256 LLM tokens per frame pair.
3. ``render_video_placeholders``: one timestamped run of ``<|video|>`` per frame
   pair::

       <|vid_start|>Time: 0.0s<|video|><|video|><|vid_frame_separator|>
       Time: 1.0s<|video|><|video|><|vid_end|>

``process_video_text_sample`` runs steps 2 and 3 and adds the caption.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast, Literal

import torch

from torchtitan.components.data.multimodal.vision_processor import (
    MuseGlimmerPatchGridResize,
    VisionProcessor,
)
from torchtitan.components.loss import IGNORE_INDEX

from .tokenizer import MuseGlimmerTokenizer

# Released Glimmer 1.5 video processor settings.
VIDEO_SAMPLE_FPS = 2.0
MAX_VIDEO_FRAMES = 600
MAX_VIDEO_FRAME_TOKENS = 256


class MuseGlimmerVideoResize(MuseGlimmerPatchGridResize):
    """``MuseGlimmerPatchGridResize`` on ``patch * merge * pool`` tiles.

    ``max_image_tokens`` caps the tiles per frame, which are the LLM tokens per
    frame pair after the ``pool x pool`` average pool.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MuseGlimmerPatchGridResize.Config):
        # Must match ``MuseGlimmer15MultimodalModel.Config.video_compression_ratio``;
        # the model checks the placeholder count against it.
        compression_ratio: Literal[4, 16] = 4

        def __post_init__(self) -> None:
            super(MuseGlimmerVideoResize.Config, self).__post_init__()
            if self.compression_ratio not in (4, 16):
                raise ValueError(
                    f"compression_ratio must be 4 or 16, got {self.compression_ratio}"
                )

        @property
        def pool_size(self) -> int:
            return math.isqrt(self.compression_ratio)

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.pool_size = config.pool_size

    def __call__(
        self, height: int, width: int, *, patch_size: int, merge_size: int
    ) -> tuple[int, int, int, int]:
        return super().__call__(
            height,
            width,
            patch_size=patch_size,
            merge_size=merge_size * self.pool_size,
        )


def sample_frame_indices(
    total_num_frames: int, video_fps: float, *, temporal_patch_size: int
) -> list[int]:
    """Uniformly sample at ``VIDEO_SAMPLE_FPS``, at most ``MAX_VIDEO_FRAMES``
    frames, a multiple of ``temporal_patch_size``.

    Example: a 10 s clip at 30 fps (300 frames) -> 20 indices from 0 to 299.

    NOTE: no caller yet. The synthetic video fixtures are a few frames each and
    are used as already sampled; datasets of real clips call this before
    ``process_video_text_sample``. Matches the 1.5 reference's frame sampling,
    including the 600-frame cap.
    """
    num_frames = int(total_num_frames * VIDEO_SAMPLE_FPS / video_fps)
    num_frames = min(
        max(temporal_patch_size, num_frames), MAX_VIDEO_FRAMES, total_num_frames
    )
    num_frames = max(
        temporal_patch_size, num_frames // temporal_patch_size * temporal_patch_size
    )
    # float64 then truncate, as np.linspace(..., dtype=int) in the reference.
    return (
        torch.linspace(0, total_num_frames - 1, num_frames, dtype=torch.float64)
        .long()
        .tolist()
    )


def render_video_placeholders(
    grid_thw: torch.Tensor,
    timestamps: Sequence[float],
    *,
    spatial_merge_size: int,
    temporal_patch_size: int,
    pool_size: int,
    tokenizer: MuseGlimmerTokenizer,
) -> str:
    """Placeholder text for one video with patch grid ``grid_thw`` ``[T, H, W]``.

    ``timestamps`` are the seconds of each sampled frame; each frame pair is
    labeled with the time of its first frame.
    """
    num_frame_pairs, grid_h, grid_w = (int(size) for size in grid_thw)
    tokens_per_frame_pair = grid_h * grid_w // (spatial_merge_size * pool_size) ** 2
    pair_times = list(timestamps[::temporal_patch_size])[:num_frame_pairs]
    if len(pair_times) != num_frame_pairs:
        raise ValueError(
            f"{len(timestamps)} timestamps cannot label {num_frame_pairs} frame pairs"
        )
    video_token = cast(
        str,
        tokenizer.video_token,  # pyrefly: ignore [missing-attribute]
    )
    video_start_token = cast(
        str,
        tokenizer.video_start_token,  # pyrefly: ignore [missing-attribute]
    )
    video_frame_separator_token = cast(
        str,
        tokenizer.video_frame_separator_token,  # pyrefly: ignore [missing-attribute]
    )
    video_end_token = cast(
        str,
        tokenizer.video_end_token,  # pyrefly: ignore [missing-attribute]
    )
    runs = [
        f"Time: {time:.1f}s" + video_token * tokens_per_frame_pair
        for time in pair_times
    ]
    return video_start_token + video_frame_separator_token.join(runs) + video_end_token


def process_video_text_sample(
    text: str,
    frames: torch.Tensor,
    timestamps: Sequence[float],
    tokenizer: MuseGlimmerTokenizer,
    vision_processor: VisionProcessor,
) -> dict[str, Any] | None:
    """Turn sampled uint8 ``(T, H, W, C)`` frames and a caption into one sample.

    The caption follows the video and is the only loss target: the timestamps and
    placeholders are masked.
    """
    config = vision_processor.config
    if not isinstance(config.video_resize, MuseGlimmerVideoResize.Config):
        raise ValueError(
            "Muse Glimmer video needs VisionProcessor.Config.video_resize to be a "
            f"MuseGlimmerVideoResize.Config, got {type(config.video_resize).__name__}"
        )
    pixels_THWC, grid_thw = vision_processor.resize_and_normalize_video(frames)
    video_text = render_video_placeholders(
        grid_thw,
        timestamps,
        spatial_merge_size=config.spatial_merge_size,
        temporal_patch_size=config.temporal_patch_size,
        pool_size=config.video_resize.pool_size,
        tokenizer=tokenizer,
    )
    tokens = tokenizer.encode(video_text + text + cast(str, tokenizer.eos_token))
    if len(tokens) < 2:
        return None
    input_ids = torch.tensor(tokens[:-1])
    labels = torch.tensor(tokens[1:])
    # Targets up to and including <|vid_end|> are video, not caption.
    video_end_id = cast(
        int,
        tokenizer.video_end_id,  # pyrefly: ignore [missing-attribute]
    )
    video_end = tokens.index(video_end_id)
    labels[:video_end] = IGNORE_INDEX
    return {
        "input_ids": input_ids,
        "labels": labels,
        "positions": torch.arange(len(input_ids)),
        "pixel_values_videos": [pixels_THWC],
    }


__all__ = [
    "MAX_VIDEO_FRAME_TOKENS",
    "MAX_VIDEO_FRAMES",
    "MuseGlimmerVideoResize",
    "VIDEO_SAMPLE_FPS",
    "process_video_text_sample",
    "render_video_placeholders",
    "sample_frame_indices",
]
