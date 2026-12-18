# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from typing import ClassVar

from torchtitan.components.tokenizer import MultiModalTokenizer


class MuseGlimmerTokenizer(MultiModalTokenizer):
    """Adds the tokens that frame Glimmer's timestamped video placeholders
    (see ``video.render_video_placeholders``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(MultiModalTokenizer.Config):
        video_start_token: str
        video_frame_separator_token: str
        video_end_token: str

    TOKEN_FIELDS: ClassVar[tuple[str, ...]] = (
        *MultiModalTokenizer.TOKEN_FIELDS,
        "video_start",
        "video_frame_separator",
        "video_end",
    )
    LOSS_MASK_TOKEN_FIELDS: ClassVar[tuple[str, ...]] = (
        *MultiModalTokenizer.LOSS_MASK_TOKEN_FIELDS,
        "video_start",
        "video_frame_separator",
        "video_end",
    )

    video_start_token: str
    video_start_id: int
    video_frame_separator_token: str
    video_frame_separator_id: int
    video_end_token: str
    video_end_id: int


__all__ = ["MuseGlimmerTokenizer"]
