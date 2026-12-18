# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Glimmer 1.5 video invariants that would otherwise break silently, at both
compression ratios (2x2 and 4x4 pool): where the pool sits relative to the pixel
shuffle, the video resize unit that keeps placeholder counts equal to the
model's bank rows, and that a batch mixing images and videos gives each
modality the same embeddings as encoding it alone."""

import unittest

import torch
import torch.nn.functional as F
from torch import nn
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.models.muse_glimmer1_5 import (
    build_model_config,
    MUSE_GLIMMER1_5_30B_SPECIAL_TOKENS,
    MUSE_GLIMMER1_5_30B_VISION_PROCESSOR_KWARGS,
)
from torchtitan.models.muse_glimmer1_5.model import (
    _num_vision_bank_rows,
    _pool_merged_video_tokens,
    MuseGlimmer15MultimodalModel,
)
from torchtitan.models.muse_glimmer1_5.video import (
    MAX_VIDEO_FRAME_TOKENS,
    MuseGlimmerVideoResize,
    render_video_placeholders,
)


def _pixel_shuffle(x_THWD: torch.Tensor, factor: int) -> torch.Tensor:
    """Each ``factor x factor`` block -> one row, channel ``d * factor**2 + k``."""
    t, h, w, d = x_THWD.shape
    return (
        x_THWD.view(t, h // factor, factor, w // factor, factor, d)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(-1, d * factor * factor)
    )


class _PerFrameEncoder(nn.Module):
    """CPU stand-in for the NaViT encoder, whose attention is Flash-only: a patch
    embedding, then the per-frame 2x2 pixel shuffle. As in the real encoder, each
    frame's output rows depend only on that frame."""

    def __init__(self, conv1_linear: nn.Module, downsample_factor: int) -> None:
        super().__init__()
        self.conv1_linear = conv1_linear
        self.downsample_factor = downsample_factor

    def forward(
        self, pixels_NP: torch.Tensor, *, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        x_ND = self.conv1_linear(pixels_NP)
        merged, offset = [], 0
        for t, h, w in grid_thw.tolist():
            frames_THWD = x_ND[offset : offset + t * h * w].view(t, h, w, -1)
            merged.append(_pixel_shuffle(frames_THWD, self.downsample_factor))
            offset += t * h * w
        return torch.cat(merged)


class _VisionPath(nn.Module):
    """The multimodal model's vision path (its real ``_check_vision_grids``,
    ``_vision_bank`` and ``_prepare_multimodal_embeds``) with the real adapter,
    projection and norm, but without the decoder, whose attention also needs Flash."""

    _check_vision_grids = MuseGlimmer15MultimodalModel._check_vision_grids
    _vision_bank = MuseGlimmer15MultimodalModel._vision_bank
    _prepare_multimodal_embeds = MuseGlimmer15MultimodalModel._prepare_multimodal_embeds

    def __init__(self, config: MuseGlimmer15MultimodalModel.Config) -> None:
        super().__init__()
        self.video_pool_size = config.video_pool_size
        self.vision_encoder = _PerFrameEncoder(
            config.vision_encoder.conv1_linear.build(),
            config.vision_encoder.downsample_factor,
        )
        self.vision_adapter = config.vision_adapter.build()
        self.vision_projection = config.vision_projection.build()
        self.perception_emb_norm = config.perception_emb_norm.build()
        with torch.no_grad():
            for param in self.parameters():
                param.normal_(std=0.02)


class _Tokens:
    video_token = MUSE_GLIMMER1_5_30B_SPECIAL_TOKENS["video_token"]
    video_start_token = MUSE_GLIMMER1_5_30B_SPECIAL_TOKENS["video_start_token"]
    video_frame_separator_token = MUSE_GLIMMER1_5_30B_SPECIAL_TOKENS[
        "video_frame_separator_token"
    ]
    video_end_token = MUSE_GLIMMER1_5_30B_SPECIAL_TOKENS["video_end_token"]


class GlimmerVideoTest(unittest.TestCase):
    def test_pool_precedes_pixel_shuffle(self) -> None:
        # Two videos with non-square patch grids, as (t, h, w) patches.
        torch.manual_seed(0)
        grids = torch.tensor([[2, 8, 16], [1, 16, 8]])
        frames = [torch.randn(t, h, w, 16) for t, h, w in grids.tolist()]
        shuffled = torch.cat([_pixel_shuffle(f, 2) for f in frames])
        for pool in (2, 4):  # compression ratios 4 and 16
            with self.subTest(pool=pool):
                expected = torch.cat(
                    [
                        _pixel_shuffle(
                            F.avg_pool2d(f.permute(0, 3, 1, 2), pool).permute(
                                0, 2, 3, 1
                            ),
                            2,
                        )
                        for f in frames
                    ]
                )
                actual = _pool_merged_video_tokens(
                    shuffled, grids.tolist(), merge=2, pool=pool
                )
                torch.testing.assert_close(actual, expected)
        # Pooling merged tokens after the shuffle (the pre-1.5 placement) is a
        # different result.
        post_shuffle = torch.cat(
            [
                F.avg_pool2d(
                    _pixel_shuffle(f, 2)
                    .view(t, h // 2, w // 2, -1)
                    .permute(0, 3, 1, 2),
                    2,
                )
                .permute(0, 2, 3, 1)
                .reshape(-1, 64)
                for f, (t, h, w) in zip(frames, grids.tolist())
            ]
        )
        pre_shuffle = _pool_merged_video_tokens(
            shuffled, grids.tolist(), merge=2, pool=2
        )
        self.assertFalse(torch.allclose(post_shuffle, pre_shuffle))

    def test_video_resize_matches_bank_rows(self) -> None:
        # 3 frames of 360x640, at each compression ratio:
        # ratio 4 -> 6x11 tiles of 56 px, ratio 16 -> 3x5 tiles of 112 px
        # (closest aspect ratio under 256 tiles).
        frames = torch.zeros(3, 360, 640, 3, dtype=torch.uint8)
        for ratio, pool, pixels_hw, grid in (
            (4, 2, (336, 616), [2, 24, 44]),
            (16, 4, (336, 560), [2, 24, 40]),
        ):
            with self.subTest(ratio=ratio):
                processor = VisionProcessor.Config(
                    **{
                        **MUSE_GLIMMER1_5_30B_VISION_PROCESSOR_KWARGS,
                        "video_resize": MuseGlimmerVideoResize.Config(
                            max_image_tokens=MAX_VIDEO_FRAME_TOKENS,
                            compression_ratio=ratio,
                        ),
                    }
                ).build()
                pixels, grid_thw = processor.resize_and_normalize_video(frames)
                self.assertEqual(tuple(pixels.shape), (3, *pixels_hw, 3))
                self.assertEqual(grid_thw.tolist(), grid)
                text = render_video_placeholders(
                    grid_thw,
                    [0.0, 0.5, 1.0],
                    spatial_merge_size=2,
                    temporal_patch_size=2,
                    pool_size=pool,
                    tokenizer=_Tokens,
                )
                self.assertEqual(
                    text.count("<|video|>"),
                    _num_vision_bank_rows([grid_thw.tolist()], merge=2, pool=pool),
                )
                self.assertTrue(text.startswith("<|vid_start|>Time: 0.0s<|video|>"))
                self.assertIn("<|vid_frame_separator|>Time: 1.0s<|video|>", text)

    def test_mixed_images_and_videos_match_separate(self) -> None:
        # Images first in the encoder input, videos last, then split, pool and
        # bank split: a wrong split point, pooling image rows, or a swapped
        # bank changes the mixed rows relative to each modality alone.
        torch.manual_seed(0)
        image_grids = torch.tensor([[1, 4, 6], [1, 2, 4]])
        video_grids = torch.tensor([[2, 8, 8]])
        for ratio in (4, 16):
            with self.subTest(ratio=ratio):
                config = build_model_config(
                    "debugmodel_mm", parallelism=ParallelismConfig()
                )
                config.video_compression_ratio = ratio
                model = _VisionPath(config)
                patch_dim = model.vision_encoder.conv1_linear.in_features
                images = (
                    torch.randn(int(image_grids.prod(-1).sum()), patch_dim),
                    image_grids,
                )
                videos = (
                    torch.randn(int(video_grids.prod(-1).sum()), patch_dim),
                    video_grids,
                )

                @torch.no_grad()
                def embed(images=None, videos=None) -> torch.Tensor:
                    # Tokens: image placeholders, then video placeholders.
                    num_image = (
                        0 if images is None else int(images[1].prod(-1).sum()) // 4
                    )
                    num_video = (
                        0
                        if videos is None
                        else int(videos[1].prod(-1).sum()) // (4 * ratio)
                    )
                    positions = torch.arange(num_image + num_video)
                    return model._prepare_multimodal_embeds(
                        torch.zeros(num_image + num_video, config.dim),
                        pixel_values=None if images is None else images[0],
                        grid_thw=None if images is None else images[1],
                        pixel_values_videos=None if videos is None else videos[0],
                        grid_thw_videos=None if videos is None else videos[1],
                        image_vision_bank_indices_T=torch.where(
                            positions < num_image, positions, -1
                        ),
                        video_vision_bank_indices_T=torch.where(
                            positions >= num_image, positions - num_image, -1
                        ),
                    )

                mixed = embed(images, videos)
                images_alone = embed(images=images)
                videos_alone = embed(videos=videos)
                self.assertEqual(
                    mixed.shape[0], images_alone.shape[0] + videos_alone.shape[0]
                )
                torch.testing.assert_close(mixed[: images_alone.shape[0]], images_alone)
                torch.testing.assert_close(mixed[images_alone.shape[0] :], videos_alone)
