# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek ViT and its padded 3x3 unshuffle aligner.

T: visual patches, D: vision width, C: (row, column) coordinates,
V: aligned visual tokens, H/W: patch rows/columns of one image.
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn.functional as F

from torchtitan.distributed.spmd_types import disable_dense_sp
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.vision_encoder import (
    create_block_diagonal_varlen_metadata,
    get_packed_vision_grids,
    VisionTransformerBlock as BaseVisionTransformerBlock,
)


class VisionTransformerBlock(BaseVisionTransformerBlock):
    """The common pre-norm ViT block with DeepSeek's gated MLP."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseVisionTransformerBlock.Config):
        mlp: DenseFeedForward.Config  # pyrefly: ignore [bad-override]


def _patch_coordinates(grid_hw, *, device) -> torch.Tensor:
    """Row-major ``(row, column)`` coordinates of every packed patch."""
    coordinates = []
    for height, width in grid_hw:
        rows, columns = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        coordinates.append(torch.stack((rows, columns), -1).flatten(0, 1))
    return torch.cat(coordinates)


class Aligner(Module):
    """Pad each image grid to a multiple of 3, merge 3x3 patches, then project."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        downsample_ratio: int
        w1: Linear.Config
        w2: Linear.Config

        def build_flops_estimator(self, aligner: "Aligner") -> FlopsEstimator:
            token_flops = active_parameter_flops_per_token(aligner)
            ratio = self.downsample_ratio

            def estimate(input_dict) -> int:
                return token_flops * sum(
                    -(-height // ratio) * -(-width // ratio)
                    for _, height, width in get_packed_vision_grids(input_dict)
                )

            return estimate

    def __init__(self, config: Config):
        super().__init__()
        self.ratio = config.downsample_ratio
        self.w1, self.w2 = config.w1.build(), config.w2.build()

    def forward(self, patches_TD, *, grid_hw):
        outputs, offset = [], 0
        for height, width in grid_hw:
            image_DHW = (
                patches_TD[offset : offset + height * width]
                .view(height, width, -1)
                .permute(2, 0, 1)
            )
            offset += height * width
            image_DHW = F.pad(
                image_DHW, (0, -width % self.ratio, 0, -height % self.ratio)
            )
            # unfold is channel-major, matching the checkpoint's w1 column order.
            merged_VD = (
                F.unfold(image_DHW[None], self.ratio, stride=self.ratio)
                .squeeze(0)
                .transpose(0, 1)
            )
            outputs.append(self.w2(F.gelu(self.w1(merged_VD))))
        return torch.cat(outputs)


class VisionEncoder(Module):
    """Patch embedding, ViT blocks with two-axis RoPE, RMSNorm, and the aligner.

    The aligner lives inside the encoder so FSDP and remat treat the whole
    image path as one encoder.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        patch_embed: Linear.Config
        layers: list[VisionTransformerBlock.Config]
        norm: RMSNorm.Config
        aligner: Aligner.Config

        def build_flops_estimator(self, encoder: "VisionEncoder") -> FlopsEstimator:
            patch_flops = active_parameter_flops_per_token(
                encoder.patch_embed
            ) + active_parameter_flops_per_token(encoder.layers)
            pair_flops = sum(
                layer.attn.flops_per_query_key_pair() for layer in self.layers
            )

            aligner_estimate = self.aligner.build_flops_estimator(encoder.aligner)

            def estimate(input_dict) -> int:
                total = aligner_estimate(input_dict)
                for _, height, width in get_packed_vision_grids(input_dict):
                    patches = height * width
                    total += patch_flops * patches + pair_flops * patches**2
                return total

            return estimate

    def __init__(self, config: Config):
        super().__init__()
        self.patch_embed = config.patch_embed.build()
        self.layers = ModuleList([layer.build() for layer in config.layers])
        self.norm = config.norm.build()
        self.aligner = config.aligner.build()

    def forward(self, patches_TD, *, grid_hw):
        """Return aligned visual tokens for row-major packed image grids."""
        return self.aligner(self.encode(patches_TD, grid_hw=grid_hw), grid_hw=grid_hw)

    # Vision activations are never sequence-sharded, so they stay TP-invariant.
    @disable_dense_sp()
    def encode(self, patches_TD, *, grid_hw):
        """Return the normalized ViT features before the aligner."""
        if sum(height * width for height, width in grid_hw) != patches_TD.size(0):
            raise ValueError("Vision grid sizes must match the packed patch count.")
        # Coordinates and attention metadata are blackboxed from typechecking.
        with spmd.no_typecheck():
            positions_TC = _patch_coordinates(grid_hw, device=patches_TD.device)
            lengths = torch.tensor(
                [height * width for height, width in grid_hw],
                device=patches_TD.device,
            )
            attention_mask = create_block_diagonal_varlen_metadata(
                lengths,
                max_segment_length=max(height * width for height, width in grid_hw),
            )
        hidden_TD = self.patch_embed(patches_TD)
        for block in self.layers:
            hidden_TD = block(
                hidden_TD, positions=positions_TC, attention_mask=attention_mask
            )
        return self.norm(hidden_TD)
