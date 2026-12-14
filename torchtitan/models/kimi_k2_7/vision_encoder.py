# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MoonViT3d vision encoder + multimodal projector for Kimi K2.5.

Reference (SGLang):
https://github.com/sgl-project/sglang/blob/e0c0c0a45cb1bda90392bfa2bba4184f5b0638a0/python/sglang/srt/models/kimi_k25.py

Shape suffixes:
- N = num visual items
- T = total num of packed patches across visual items
- D = vision dim
- M = merged tokens
- K = merged feature dim (kh*kw*D)
- C = two spatial coordinates (row, column)
- A = bicubic taps along one axis
"""

import functools
import operator
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

import spmd_types as spmd
import torch
import torch.nn as nn

from torchtitan.distributed.spmd_types import disable_dense_sp
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common import Linear

from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.common.nn_modules import GELU, LayerNorm, RMSNorm
from torchtitan.models.common.vision_encoder import (
    create_block_diagonal_varlen_metadata,
    get_packed_vision_grids,
    VisionTransformerBlock,
)


class _PatchCoordinates(NamedTuple):
    """Per-patch coordinates in a packed stream of raster-order visual items.

    Each field is a ``(T,)`` integer tensor: the patch's item, its
    ``(frame, row, col)`` within the item, and the item's grid ``(t, h, w)``.
    """

    item: torch.Tensor
    frame: torch.Tensor
    row: torch.Tensor
    col: torch.Tensor
    num_frames: torch.Tensor
    height: torch.Tensor
    width: torch.Tensor


def _packed_patch_coordinates(
    grid_thw_N3: torch.Tensor, *, num_patches: int
) -> _PatchCoordinates:
    """Locate every packed patch: its item and ``(frame, row, col)`` within it.

    Items are packed back to back, ``t * h * w`` patches each, in raster order
    ``(t, h, w)``. The grid stays on the device and ``num_patches``
    (``pixel_values.shape[0]``) sizes every output, so nothing syncs with the
    host and no per-item loop fixes the trace to one image layout.
    """
    num_patches_N = grid_thw_N3.prod(dim=-1)
    item_T = torch.repeat_interleave(num_patches_N, output_size=num_patches)
    item_start_N = torch.cumsum(num_patches_N, dim=0) - num_patches_N
    offset_T = torch.arange(num_patches, device=grid_thw_N3.device)
    if spmd.is_type_checking():
        offset_T = spmd.mutate_type(
            offset_T,
            src={"dp": spmd.R, "tp": spmd.R, "cp": spmd.R},
            dst={"dp": spmd.V, "tp": spmd.I, "cp": spmd.I},
        )
    offset_T = offset_T - item_start_N[item_T]
    num_frames_T, height_T, width_T = grid_thw_N3[item_T].unbind(-1)
    frame_area_T = height_T * width_T
    return _PatchCoordinates(
        item=item_T,
        frame=offset_T // frame_area_T,
        row=offset_T % frame_area_T // width_T,
        col=offset_T % width_T,
        num_frames=num_frames_T,
        height=height_T,
        width=width_T,
    )


def _get_temporal_pos_embed(
    frame_T: torch.Tensor,
    embed_dim: int,
    *,
    base: float = 10000.0,
) -> torch.Tensor:
    """Fixed 1D sinusoidal embeddings of video frame indices.

    Returns ``(len(frame_T), embed_dim)`` float32; the standard 1D sincos formula
    over frame indices.

    Args:
        frame_T: Frame index per patch.
        embed_dim: Embedding width per frame.
        base: Sinusoid base (longest wavelength); the conventional PE constant.
    """
    omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=frame_T.device) / (
        embed_dim / 2.0
    )
    omega = 1.0 / base**omega
    out = torch.outer(frame_T.float(), omega)
    return torch.cat([out.sin(), out.cos()], dim=1)


def _source_coordinate(
    dst_T: torch.Tensor, out_size_T: torch.Tensor, *, in_size: int
) -> torch.Tensor:
    """Source coordinate of output index ``dst_T`` in a resize ``in_size -> out_size_T``.

    PyTorch's ``area_pixel_compute_source_index`` for ``align_corners=False``:
    the output index's center mapped back to the input.
    """
    # One correctly rounded division, as the decompositions' float scale;
    # ``in_size / tensor`` would round a reciprocal and then a product.
    scale_T = torch.full_like(out_size_T, in_size, dtype=torch.float32) / out_size_T
    return scale_T * (dst_T.float() + 0.5) - 0.5


def _cubic_taps(
    dst_T: torch.Tensor, out_size_T: torch.Tensor, *, in_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The 4 border-clamped source indices and Keys cubic weights (``A = -0.75``)."""
    a = -0.75

    def near(x: torch.Tensor) -> torch.Tensor:  # |x| <= 1
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def far(x: torch.Tensor) -> torch.Tensor:  # 1 < |x| < 2
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    src_T = _source_coordinate(dst_T, out_size_T, in_size=in_size)
    lower_T = src_T.floor()
    t_T = src_T - lower_T
    offsets_A = torch.arange(-1, 3, device=dst_T.device)
    index_TA = (lower_T.long().unsqueeze(-1) + offsets_A).clamp(0, in_size - 1)
    weight_TA = torch.stack(
        (far(t_T + 1.0), near(t_T), near(1.0 - t_T), far(2.0 - t_T)), dim=-1
    )
    return index_TA, weight_TA


def _interpolate_pos_embed(
    pos_embed: torch.Tensor,
    *,
    row_T: torch.Tensor,
    col_T: torch.Tensor,
    height_T: torch.Tensor,
    width_T: torch.Tensor,
    mode: Literal["bilinear", "bicubic"],
) -> torch.Tensor:
    """``F.interpolate`` of the position table, read at each patch.

    Computes ``F.interpolate(table, size=(h, w), mode=mode)[row, col]`` for each
    patch's ``(h, w, row, col)`` without a per-resolution loop: each patch
    gathers its own taps. It follows PyTorch's decompositions of
    ``upsample_{bilinear,bicubic}2d`` (``torch._decomp``) op for op, so it is
    bitwise equal to ``F.interpolate`` in deterministic mode and equal up to
    float32 rounding to the CUDA kernels, which contract into FMAs.

    Args:
        pos_embed: ``(height, width, D)`` learnable table.
        row_T, col_T: Patch coordinates within its frame.
        height_T, width_T: The patch's item grid ``(h, w)``.
        mode: ``"bilinear"`` or ``"bicubic"`` (``align_corners=False``).

    Returns:
        ``(T, D)`` float32 position embeddings.
    """
    height, width, _ = pos_embed.shape
    table_HWD = pos_embed.float()
    if mode == "bilinear":
        corners = []
        for dst_T, size_T, in_size in (
            (row_T, height_T, height),
            (col_T, width_T, width),
        ):
            src_T = _source_coordinate(dst_T, size_T, in_size=in_size).clamp(min=0)
            lower_T = src_T.long()
            upper_T = (lower_T + 1).clamp(max=in_size - 1)
            corners.append((lower_T, upper_T, (src_T - lower_T).unsqueeze(-1)))
        (top_T, bottom_T, row_frac_T1), (left_T, right_T, col_frac_T1) = corners

        def lerp(
            start: torch.Tensor, end: torch.Tensor, weight: torch.Tensor
        ) -> torch.Tensor:
            return start + (end - start) * weight

        # Along the width first, then the height.
        upper_TD = lerp(
            table_HWD[top_T, left_T], table_HWD[top_T, right_T], col_frac_T1
        )
        lower_TD = lerp(
            table_HWD[bottom_T, left_T], table_HWD[bottom_T, right_T], col_frac_T1
        )
        return lerp(upper_TD, lower_TD, row_frac_T1)

    row_index_TA, row_weight_TA = _cubic_taps(row_T, height_T, in_size=height)
    col_index_TA, col_weight_TA = _cubic_taps(col_T, width_T, in_size=width)
    # Along the width first, then the height; each a left-to-right sum.
    rows = [
        functools.reduce(
            operator.add,
            (
                table_HWD[row_index_TA[:, i], col_index_TA[:, j]]
                * col_weight_TA[:, j, None]
                for j in range(4)
            ),
        )
        for i in range(4)
    ]
    return functools.reduce(
        operator.add,
        (row_TD * row_weight_TA[:, i, None] for i, row_TD in enumerate(rows)),
    )


def _compute_learned_pos_embeds(
    pos_embed: torch.Tensor,
    coords: _PatchCoordinates,
    interpolation_mode: Literal["bilinear", "bicubic"],
) -> torch.Tensor:
    """Interpolated learnable 2D spatial pos-emb + fixed sinusoidal temporal.

    The learnable ``(height, width, dim)`` spatial table is interpolated to each
    item's ``(h, w)`` patch grid. Video patches (``t > 1``) add a fixed 1D
    sinusoidal embedding of their frame index (``_get_temporal_pos_embed``).

    Args:
        pos_embed: (height, width, dim) learnable spatial position table.
        coords: From ``_packed_patch_coordinates``.
        interpolation_mode: ``F.interpolate`` mode it reproduces.

    Returns:
        ``(T, dim)`` packed position embeddings.
    """
    pos_TD = _interpolate_pos_embed(
        pos_embed,
        row_T=coords.row,
        col_T=coords.col,
        height_T=coords.height,
        width_T=coords.width,
        mode=interpolation_mode,
    ).to(pos_embed.dtype)
    temporal_TD = _get_temporal_pos_embed(coords.frame, pos_embed.shape[-1])
    is_video_T1 = (coords.num_frames > 1).unsqueeze(-1)
    return pos_TD + torch.where(is_video_T1, temporal_TD, 0.0).to(pos_TD.dtype)


def _tpool_patch_merger(
    hidden_TD: torch.Tensor,
    coords: _PatchCoordinates,
    *,
    grid_thw_N3: torch.Tensor,
    merge_kernel_size: tuple[int, int],
) -> torch.Tensor:
    """Temporal mean pooling + spatial merge over packed visual items.

    Each patch adds into the slot ``merged token * kh * kw + its offset in the
    kh x kw kernel``; merged tokens follow item order, raster order within an
    item. Dividing a slot by its patch count, the item's frame count, gives the
    temporal mean; viewing the slots as ``(T / (kh*kw), kh*kw*D)``
    concatenates each merged token's ``kh x kw`` neighbors along the feature
    axis.

    Args:
        hidden_TD: ``(T, D)`` packed patch features.
        coords: From ``_packed_patch_coordinates``.
        grid_thw_N3: ``(N, 3)`` patch counts ``[t, h, w]`` per item.
        merge_kernel_size: ``(kh, kw)`` spatial merge factors.

    Returns:
        ``(T / (kh*kw), kh*kw*D)`` merged tokens, ``(h/kh) * (w/kw)`` per item.
        Pooling ``t > 1`` frames leaves the trailing rows zero.
    """
    num_patches, d_model = hidden_TD.shape
    kh, kw = merge_kernel_size
    num_merged_N = (grid_thw_N3[:, 1] // kh) * (grid_thw_N3[:, 2] // kw)
    merged_start_N = torch.cumsum(num_merged_N, dim=0) - num_merged_N
    row_T, col_T = coords.row, coords.col
    merged_token_T = (
        merged_start_N[coords.item] + row_T // kh * (coords.width // kw) + col_T // kw
    )
    slot_T = merged_token_T * (kh * kw) + row_T % kh * kw + col_T % kw

    hidden_fp32_TD = hidden_TD.float()
    summed_TD = torch.zeros_like(hidden_fp32_TD).index_add(0, slot_T, hidden_fp32_TD)
    num_frames_T = torch.zeros(
        num_patches, dtype=torch.float32, device=hidden_TD.device
    ).index_add(0, slot_T, torch.ones_like(slot_T, dtype=torch.float32))
    pooled_TD = summed_TD / num_frames_T.clamp(min=1).unsqueeze(-1)
    return pooled_TD.to(hidden_TD.dtype).view(-1, kh * kw * d_model)


class VisionProjector(Module):
    """Project merged vision features to the language-model hidden size.

    Applies a per-patch LayerNorm (on ``vt_hidden_size``), then a 2-layer MLP
    over the concatenated spatial-merge features. This is a unimodal vision
    projection head; the cross-modal fusion (scattering these features into the
    text sequence) happens later in the model, not here.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        vt_hidden_size: int
        merged_dim: int
        pre_norm: LayerNorm.Config
        linear_1: Linear.Config
        linear_2: Linear.Config
        act_fn: GELU.Config = field(default_factory=GELU.Config)

    def __init__(self, config: Config):
        super().__init__()
        self.vt_hidden_size = config.vt_hidden_size
        self.merged_dim = config.merged_dim
        self.pre_norm = config.pre_norm.build()
        self.linear_1 = config.linear_1.build()
        self.linear_2 = config.linear_2.build()
        self.act_fn = config.act_fn.build()

    def forward(self, merged_MK: torch.Tensor) -> torch.Tensor:
        """Project packed merged tokens ``(M, kh*kw*vt_hidden_size)``.

        The pre-norm runs per-patch on ``vt_hidden_size``; the merged kernel
        features are then flattened for the projection MLP.
        """
        num_merged_tokens = merged_MK.shape[0]
        x = merged_MK.view(num_merged_tokens, -1, self.vt_hidden_size)
        x = self.pre_norm(x).view(num_merged_tokens, self.merged_dim)
        x = self.linear_1(x)
        x = self.act_fn(x)
        return self.linear_2(x)


class MoonViTEncoder(Module):
    """MoonViT3d vision tower + multimodal projector."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_layers: int
        merge_kernel_size: list[int]

        # Learnable 2D spatial position table, shape (height, width, dim).
        init_pos_emb_height: int
        init_pos_emb_width: int
        interpolation_mode: Literal["bilinear", "bicubic"]

        # Sub-modules.
        patch_embed_proj: Linear.Config
        block: VisionTransformerBlock.Config
        final_norm: LayerNorm.Config | RMSNorm.Config
        projector: Module.Config

        def __post_init__(self) -> None:
            # Explicit parent: slots dataclasses can't use zero-arg super().
            Module.Config.__post_init__(self)
            if self.interpolation_mode not in ("bilinear", "bicubic"):
                raise ValueError(
                    "MoonViT interpolation_mode must be 'bilinear' or 'bicubic', "
                    f"got {self.interpolation_mode!r}."
                )

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        kernel_h, kernel_w = config.merge_kernel_size
        self.merge_kernel_size = (kernel_h, kernel_w)
        self.interpolation_mode = config.interpolation_mode

        self.patch_embed = config.patch_embed_proj.build()
        # Learnable 2D spatial position table.
        self.pos_embed = nn.Parameter(
            torch.empty(
                config.init_pos_emb_height, config.init_pos_emb_width, config.dim
            )
        )
        self.layers = ModuleDict(
            {str(idx): config.block.build() for idx in range(config.num_layers)}
        )
        self.final_norm = config.final_norm.build()
        self.projector = config.projector.build()

    # Vision activations are never sequence-sharded, so they stay TP-invariant.
    @disable_dense_sp()
    def forward(
        self,
        pixel_values: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Encode packed image or video patches.

        Args:
            pixel_values: ``(T, patch_dim)`` packed patches.
            grid_thw: ``(N, 3)`` patch counts ``[t, h, w]`` per item.

        Returns:
            ``(T / (kh*kw), text_hidden_size)`` projected merged tokens in item
            order, ``(h/kh) * (w/kw)`` per item. With videos, the rows after the
            last item's are unused (see ``_tpool_patch_merger``).

        Each item's ``(h, w)`` must be divisible by ``merge_kernel_size`` and its
        patches must arrive in raster order ``(t, h, w)`` (both contracts are
        dataloader-guaranteed and checked below). Every shape derives from
        ``pixel_values.shape[0]``, and the grid stays on the device: no host
        sync and no per-item loop, so one trace serves any image layout.
        """
        kh, kw = self.merge_kernel_size
        num_patches = pixel_values.shape[0]
        # TODO: torch._assert_async is private; switch to a public
        # device-side assert once PyTorch has one.
        torch._assert_async(
            grid_thw.prod(dim=-1).sum() == num_patches,
            "pixel_values and grid_thw describe different patch counts",
        )
        torch._assert_async(
            ((grid_thw[:, 1] % kh == 0) & (grid_thw[:, 2] % kw == 0)).all(),
            f"grid_thw has a grid indivisible by merge_kernel_size {(kh, kw)}",
        )
        coords = _packed_patch_coordinates(grid_thw, num_patches=num_patches)

        learned_pos_TD = _compute_learned_pos_embeds(
            self.pos_embed, coords, self.interpolation_mode
        )
        x = self.patch_embed(pixel_values) + learned_pos_TD
        positions_TC = torch.stack((coords.row, coords.col), dim=-1)

        # Attention metadata creation is blackboxed from typechecking. The
        # packed length bounds every item's, so it serves as the maximum.
        with spmd.no_typecheck():
            attention_mask = create_block_diagonal_varlen_metadata(
                grid_thw.prod(dim=-1), max_segment_length=num_patches
            )

        for block in self.layers.values():
            x = block(
                x,
                positions=positions_TC,
                attention_mask=attention_mask,
            )

        x = self.final_norm(x)

        # Temporal pool + spatial merge, then project to the LLM hidden size.
        merged = _tpool_patch_merger(
            x,
            coords,
            grid_thw_N3=grid_thw,
            merge_kernel_size=self.merge_kernel_size,
        )
        return self.projector(merged)


class KimiK25VisionEncoder(MoonViTEncoder):
    """MoonViT3d vision tower + multimodal projector for Kimi K2.5."""

    @dataclass(kw_only=True, slots=True)
    class Config(MoonViTEncoder.Config):
        dim: int = 1152
        num_layers: int = 27
        num_heads: int = 16

        patch_size: int = 14
        in_channels: int = 3
        merge_kernel_size: list[int] = field(default_factory=lambda: [2, 2])
        text_hidden_size: int = 7168

        init_pos_emb_height: int = 64
        init_pos_emb_width: int = 64
        interpolation_mode: Literal["bilinear", "bicubic"] = "bicubic"

        final_norm: LayerNorm.Config  # pyrefly: ignore [bad-override]
        projector: VisionProjector.Config  # pyrefly: ignore [bad-override]

        def build_flops_estimator(
            self,
            encoder: "KimiK25VisionEncoder",
        ) -> FlopsEstimator:
            input_patch_flops = sum(
                active_parameter_flops_per_token(module)
                for module in (
                    encoder.patch_embed,
                    encoder.layers,
                    encoder.final_norm,
                )
            )
            spatial_patch_flops = active_parameter_flops_per_token(
                encoder.projector.pre_norm
            )
            output_token_flops = sum(
                active_parameter_flops_per_token(module)
                for module in (
                    encoder.projector.linear_1,
                    encoder.projector.linear_2,
                )
            )
            attention_pair_flops = (
                self.num_layers * self.block.attn.flops_per_query_key_pair()
            )
            merge_h, merge_w = self.merge_kernel_size

            def estimate(input_dict) -> int:
                total_flops = 0
                for temporal, grid_h, grid_w in get_packed_vision_grids(input_dict):
                    num_spatial_patches = grid_h * grid_w
                    num_input_patches = temporal * num_spatial_patches
                    num_output_tokens = (grid_h // merge_h) * (grid_w // merge_w)
                    total_flops += (
                        num_input_patches * input_patch_flops
                        + num_spatial_patches * spatial_patch_flops
                        + num_output_tokens * output_token_flops
                        + num_input_patches**2 * attention_pair_flops
                    )
                return total_flops

            return estimate
