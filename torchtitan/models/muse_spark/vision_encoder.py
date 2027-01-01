# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared NaViT encoder and adapter for Muse Spark and Muse Glimmer.

Shape suffixes:
- T = packed visual tokens
- D = vision dim
- H = height
- W = width
- N = generic patch count
- P = flattened patch-vector dim
- G = spatial grid tokens
- M = merged visual tokens
- O = adapter output dim
- C = spatial coordinates (row, column)

"""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import spmd_types as spmd
import torch
import torch.nn as nn

from torchtitan.distributed.spmd_types import disable_dense_sp

from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleDict

from torchtitan.models.common import Linear
from torchtitan.models.common.attention import BidirectionalVarlenInnerAttention
from torchtitan.models.common.nn_modules import GELU, LayerNorm
from torchtitan.models.common.vision_encoder import (
    build_vision_attention_metadata,
    get_packed_vision_grids,
    VisionTransformerBlock,
)
from torchtitan.ops.grid_sample import deterministic_grid_sample


def _concat_or_unwrap(tensors: list[torch.Tensor]) -> torch.Tensor:
    """``torch.cat``, without copying when there is only one tensor."""
    return tensors[0] if len(tensors) == 1 else torch.cat(tensors)


class _ResolutionEntry(NamedTuple):
    """Per-resolution metadata shared by every frame of the same `(grid_h, grid_w)`."""

    # Raster order.
    pos_emb_GD: torch.Tensor  # noqa: N815
    # RoPE (row, col); in window order when perm_pair is set.
    positions_GC: torch.Tensor  # noqa: N815
    # (sp_perm, inv_perm): raster -> window order and back. None for a single window.
    perm_pair: tuple[torch.Tensor, torch.Tensor] | None
    # Tokens per attention window; empty when sparse_attention_factor is 1.
    window_lengths: list[int]


def _annotate_vision_activation_type(tensor: torch.Tensor) -> torch.Tensor:
    if spmd.is_type_checking():
        return spmd.mutate_type(
            tensor,
            src=spmd.R,
            dst={"dp": spmd.V, "cp": spmd.I, "tp": spmd.I},
        )
    return tensor


def reorder_patch_vector_channel_temporal(
    patches_NP: torch.Tensor, *, patch_size: int, patch_temporal: int
) -> torch.Tensor:
    """Reorder patch vectors from ``(C, PT, PH, PW)`` to ``(PT, C, PH, PW)``.

    The shared multimodal collator emits flattened patch vectors in
    channel-first layout to match Conv3d kernels. Some pretrained ViT patch
    projections instead expect temporal-first vectors, so those encoders call
    this helper before their linearized patch projection.
    """
    num_patches, patch_dim = patches_NP.shape
    channels = patch_dim // (patch_temporal * patch_size * patch_size)
    return (
        patches_NP.view(
            num_patches,
            channels,
            patch_temporal,
            patch_size,
            patch_size,
        )
        .permute(0, 2, 1, 3, 4)
        .reshape(num_patches, patch_dim)
    )


class MuseSparkNaViTAdapter(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        c_fc: Linear.Config
        c_proj: Linear.Config
        act_fn: GELU.Config = field(default_factory=GELU.Config)

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.c_fc = config.c_fc.build()
        self.c_proj = config.c_proj.build()
        self.act_fn = config.act_fn.build()

    def forward(self, value_MO: torch.Tensor) -> torch.Tensor:
        return self.act_fn(self.c_proj(self.act_fn(self.c_fc(value_MO))))


class NaViTEncoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        latent_dim: int
        output_dim: int
        num_layers: int
        num_heads: int
        head_dim: int
        patch_size: int
        patch_temporal: int
        downsample_factor: int
        sparse_attention_factor: int
        pos_emb_grid_h: int
        pos_emb_grid_w: int
        conv1_linear: Linear.Config
        ln_pre: LayerNorm.Config
        block: VisionTransformerBlock.Config
        ln_post: LayerNorm.Config
        pos_emb_grid_order: str = "raster"

        def __post_init__(self) -> None:
            if not isinstance(
                self.block.attn.inner_attention,
                BidirectionalVarlenInnerAttention.Config,
            ):
                raise ValueError(
                    "NaViT attention must use BidirectionalVarlenInnerAttention: "
                    "vision weights are invariant over TP and CP, so their backward "
                    "must be deterministic or the copies drift."
                )

        def get_num_output_tokens(self, input_dict) -> int:
            factor = self.downsample_factor
            return sum(
                temporal * (height // factor) * (width // factor)
                for temporal, height, width in get_packed_vision_grids(input_dict)
            )

        def build_flops_estimator(self, encoder) -> FlopsEstimator:
            from torchtitan.models.common.flops import active_parameter_flops_per_token

            input_patch_flops = sum(
                active_parameter_flops_per_token(module)
                for module in (
                    encoder.conv1_linear,
                    encoder.ln_pre,
                    encoder.layers,
                    encoder.ln_post,
                )
            )
            pair_flops = self.block.attn.flops_per_query_key_pair()
            num_global_layers = sum(
                index == self.num_layers - 1
                or (index + 1) % self.sparse_attention_factor == 0
                for index in range(self.num_layers)
            )
            num_window_layers = self.num_layers - num_global_layers

            def estimate(input_dict):
                flops = 0
                for temporal, height, width in get_packed_vision_grids(input_dict):
                    num_patches = height * width
                    full_h, rem_h = divmod(height, self.pos_emb_grid_h)
                    full_w, rem_w = divmod(width, self.pos_emb_grid_w)
                    window_pairs = (full_h * self.pos_emb_grid_h**2 + rem_h**2) * (
                        full_w * self.pos_emb_grid_w**2 + rem_w**2
                    )
                    flops += temporal * (
                        input_patch_flops * num_patches
                        + pair_flops
                        * (
                            num_global_layers * num_patches**2
                            + num_window_layers * window_pairs
                        )
                    )
                return flops

            return estimate

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        if config.output_dim != config.latent_dim * config.downsample_factor**2:
            raise ValueError(
                "NaViTEncoder output_dim must equal latent_dim * "
                "downsample_factor squared"
            )
        if config.latent_dim % config.num_heads:
            raise ValueError("vision hidden size must be divisible by attention heads")
        if config.head_dim != config.latent_dim // config.num_heads:
            raise ValueError("vision head_dim must equal latent_dim // num_heads")
        if config.patch_size <= 0:
            raise ValueError("NaViT patch size must be positive")
        if config.patch_temporal <= 0:
            raise ValueError("NaViT temporal patch size must be positive")
        if config.downsample_factor <= 0:
            raise ValueError("NaViT downsample factor must be positive")
        if config.sparse_attention_factor <= 0:
            raise ValueError("NaViT sparse attention factor must be positive")
        if config.pos_emb_grid_h <= 0 or config.pos_emb_grid_w <= 0:
            raise ValueError("NaViT positional embedding grid must be positive")
        if config.pos_emb_grid_order not in {"raster", "legacy_spark"}:
            raise ValueError("NaViT positional embedding grid order is invalid")

        self.patch_size = config.patch_size
        self.patch_temporal = config.patch_temporal
        self.downsample_factor = config.downsample_factor
        self.sparse_attention_factor = config.sparse_attention_factor
        self.pos_emb_grid_h = config.pos_emb_grid_h
        self.pos_emb_grid_w = config.pos_emb_grid_w
        self.pos_emb_grid_order = config.pos_emb_grid_order

        self.conv1_linear = config.conv1_linear.build()
        self.positional_embedding_vlm = nn.Parameter(
            torch.empty(
                config.pos_emb_grid_h * config.pos_emb_grid_w,
                config.latent_dim,
            )
        )
        self.ln_pre = config.ln_pre.build()
        self.layers = ModuleDict(
            {str(index): config.block.build() for index in range(config.num_layers)}
        )
        self.ln_post = config.ln_post.build()

    def _make_rope_positions(
        self,
        grid_h: int,
        grid_w: int,
        device: torch.device,
    ) -> torch.Tensor:
        pos_h_H = torch.arange(1, grid_h + 1, device=device)
        pos_w_W = torch.arange(1, grid_w + 1, device=device)
        pos_h_H = _annotate_vision_activation_type(pos_h_H)
        pos_w_W = _annotate_vision_activation_type(pos_w_W)
        idx_h_G = pos_h_H.unsqueeze(1).expand(-1, grid_w).reshape(-1)
        idx_w_G = pos_w_W.unsqueeze(0).expand(grid_h, -1).reshape(-1)

        return torch.stack((idx_h_G, idx_w_G), dim=-1)

    def _get_pos_emb(
        self,
        grid_h: int,
        grid_w: int,
        device: torch.device,
    ) -> torch.Tensor:
        position_weights = self.positional_embedding_vlm
        dtype = position_weights.dtype
        # grid_sample runs one thread per output point and loops over channels.
        # A contiguous NCHW copy puts neighboring points at neighboring addresses:
        # grid_sample is 2.7x faster (GB300).
        pos_emb_DHW = (
            position_weights.view(self.pos_emb_grid_h, self.pos_emb_grid_w, -1)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .contiguous()
        )
        inv_h = 1.0 / grid_h
        inv_w = 1.0 / grid_w
        ys_H = torch.linspace(-1 + inv_h, 1 - inv_h, grid_h, device=device, dtype=dtype)
        xs_W = torch.linspace(-1 + inv_w, 1 - inv_w, grid_w, device=device, dtype=dtype)
        # grid_sample consumes coordinates as (x, y). The default path uses
        # `ij` to keep H-major raster order and stacks `(xx, yy)`.
        # `legacy_spark` preserves the Muse Spark Open/SGLang checkpoint convention,
        # where `xy` indexing with `(y, x)` inputs is part of the learned
        # positional layout.
        if self.pos_emb_grid_order == "legacy_spark":
            pos_xy = torch.stack(
                torch.meshgrid(ys_H, xs_W, indexing="xy"),
                dim=-1,
            ).reshape(1, 1, grid_h * grid_w, 2)
        else:
            yy_HW, xx_HW = torch.meshgrid(ys_H, xs_W, indexing="ij")
            pos_xy = torch.stack((xx_HW, yy_HW), dim=-1).reshape(
                1, 1, grid_h * grid_w, 2
            )
        pos_xy = _annotate_vision_activation_type(pos_xy)
        # The CUDA grid_sample backward uses atomic adds; every TP/CP rank must
        # compute the same grad for the invariant positional embedding.
        sampled = deterministic_grid_sample(pos_emb_DHW, pos_xy)
        return sampled[0, :, 0].transpose(0, 1)

    def _pixel_shuffle_downsample(
        self,
        value_GD: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        factor = self.downsample_factor
        hidden_dim = value_GD.shape[-1]
        return (
            value_GD.view(
                grid_h // factor,
                factor,
                grid_w // factor,
                factor,
                hidden_dim,
            )
            .permute(0, 2, 1, 3, 4)
            .reshape(-1, factor * factor, hidden_dim)
            .transpose(1, 2)
            .reshape(-1, factor * factor * hidden_dim)
        )

    def _get_sparse_perm_and_slens(
        self, grid_h: int, grid_w: int, device: torch.device
    ) -> tuple[torch.Tensor | None, list[int]]:
        """Group one frame's tokens by attention window; return token order and window lengths.

        Example (window 2x2, frame 2x4):

            tokens   0 1 2 3      windows   [0 1 4 5]  [2 3 6 7]
                     4 5 6 7
            -> (tensor([0, 1, 4, 5, 2, 3, 6, 7]), [4, 4])

        A frame that fits in one window is already in order: (None, [grid_h * grid_w]).
        """
        window_h, window_w = self.pos_emb_grid_h, self.pos_emb_grid_w
        window_lengths = [
            (min(row + window_h, grid_h) - row) * (min(col + window_w, grid_w) - col)
            for row in range(0, grid_h, window_h)
            for col in range(0, grid_w, window_w)
        ]
        if len(window_lengths) == 1:
            return None, window_lengths

        num_tokens = grid_h * grid_w
        windows_per_row = math.ceil(grid_w / window_w)
        token_ids = _annotate_vision_activation_type(
            torch.arange(num_tokens, device=device)
        )
        window_ids = (token_ids // grid_w // window_h) * windows_per_row + (
            (token_ids % grid_w) // window_w
        )
        # Stable sort keeps tokens in raster order within each window.
        return torch.argsort(window_ids, stable=True), window_lengths

    def _build_resolution_entry(
        self, grid_h: int, grid_w: int, device: torch.device, dtype: torch.dtype
    ) -> _ResolutionEntry:
        pos_emb_GD = self._get_pos_emb(grid_h, grid_w, device).to(dtype)
        positions_GC = self._make_rope_positions(grid_h, grid_w, device)
        perm_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        window_lengths: list[int] = []

        if self.sparse_attention_factor > 1:
            sp_perm, window_lengths = self._get_sparse_perm_and_slens(
                grid_h, grid_w, device
            )
            if sp_perm is not None:
                inv_perm = torch.empty_like(sp_perm)
                inv_perm[sp_perm] = _annotate_vision_activation_type(
                    torch.arange(grid_h * grid_w, device=device)
                )
                perm_pair = (sp_perm, inv_perm)
                positions_GC = positions_GC[sp_perm]

        return _ResolutionEntry(pos_emb_GD, positions_GC, perm_pair, window_lengths)

    # Vision activations are never sequence-sharded, so they stay TP-invariant.
    @disable_dense_sp()
    def forward(
        self,
        pixel_values_NP: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Encode packed image and video patches; return merged tokens in input order.

        Example (downsample_factor 2):

            grid_thw = [[2, 24, 32], [1, 32, 32]]    # a 2-frame video, then an image
            pixel_values_NP: 2,560 rows               # 2 * 24 * 32 + 32 * 32
            -> (640, 4 * latent_dim)                  # 192 + 192 + 256 merged tokens
        """
        grids = grid_thw.tolist()
        device = self.conv1_linear.weight.device
        dtype = self.conv1_linear.weight.dtype
        sparse_factor = self.sparse_attention_factor
        window_h, window_w = self.pos_emb_grid_h, self.pos_emb_grid_w

        # One patch projection across all packed frames.
        patches_NP = reorder_patch_vector_channel_temporal(
            pixel_values_NP,
            patch_size=self.patch_size,
            patch_temporal=self.patch_temporal,
        )
        x_TD = self.conv1_linear(patches_NP.to(device=device, dtype=dtype))

        # Frames of the same spatial size share one resolution entry.
        resolution_cache: dict[tuple[int, int], _ResolutionEntry] = {}
        for temporal, grid_h, grid_w in grids:
            if temporal == 0:
                continue
            hw = (grid_h, grid_w)
            if hw not in resolution_cache:
                resolution_cache[hw] = self._build_resolution_entry(
                    grid_h, grid_w, device, dtype
                )

        # Repeat each entry per frame and shift window orders by token offset.
        pos_parts: list[torch.Tensor] = []
        rope_parts: list[torch.Tensor] = []
        all_sp_slens: list[int] = []
        all_global_slens: list[int] = []
        max_window_tokens = 0
        per_frame_meta: list[tuple[int, int, int]] = []
        needs_permute = any(
            entry.perm_pair is not None for entry in resolution_cache.values()
        )
        perm_parts: list[torch.Tensor] = []
        inv_perm_parts: list[torch.Tensor] = []

        offset = 0
        for temporal, grid_h, grid_w in grids:
            if temporal == 0:
                continue
            num_tokens = grid_h * grid_w
            entry = resolution_cache[(grid_h, grid_w)]
            pos_parts.append(
                entry.pos_emb_GD.expand(temporal, -1, -1).reshape(
                    temporal * num_tokens, -1
                )
            )
            rope_parts.append(
                entry.positions_GC.expand(temporal, -1, -1).reshape(
                    temporal * num_tokens, -1
                )
            )

            if entry.window_lengths:
                max_window_tokens = max(
                    max_window_tokens,
                    min(grid_h, window_h) * min(grid_w, window_w),
                )
                all_sp_slens.extend(entry.window_lengths * temporal)

            if needs_permute:
                if entry.perm_pair is not None:
                    sp_perm, inv_perm = entry.perm_pair
                    if temporal == 1:
                        perm_parts.append(sp_perm + offset)
                        inv_perm_parts.append(inv_perm + offset)
                    else:
                        frame_offsets = _annotate_vision_activation_type(
                            torch.arange(temporal, device=device) * num_tokens + offset
                        )
                        perm_parts.append(
                            (sp_perm + frame_offsets[:, None]).reshape(-1)
                        )
                        inv_perm_parts.append(
                            (inv_perm + frame_offsets[:, None]).reshape(-1)
                        )
                else:
                    identity = _annotate_vision_activation_type(
                        torch.arange(
                            offset, offset + temporal * num_tokens, device=device
                        )
                    )
                    perm_parts.append(identity)
                    inv_perm_parts.append(identity)

            all_global_slens.extend([num_tokens] * temporal)
            per_frame_meta.extend([(grid_h, grid_w, num_tokens)] * temporal)
            offset += temporal * num_tokens

        pos_emb_TD = _concat_or_unwrap(pos_parts)
        positions_TC = _concat_or_unwrap(rope_parts)
        x_TD = self.ln_pre(x_TD + pos_emb_TD)

        if needs_permute:
            perm_T = _concat_or_unwrap(perm_parts)
            inv_perm_T = _concat_or_unwrap(inv_perm_parts)
            x_TD = x_TD[perm_T]
        else:
            inv_perm_T = None

        # Copy global and window segment lengths to the device in one transfer.
        num_global = len(all_global_slens)
        if all_sp_slens:
            packed_slens = _annotate_vision_activation_type(
                torch.tensor(
                    all_global_slens + all_sp_slens, device=device, dtype=torch.int32
                )
            )
            global_slens, sp_slens_cat = packed_slens.split(
                [num_global, len(all_sp_slens)]
            )
        else:
            global_slens = _annotate_vision_activation_type(
                torch.tensor(all_global_slens, device=device, dtype=torch.int32)
            )
            sp_slens_cat = None
        inner_attention = self.config.block.attn.inner_attention
        num_tokens = x_TD.shape[0]
        full_attention_mask = build_vision_attention_metadata(
            inner_attention,
            global_slens,
            num_tokens=num_tokens,
            max_num_documents=len(all_global_slens),
            max_context_length=max(all_global_slens),
        )
        sparse_attention_mask = (
            build_vision_attention_metadata(
                inner_attention,
                sp_slens_cat,
                num_tokens=num_tokens,
                max_num_documents=len(all_sp_slens),
                max_context_length=max_window_tokens,
            )
            if sp_slens_cat is not None
            else None
        )

        num_layers = len(self.layers)
        for layer_id, layer in enumerate(self.layers.values()):
            use_full_attention = (
                layer_id == num_layers - 1 or (layer_id + 1) % sparse_factor == 0
            )
            if use_full_attention:
                attention_mask = full_attention_mask
            else:
                assert sparse_attention_mask is not None
                attention_mask = sparse_attention_mask
            x_TD = layer(
                x_TD,
                positions=positions_TC,
                attention_mask=attention_mask,
            )

        if inv_perm_T is not None:
            x_TD = x_TD[inv_perm_T]
        x_TD = self.ln_post(x_TD)

        outputs: list[torch.Tensor] = []
        offset = 0
        for grid_h, grid_w, num_tokens in per_frame_meta:
            outputs.append(
                self._pixel_shuffle_downsample(
                    x_TD[offset : offset + num_tokens], grid_h, grid_w
                )
            )
            offset += num_tokens
        return _concat_or_unwrap(outputs)


__all__ = [
    "MuseSparkNaViTAdapter",
    "NaViTEncoder",
    "reorder_patch_vector_channel_temporal",
]
