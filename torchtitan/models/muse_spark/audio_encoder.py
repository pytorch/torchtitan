# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleDict

from torchtitan.models.common import Linear
from torchtitan.models.common.nn_modules import Conv1d, RMSNorm


# Shape suffix legend:
# N = waveforms, S = packed waveform samples, L = sequence length,
# C = audio or stage input channels, P = patches,
# F = flattened patch or MLP features, T = packed output tokens,
# D = hidden dimension, O = output dimension.


class _AudioPatchifier(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        patch_size: int
        linear: Linear.Config
        norm: RMSNorm.Config

        def __post_init__(self) -> None:
            if self.patch_size < 1:
                raise ValueError(
                    f"audio patch size must be positive, got {self.patch_size}"
                )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.linear = config.linear.build()
        self.norm = config.norm.build()

    def forward(self, value_LC: torch.Tensor) -> torch.Tensor:
        length, channels = value_LC.shape
        patches_PF = value_LC.reshape(
            length // self.patch_size,
            self.patch_size * channels,
        )
        value_PD = self.linear(patches_PF)
        remat.recompute_needs_tensor(value_PD)
        return self.norm(value_PD)


class _PackedConvIndices(NamedTuple):
    """Scatter/gather indices for padding each packed segment with zeros.

    Example:
        lengths [2, 3], pad 2 -> padded rows [0 0 a a 0 0 b b b]
        dst_indices [2, 3, 6, 7, 8], src_indices [0, 1, 4, 5, 6], padded_length 9
    """

    padded_length: int
    dst_indices: torch.Tensor
    src_indices: torch.Tensor


def _build_packed_conv_indices(
    segment_lengths_N: torch.Tensor,
    total_length: int,
    pad: int,
) -> _PackedConvIndices:
    """Build scatter/gather indices that insert ``pad`` zero rows before each segment."""
    num_segments = segment_lengths_N.shape[0]
    device = segment_lengths_N.device
    with spmd.no_typecheck():
        seg_ids_L = torch.repeat_interleave(
            torch.arange(num_segments, device=device, dtype=torch.long),
            segment_lengths_N,
            output_size=total_length,
        )
        dst_L = (
            torch.arange(total_length, device=device, dtype=torch.long)
            + (seg_ids_L + 1) * pad
        )
        src_L = dst_L - pad
    if spmd.is_type_checking():
        spmd.assert_type_like(dst_L, segment_lengths_N)
        spmd.assert_type_like(src_L, segment_lengths_N)
    return _PackedConvIndices(total_length + num_segments * pad, dst_L, src_L)


class _DepthwiseCausalConv(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        kernel_size: int
        conv: Conv1d.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.kernel_size = config.kernel_size
        self.conv = config.conv.build()

    def forward(
        self,
        value_LD: torch.Tensor,
        *,
        packed_conv_indices: _PackedConvIndices | None = None,
    ) -> torch.Tensor:
        if packed_conv_indices is None:
            conv_input_DL = F.pad(
                value_LD.transpose(0, 1),
                (self.kernel_size - 1, 0),
            )
            return self.conv(conv_input_DL).transpose(0, 1)

        padded_PD = value_LD.new_zeros(
            (packed_conv_indices.padded_length, value_LD.shape[1])
        ).index_copy(0, packed_conv_indices.dst_indices, value_LD)
        out_PD = self.conv(padded_PD.transpose(0, 1)).transpose(0, 1)
        return out_PD.index_select(0, packed_conv_indices.src_indices)


class _AudioBlock(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        conv: _DepthwiseCausalConv.Config
        norm: RMSNorm.Config
        linear1: Linear.Config
        linear2: Linear.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.conv = config.conv.build()
        self.norm = config.norm.build()
        self.linear1 = config.linear1.build()
        self.linear2 = config.linear2.build()

    def forward(
        self,
        value_LD: torch.Tensor,
        *,
        packed_conv_indices: _PackedConvIndices | None = None,
    ) -> torch.Tensor:
        residual_LD = value_LD
        value_LD = self.conv(value_LD, packed_conv_indices=packed_conv_indices)
        hidden_LF = self.linear1(self.norm(value_LD))
        remat.recompute_needs_tensor(hidden_LF)
        value_LD = self.linear2(F.gelu(hidden_LF))
        remat.recompute_needs_tensor(value_LD)
        return value_LD + residual_LD


class _AudioStage(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        patchifier: _AudioPatchifier.Config
        block1: _AudioBlock.Config
        block2: _AudioBlock.Config

        def __post_init__(self) -> None:
            # Both blocks' convs share one set of packed indices, built from one pad.
            if self.block2.conv.kernel_size != self.block1.conv.kernel_size:
                raise ValueError(
                    "audio stage blocks must share a conv kernel_size, got "
                    f"{self.block1.conv.kernel_size} and {self.block2.conv.kernel_size}"
                )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.patchifier: _AudioPatchifier = config.patchifier.build()
        self.block1: _AudioBlock = config.block1.build()
        self.block2: _AudioBlock = config.block2.build()
        self.conv_pad = config.block1.conv.kernel_size - 1

    def forward(
        self,
        value_LC: torch.Tensor,
        *,
        patch_lengths_N: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`patch_lengths_N` counts each waveform's rows after this stage's patchifier."""
        value_PD = self.patchifier(value_LC)
        if patch_lengths_N is None:
            value_PD = self.block1(value_PD)
            return self.block2(value_PD)

        packed_conv_indices = _build_packed_conv_indices(
            patch_lengths_N, value_PD.shape[0], self.conv_pad
        )
        value_PD = self.block1(value_PD, packed_conv_indices=packed_conv_indices)
        return self.block2(value_PD, packed_conv_indices=packed_conv_indices)


class MuseSparkAudioEncoder(Module):
    """Encode packed waveforms into one packed sequence of audio features."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        output_size: int
        patch_size: int
        input_channels: int
        layers: list[_AudioStage.Config]
        norm: RMSNorm.Config
        o_proj: Linear.Config
        dual_norm: RMSNorm.Config

        def get_num_output_tokens(self, input_dict) -> int:
            waveforms = input_dict.get("waveforms")
            if waveforms is None:
                return 0
            num_tokens = waveforms.shape[0]
            for stage in self.layers:
                num_tokens //= stage.patchifier.patch_size
            return num_tokens

        def build_flops_estimator(self, encoder) -> FlopsEstimator:
            from torchtitan.models.common.flops import active_parameter_flops_per_token

            stage_flops = tuple(
                (stage.patchifier.patch_size, active_parameter_flops_per_token(module))
                for stage, module in zip(self.layers, encoder.layers.values())
            )
            output_flops = sum(
                active_parameter_flops_per_token(module)
                for module in (
                    encoder.norm,
                    encoder.o_proj,
                    encoder.dual_norm,
                )
                if module is not None
            )

            def estimate(input_dict):
                waveforms = input_dict.get("waveforms")
                if waveforms is None:
                    return 0
                num_tokens = waveforms.shape[0]
                flops = 0
                for patch_size, flops_per_token in stage_flops:
                    num_tokens //= patch_size
                    flops += num_tokens * flops_per_token
                return flops + num_tokens * output_flops

            return estimate

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.layers = ModuleDict()
        for i, layer_config in enumerate(config.layers):
            self.layers[str(i)] = layer_config.build()
        self.norm = config.norm.build()
        self.o_proj = config.o_proj.build()
        self.dual_norm = config.dual_norm.build()

    def _encode(
        self,
        value_LC: torch.Tensor,
        *,
        waveform_lengths_N: torch.Tensor | None = None,
    ) -> torch.Tensor:
        patch_lengths_N = waveform_lengths_N
        for layer in self.layers.values():
            if patch_lengths_N is not None:
                patch_lengths_N = patch_lengths_N // layer.patchifier.patch_size
            value_LC = layer(value_LC, patch_lengths_N=patch_lengths_N)
        return self.dual_norm(self.o_proj(self.norm(value_LC)))

    def forward(
        self,
        waveforms_SC: torch.Tensor,
        *,
        waveform_padded_lengths_N: torch.Tensor,
    ) -> torch.Tensor:
        """Encode patch-aligned waveform segments in one packed pass.

        ``waveform_padded_lengths_N`` gives each segment's padded sample count;
        each length must be patch-aligned and sum to ``waveforms_SC.shape[0]``.
        When multiple waveforms are packed, each depthwise causal conv inserts
        ``kernel_size - 1`` zero rows before each segment so convolutions cannot
        cross waveform boundaries, while peak activation memory scales with the
        total packed length.
        """
        if waveform_padded_lengths_N.shape[0] == 1:
            return self._encode(waveforms_SC)
        return self._encode(waveforms_SC, waveform_lengths_N=waveform_padded_lengths_N)
