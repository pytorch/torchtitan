# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 attention with query-conditioned relative biases and a zero-value sink."""

import math
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn

from torchtitan.models.common.attention import (
    Attention,
    create_varlen_metadata_for_document,
    InnerAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.attn_gym import causal_conv1d
from torchtitan.models.common.flops import quadratic_attention_flops
from torchtitan.models.common.linear import Linear

# T = packed tokens, D = channels, C = one depthwise input channel,
# K = convolution taps, H = query heads, J = KV heads, N = head width,
# R = relative-state width, O = relative-bias extent.


# Each DP rank holds independent packed documents, not a contiguous shard of
# one longer stream. Padding and attention never cross those rank boundaries.
_LOCAL_TOKENS = {"dp": spmd.S(0)}


@spmd.local_map(in_types=(_LOCAL_TOKENS, None, _LOCAL_TOKENS), out_types=_LOCAL_TOKENS)
def _causal_windows(
    x_TD: torch.Tensor, kernel_size: int, positions_T: torch.Tensor
) -> torch.Tensor:
    """Gather each document's causal window, oldest tap first, with zero left padding."""
    # A saved projection must be available to the bare ops that form its taps.
    remat.recompute_needs_tensor(x_TD)
    windows_TDK = F.pad(x_TD.float(), (0, 0, kernel_size - 1, 0)).unfold(
        0, kernel_size, 1
    )
    lags_K = torch.arange(kernel_size - 1, -1, -1, device=x_TD.device)
    return windows_TDK.masked_fill(lags_K > positions_T[:, None, None], 0)


def uses_cuda_short_conv(device_type: str) -> bool:
    return device_type == "cuda" and torch.version.hip is None


@spmd.local_map(
    in_types=(_LOCAL_TOKENS, {"dp": spmd.R}, {"dp": spmd.V}), out_types=_LOCAL_TOKENS
)
def _cuda_short_conv(
    x_TD: torch.Tensor, weight_DCK: torch.Tensor, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    # The kernel accepts arbitrary token strides, but channels must be contiguous.
    if x_TD.stride(-1) != 1:
        x_TD = x_TD.contiguous()
    conv_1TD = causal_conv1d(
        x_TD.float().unsqueeze(0),
        weight_DCK.squeeze(1).float().contiguous(),
        cu_seqlens=cu_seqlens,
    )
    assert isinstance(conv_1TD, torch.Tensor)
    return conv_1TD.squeeze(0)


def short_convolution(
    x_TD: torch.Tensor,
    weight_DCK: torch.Tensor,
    positions_T: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply residual depthwise causal convolution to packed, zero-based documents."""
    kernel_size = weight_DCK.size(-1)
    if uses_cuda_short_conv(x_TD.device.type):
        remat.recompute_needs_tensor(x_TD)
        if cu_seqlens is None:
            cu_seqlens = create_varlen_metadata_for_document(positions_T).cu_seq_q
        conv_TD = _cuda_short_conv(x_TD, weight_DCK, cu_seqlens)
    else:
        windows_TDK = _causal_windows(x_TD, kernel_size, positions_T)
        conv_TD = (windows_TDK * weight_DCK[:, 0, :].float()).sum(-1)
    # Cast the residual separately: both input gradients round to x.dtype before addition.
    return ((conv_TD + x_TD.float()) / math.sqrt(kernel_size + 1)).to(x_TD.dtype)


def _dynamic_convolution(
    x_TD: torch.Tensor,
    static_KD: torch.Tensor,
    taps_TJK: torch.Tensor,
    positions_T: torch.Tensor,
) -> torch.Tensor:
    """Combine per-channel static taps with per-token, per-KV-head taps."""
    remat.recompute_needs_tensor(taps_TJK)
    _, num_heads, kernel_size = taps_TJK.shape
    # Dynamic taps use lag order (current token first), unlike conv1d weights.
    windows_TJNK = (
        _causal_windows(x_TD, kernel_size, positions_T)
        .flip(-1)
        .unflatten(1, (num_heads, -1))
    )
    weights_TJNK = static_KD.float().T.unflatten(
        0, (num_heads, -1)
    ) + taps_TJK.float().unsqueeze(2)
    conv_TD = (windows_TJNK * weights_TJNK).sum(-1).flatten(1)
    return ((conv_TD + x_TD.float()) / math.sqrt(2 * kernel_size + 1)).to(x_TD.dtype)


def _clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


class InklingInnerAttention(InnerAttention):
    """Causal GQA with a learned logit per backward distance and per-query sink."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        sliding_window: int | None

        @property
        def is_full_attention(self) -> bool:
            return self.sliding_window is None

        @staticmethod
        def build_attention_metadata(
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata | None:
            # Decoder collects metadata here for the block's short convolutions.
            if not uses_cuda_short_conv(positions.device.type):
                return None
            return create_varlen_metadata_for_document(
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.sliding_window = config.sliding_window

    @spmd.local_map(in_types=(None,) + (_LOCAL_TOKENS,) * 6, out_types=_LOCAL_TOKENS)
    def forward(
        self,
        q_THN: torch.Tensor,
        k_TJN: torch.Tensor,
        v_TJN: torch.Tensor,
        bias_THO: torch.Tensor,
        sinks_TH: torch.Tensor,
        positions_T: torch.Tensor,
    ) -> torch.Tensor:
        remat.recompute_needs_tensor(sinks_TH)
        group_size = q_THN.size(1) // k_TJN.size(1)
        k_HTN = k_TJN.transpose(0, 1).repeat_interleave(group_size, dim=0)
        v_HTN = v_TJN.transpose(0, 1).repeat_interleave(group_size, dim=0)
        scores_HTT = (q_THN.transpose(0, 1) @ k_HTN.transpose(1, 2)) * q_THN.size(
            -1
        ) ** -0.5

        idx_T = torch.arange(positions_T.numel(), device=positions_T.device)
        distance_TT = idx_T[:, None] - idx_T
        extent = bias_THO.size(-1)
        bias_HTT = bias_THO.transpose(0, 1).gather(
            -1, distance_TT.clamp(0, extent - 1).expand_as(scores_HTT)
        )
        scores_HTT = scores_HTT + bias_HTT.masked_fill(distance_TT >= extent, 0)
        # Positions count up from zero within each document. A lag larger than
        # the query's position crosses that document's left boundary.
        visible_TT = (distance_TT >= 0) & (distance_TT <= positions_T[:, None])
        if self.sliding_window is not None:
            visible_TT = visible_TT & (distance_TT < self.sliding_window)
        scores_HTT = scores_HTT.masked_fill(~visible_TT, -torch.inf)
        logits = torch.cat((scores_HTT, sinks_TH.T.unsqueeze(-1)), dim=-1)
        probs_HTT = logits.float().softmax(-1)[..., :-1].to(q_THN.dtype)
        return (probs_HTT @ v_HTN).transpose(0, 1)


class InklingAttention(Attention):
    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        inner_attention: InklingInnerAttention.Config  # pyrefly: ignore [bad-override]
        n_kv_heads: int
        head_dim: int
        d_rel: int
        rel_extent: int
        conv_kernel_size: int
        log_scaling_n_floor: int
        wq: Linear.Config
        wk: Linear.Config
        wv: Linear.Config
        wo: Linear.Config
        wr: Linear.Config
        wgate: Linear.Config
        wsink: Linear.Config
        wk_taps: Linear.Config | None = None
        wv_taps: Linear.Config | None = None
        qk_l2_clip_threshold: float = math.sqrt(512)
        rel_l2_clip_threshold: float = 8.0
        log_scaling_alpha: float = 0.1
        rms_norm_eps: float = 1e-6

        def __post_init__(self) -> None:
            Attention.Config.__post_init__(self)
            if self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads:
                raise ValueError("n_heads must be a multiple of positive n_kv_heads")
            if self.rel_extent < 1 or self.conv_kernel_size < 1:
                raise ValueError("rel_extent and conv_kernel_size must be positive")
            if self.inner_attention.sliding_window not in (None, self.rel_extent):
                raise ValueError(
                    "Sliding attention's relative extent must equal its window"
                )
            for taps in (self.wk_taps, self.wv_taps):
                if (taps is not None) != self.inner_attention.is_full_attention:
                    raise ValueError(
                        "Only full attention requires dynamic KV tap projections"
                    )

        def flops(self, positions: torch.Tensor) -> int:
            num_keys = positions + 1
            if self.inner_attention.sliding_window is not None:
                num_keys = num_keys.clamp(max=self.inner_attention.sliding_window)
            return quadratic_attention_flops(
                num_heads=self.n_heads,
                qk_head_dim=self.head_dim,
                v_head_dim=self.head_dim,
                num_keys=num_keys,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.inner_attention = config.inner_attention.build()
        self.wq = config.wq.build()
        self.wk = config.wk.build()
        self.wv = config.wv.build()
        self.wo = config.wo.build()
        self.wr = config.wr.build()
        self.wsink = config.wsink.build()
        self.wgate = config.wgate.build()
        self.wk_taps = config.wk_taps.build() if config.wk_taps else None
        self.wv_taps = config.wv_taps.build() if config.wv_taps else None
        self.q_scale = nn.Parameter(torch.empty(config.n_heads, config.head_dim))
        self.rel_scale = nn.Parameter(torch.empty(config.n_heads, config.d_rel))
        self.rel_proj = nn.Parameter(torch.empty(config.d_rel, config.rel_extent))
        kv_width = config.n_kv_heads * config.head_dim
        if config.inner_attention.is_full_attention:
            shape = (config.conv_kernel_size, kv_width)
            self.k_conv_weight = nn.Parameter(torch.empty(shape))
            self.v_conv_weight = nn.Parameter(torch.empty(shape))
        else:
            shape = (kv_width, 1, config.conv_kernel_size)
            self.k_conv_weight = nn.Parameter(torch.empty(shape, dtype=torch.float32))
            self.v_conv_weight = nn.Parameter(torch.empty(shape, dtype=torch.float32))

    def forward(
        self,
        q_TD: torch.Tensor,
        k_TD: torch.Tensor,
        v_TD: torch.Tensor,
        positions: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        q_THN = self.wq(q_TD).unflatten(-1, (c.n_heads, c.head_dim))
        r_THR = self.wr(q_TD).unflatten(-1, (c.n_heads, c.d_rel))
        remat.recompute_needs_tensor(q_THN, r_THR)
        q_THN = _clip(q_THN.float() * self.q_scale.float(), c.qk_l2_clip_threshold).to(
            q_THN.dtype
        )
        r_THR = _clip(
            r_THR.float() * self.rel_scale.float(), c.rel_l2_clip_threshold
        ).to(r_THR.dtype)
        k_proj_TD = self.wk(k_TD)
        v_proj_TD = self.wv(v_TD)
        if self.wk_taps is not None and self.wv_taps is not None:
            factor_T = (
                1
                + c.log_scaling_alpha
                * ((positions + 1).float() / c.log_scaling_n_floor).clamp(min=1.0).log()
            )
            q_THN = (q_THN.float() * factor_T[:, None, None]).to(q_THN.dtype)
            r_THR = (r_THR.float() * factor_T[:, None, None]).to(r_THR.dtype)
            tap_shape = (c.n_kv_heads, c.conv_kernel_size)
            k_proj_TD = _dynamic_convolution(
                k_proj_TD,
                self.k_conv_weight,
                self.wk_taps(k_TD).unflatten(-1, tap_shape),
                positions,
            )
            v_proj_TD = _dynamic_convolution(
                v_proj_TD,
                self.v_conv_weight,
                self.wv_taps(v_TD).unflatten(-1, tap_shape),
                positions,
            )
        else:
            k_proj_TD = short_convolution(
                k_proj_TD, self.k_conv_weight, positions, cu_seqlens=cu_seqlens
            )
            v_proj_TD = short_convolution(
                v_proj_TD, self.v_conv_weight, positions, cu_seqlens=cu_seqlens
            )
        k_TJN = k_proj_TD.unflatten(-1, (c.n_kv_heads, c.head_dim))
        k_TJN = _clip(k_TJN.float(), c.qk_l2_clip_threshold).to(k_TJN.dtype)
        v_TJN = v_proj_TD.unflatten(-1, (c.n_kv_heads, c.head_dim)).float()
        v_TJN = (
            v_TJN * torch.rsqrt(v_TJN.square().mean(-1, keepdim=True) + c.rms_norm_eps)
        ).to(v_proj_TD.dtype)
        # No visible backward distance can be larger than the input itself.
        bias_THO = r_THR @ self.rel_proj[:, : positions.numel()]
        out_TD = self.inner_attention(
            q_THN, k_TJN, v_TJN, bias_THO, self.wsink(q_TD), positions
        ).flatten(1)
        gate_TD = self.wgate(q_TD)
        remat.recompute_needs_tensor(gate_TD)
        return self.wo((out_TD.float() * gate_TD.float().sigmoid()).to(out_TD.dtype))
