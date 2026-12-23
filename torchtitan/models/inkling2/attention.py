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
from torch.nn.attention.flex_attention import (
    AuxRequest,
    BlockMask,
    flex_attention,
    FlexKernelOptions,
)
from torch.utils.checkpoint import checkpoint

from torchtitan.distributed.local_compile import compile, local_compile
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import (
    Attention,
    create_varlen_metadata_for_document,
    FlexAttentionMetadata,
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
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
_LOG_SCALING_ALPHA = 0.1
_RMS_NORM_EPS = 1e-6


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


def uses_attn_gym_short_conv(device_type: str) -> bool:
    """Whether fixed-filter short convolutions run Attention Gym's CuTeDSL kernel."""
    return device_type == "cuda" and torch.version.hip is None


@spmd.local_map(
    in_types=(_LOCAL_TOKENS, {"dp": spmd.R}, {"dp": spmd.V}), out_types=_LOCAL_TOKENS
)
def _attn_gym_short_conv(
    x_TD: torch.Tensor, weight_DCK: torch.Tensor, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    remat.recompute_needs_tensor(x_TD)
    conv_1TD = causal_conv1d(
        x_TD.float().unsqueeze(0), weight_DCK[:, 0].float(), cu_seqlens=cu_seqlens
    )
    assert isinstance(conv_1TD, torch.Tensor)
    return conv_1TD.squeeze(0)


# create_varlen_metadata_for_document expects untyped inputs from preprocessing.
@spmd.no_typecheck(out_types={"dp": spmd.V})
def short_conv_offsets(
    positions_T: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    max_context_length: int,
) -> torch.Tensor:
    """Build one DP rank's packed document offsets for short_convolution.

    T document slots keep the shape fixed for graph capture.
    """
    return create_varlen_metadata_for_document(
        positions_T,
        padding_mask=padding_mask_T,
        max_num_documents=positions_T.numel(),
        max_context_length=max_context_length,
    ).cu_seq_q


def short_convolution(
    x_TD: torch.Tensor,
    weight_DCK: torch.Tensor,
    positions_T: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Apply residual depthwise causal convolution to packed, zero-based documents.

    On NVIDIA GPUs, Attention Gym's kernel reads the document boundaries from
    cu_seqlens and avoids saving FP32 [T, D, K] windows for backward; other
    devices build the windows from positions_T.
    """
    kernel_size = weight_DCK.size(-1)
    if uses_attn_gym_short_conv(x_TD.device.type):
        conv_TD = _attn_gym_short_conv(x_TD, weight_DCK, cu_seqlens)
    else:
        windows_TDK = _causal_windows(x_TD, kernel_size, positions_T)
        conv_TD = (windows_TDK * weight_DCK[:, 0, :].float()).sum(-1)
    # Cast the residual separately: both input gradients round to x.dtype first.
    return ((conv_TD + x_TD.float()) / math.sqrt(kernel_size + 1)).to(x_TD.dtype)


def dynamic_convolution(
    x_TD: torch.Tensor,
    static_KD: torch.Tensor,
    taps_TJK: torch.Tensor,
    windows_TDK: torch.Tensor,
) -> torch.Tensor:
    """Combine per-channel static taps with per-token, per-KV-head taps."""
    remat.recompute_needs_tensor(taps_TJK)
    _, num_heads, kernel_size = taps_TJK.shape
    # Dynamic taps use lag order (current token first), unlike conv1d weights.
    windows_TJNK = windows_TDK.flip(-1).unflatten(1, (num_heads, -1))
    weights_TJNK = static_KD.float().T.unflatten(
        0, (num_heads, -1)
    ) + taps_TJK.float().unsqueeze(2)
    conv_TD = (windows_TJNK * weights_TJNK).sum(-1).flatten(1)
    return ((conv_TD + x_TD.float()) / math.sqrt(2 * kernel_size + 1)).to(x_TD.dtype)


class Inkling2ShortConvolution(Module):
    """Residual causal short convolution of each token within its packed document.

    With ``taps_TJK``, per-token, per-KV-head taps add to the static ones (the K
    and V of global layers). The RL generator replaces this module to continue each
    request's convolution from its cache.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__()

    def forward(
        self,
        x_TD: torch.Tensor,
        weight: torch.Tensor,
        positions_T: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
        loop_pass: int,
        taps_TJK: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del loop_pass
        if taps_TJK is None:
            if cu_seqlens is None:
                raise ValueError(
                    "Inkling 2 short convolution requires packed-document attention "
                    "metadata."
                )
            return short_convolution(x_TD, weight, positions_T, cu_seqlens=cu_seqlens)
        windows_TDK = _causal_windows(x_TD, taps_TJK.size(-1), positions_T)
        return dynamic_convolution(x_TD, weight, taps_TJK, windows_TDK)


def _clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _projected_flex_attention(
    q_THN: torch.Tensor,
    k_TJN: torch.Tensor,
    v_TJN: torch.Tensor,
    r_THR: torch.Tensor,
    rel_proj_RO: torch.Tensor,
    attention_metadata: FlexAttentionMetadata,
    kernel_options: FlexKernelOptions,
) -> tuple[torch.Tensor, torch.Tensor]:
    # The matmul and raw Flex call must share a graph for backward to rebuild
    # only the bias table. Compiling the sink too changes BF16 output rounding
    # and breaks Mini's 13/13 HF top-1 match through recurrence.
    bias_THO = checkpoint(
        torch.matmul, r_THR, rel_proj_RO, use_reentrant=False, preserve_rng_state=False
    )
    extent = rel_proj_RO.size(-1)

    def score_mod(score, b, h, q, kv):
        lag = q - kv
        # Spread backward's zero atomic adds for lags beyond the bias table.
        bias = bias_THO[q, h, lag.clamp(min=0) % extent]
        return score + torch.where((lag >= 0) & (lag < extent), bias, 0)

    out_1HTN, aux = flex_attention(
        q_THN.transpose(0, 1).unsqueeze(0),
        k_TJN.transpose(0, 1).unsqueeze(0),
        v_TJN.transpose(0, 1).unsqueeze(0),
        score_mod=score_mod,
        block_mask=attention_metadata,
        enable_gqa=q_THN.size(1) != k_TJN.size(1),
        return_aux=AuxRequest(lse=True),
        kernel_options=kernel_options,
    )
    assert aux.lse is not None
    return out_1HTN.squeeze(0).transpose(0, 1), aux.lse.squeeze(0).transpose(0, 1)


_compiled_projected_flex_attention = compile(
    _projected_flex_attention,
    fullgraph=True,
    options=FlexInnerAttention.inductor_configs,
    # Sliding and full masks specialize separately, for both static and dynamic T.
    recompile_limit=16,
)


@spmd.no_typecheck(out_types=(_LOCAL_TOKENS, _LOCAL_TOKENS))
def _run_projected_flex_attention(*args) -> tuple[torch.Tensor, torch.Tensor]:
    # Match shared Flex's eager fallback: compiled ROCm Flex is not deterministic.
    if torch.version.hip is not None and torch.are_deterministic_algorithms_enabled():
        return _projected_flex_attention(*args)
    return _compiled_projected_flex_attention(*args)


def relative_attention(
    q_THN: torch.Tensor,
    k_TJN: torch.Tensor,
    v_TJN: torch.Tensor,
    r_THR: torch.Tensor,
    rel_proj_RO: torch.Tensor,
    sinks_TH: torch.Tensor,
    attention_metadata: FlexAttentionMetadata,
    *,
    kernel_options: dict,
) -> torch.Tensor:
    """Add a query-dependent logit per backward distance and a zero-value sink."""
    out_THN, lse_TH = _run_projected_flex_attention(
        q_THN,
        k_TJN,
        v_TJN,
        r_THR,
        rel_proj_RO,
        attention_metadata,
        kernel_options,
    )
    return apply_sink(out_THN, lse_TH, sinks_TH)


def apply_sink(
    out_THN: torch.Tensor, lse_TH: torch.Tensor, sinks_TH: torch.Tensor
) -> torch.Tensor:
    """Rescale attention output as if the softmax had one more zero-value logit."""
    # exp(lse) / (exp(lse) + exp(sink)) restores the missing denominator.
    scale_TH = torch.sigmoid(lse_TH - sinks_TH)
    return (out_THN.float() * scale_TH.unsqueeze(-1)).to(out_THN.dtype)


@local_compile(
    "inkling2_glue",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=32,
)
def _query_prologue(
    q_THN: torch.Tensor,
    r_THR: torch.Tensor,
    q_scale_HN: torch.Tensor,
    rel_scale_HR: torch.Tensor,
    positions_T: torch.Tensor,
    *,
    qk_threshold: float,
    rel_threshold: float,
    log_scaling_n_floor: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_THN = _clip(q_THN.float() * q_scale_HN.float(), qk_threshold).to(q_THN.dtype)
    r_THR = _clip(r_THR.float() * rel_scale_HR.float(), rel_threshold).to(r_THR.dtype)
    if log_scaling_n_floor is not None:
        factor_T = (
            1
            + _LOG_SCALING_ALPHA
            * ((positions_T + 1).float() / log_scaling_n_floor).clamp(min=1.0).log()
        )
        q_THN = (q_THN.float() * factor_T[:, None, None]).to(q_THN.dtype)
        r_THR = (r_THR.float() * factor_T[:, None, None]).to(r_THR.dtype)
    return q_THN, r_THR


@local_compile(
    "inkling2_glue",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=32,
)
def _key_value_epilogue(
    k_TD: torch.Tensor,
    v_TD: torch.Tensor,
    *,
    num_kv_heads: int,
    head_dim: int,
    qk_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_TJN = k_TD.unflatten(-1, (num_kv_heads, head_dim))
    k_TJN = _clip(k_TJN.float(), qk_threshold).to(k_TJN.dtype)
    v_TJN = F.rms_norm(
        v_TD.unflatten(-1, (num_kv_heads, head_dim)), (head_dim,), eps=_RMS_NORM_EPS
    )
    return k_TJN, v_TJN


@local_compile(
    "inkling2_glue",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=32,
)
def _gate_output(out_TD: torch.Tensor, gate_TD: torch.Tensor) -> torch.Tensor:
    return (out_TD.float() * gate_TD.float().sigmoid()).to(out_TD.dtype)


class Inkling2FlexAttention(FlexInnerAttention):
    """Document-causal FlexAttention with Inkling 2's relative bias and sink."""

    @dataclass(kw_only=True, slots=True)
    class Config(FlexInnerAttention.Config):
        pass

    def forward(  # pyrefly: ignore [bad-param-name-override]
        self,
        q_THN: torch.Tensor,
        k_TJN: torch.Tensor,
        v_TJN: torch.Tensor,
        r_THR: torch.Tensor,
        rel_proj_RO: torch.Tensor,
        sinks_TH: torch.Tensor,
        *,
        attention_metadata: FlexAttentionMetadata | None,
        loop_pass: int,
    ) -> torch.Tensor:
        del loop_pass
        if not isinstance(attention_metadata, BlockMask):
            raise ValueError(
                "Inkling 2 FlexAttention requires packed-document attention metadata."
            )
        return relative_attention(
            q_THN,
            k_TJN,
            v_TJN,
            r_THR,
            # No visible backward distance can be larger than the input itself.
            rel_proj_RO[:, : q_THN.size(0)],
            sinks_TH,
            attention_metadata,
            kernel_options=self.kernel_options,
        )


class Inkling2SlidingWindowFlexAttention(
    Inkling2FlexAttention, SlidingWindowFlexInnerAttention
):
    """Sliding-window FlexAttention with Inkling 2's relative bias and sink."""

    @dataclass(kw_only=True, slots=True)
    class Config(Inkling2FlexAttention.Config, SlidingWindowFlexInnerAttention.Config):
        pass


class Inkling2Attention(Attention):
    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        k_short_conv: Inkling2ShortConvolution.Config
        v_short_conv: Inkling2ShortConvolution.Config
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
        # Clip thresholds match HF Inkling2TextConfig's defaults.
        qk_l2_clip_threshold: float = math.sqrt(512)
        rel_l2_clip_threshold: float = 8.0

        def __post_init__(self) -> None:
            Attention.Config.__post_init__(self)
            if self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads:
                raise ValueError("n_heads must be a multiple of positive n_kv_heads")
            if self.rel_extent < 1 or self.conv_kernel_size < 1:
                raise ValueError("rel_extent and conv_kernel_size must be positive")
            if (
                isinstance(self.inner_attention, SlidingWindowFlexInnerAttention.Config)
                and self.inner_attention.sliding_window_size != self.rel_extent
            ):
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
            if isinstance(self.inner_attention, SlidingWindowFlexInnerAttention.Config):
                num_keys = num_keys.clamp(max=self.inner_attention.sliding_window_size)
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
        self.k_short_conv = config.k_short_conv.build()
        self.v_short_conv = config.v_short_conv.build()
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
        attention_metadata: FlexAttentionMetadata | None,
        *,
        conv_cu_seqlens: torch.Tensor | None,
        loop_pass: int,
    ) -> torch.Tensor:
        c = self.config
        q_THN = self.wq(q_TD).unflatten(-1, (c.n_heads, c.head_dim))
        r_THR = self.wr(q_TD).unflatten(-1, (c.n_heads, c.d_rel))
        remat.recompute_needs_tensor(q_THN, r_THR)
        dynamic_taps = self.wk_taps is not None and self.wv_taps is not None
        q_THN, r_THR = _query_prologue(
            q_THN,
            r_THR,
            self.q_scale,
            self.rel_scale,
            positions,
            qk_threshold=c.qk_l2_clip_threshold,
            rel_threshold=c.rel_l2_clip_threshold,
            log_scaling_n_floor=c.log_scaling_n_floor if dynamic_taps else None,
        )
        k_proj_TD = self.wk(k_TD)
        v_proj_TD = self.wv(v_TD)
        conv_kwargs = {"cu_seqlens": conv_cu_seqlens, "loop_pass": loop_pass}
        if self.wk_taps is not None and self.wv_taps is not None:
            tap_shape = (c.n_kv_heads, c.conv_kernel_size)
            k_proj_TD = self.k_short_conv(
                k_proj_TD,
                self.k_conv_weight,
                positions,
                taps_TJK=self.wk_taps(k_TD).unflatten(-1, tap_shape),
                **conv_kwargs,
            )
            v_proj_TD = self.v_short_conv(
                v_proj_TD,
                self.v_conv_weight,
                positions,
                taps_TJK=self.wv_taps(v_TD).unflatten(-1, tap_shape),
                **conv_kwargs,
            )
        else:
            k_proj_TD = self.k_short_conv(
                k_proj_TD, self.k_conv_weight, positions, **conv_kwargs
            )
            v_proj_TD = self.v_short_conv(
                v_proj_TD, self.v_conv_weight, positions, **conv_kwargs
            )
        k_TJN, v_TJN = _key_value_epilogue(
            k_proj_TD,
            v_proj_TD,
            num_kv_heads=c.n_kv_heads,
            head_dim=c.head_dim,
            qk_threshold=c.qk_l2_clip_threshold,
        )
        out_THN = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            q_THN,
            k_TJN,
            v_TJN,
            r_THR,
            self.rel_proj,
            self.wsink(q_TD),
            attention_metadata=attention_metadata,
            loop_pass=loop_pass,
        )
        # The gate multiply reads the attention output with bare ops.
        remat.recompute_needs_tensor(out_THN)
        out_TD = out_THN.flatten(1)
        gate_TD = self.wgate(q_TD)
        remat.recompute_needs_tensor(gate_TD)
        return self.wo(_gate_output(out_TD, gate_TD))
