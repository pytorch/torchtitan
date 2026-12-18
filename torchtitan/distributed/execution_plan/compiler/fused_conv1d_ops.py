# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fused Triton depthwise causal 1D convolution (+ SiLU) kernels for hybrid linear-attention models.

Purpose and Design Rationale
----------------------------
Modern linear-attention and state-space hybrid architectures (Kimi-Linear KDA, Gated DeltaNet,
Qwen3-Next, GLM-5.3, OLMo-Hybrid, Mamba) execute multiple short depthwise causal 1D convolutions
with fused SiLU activation per layer (`width K in {2, 3, 4}`). When the optional external
``causal_conv1d`` CUDA package is unavailable, HuggingFace ``transformers`` falls back to an
unfused sequence of ``F.conv1d`` (with extra right-padding allocation), slicing, and ``F.silu``.

This module provides a pure-Triton, zero-external-dependency fused causal depthwise conv1d +
optional bias + optional SiLU forward/backward operator exposed as a static-shape
``torch.library.custom_op`` pair (zero Dynamo graph breaks, exact PyTorch fallback on CPU).

Public API Overview
-------------------
- ``fused_causal_conv1d``: Differentiable causal depthwise conv1d (+ optional bias & SiLU)
  matching the exact ``(x, weight, bias=None, activation=None)`` convention of
  ``causal_conv1d_fn`` (input ``[B, D, S]``, weight ``[D, K]``).
- ``FusedCausalConv1dPass`` / ``fuse_causal_conv1d_graph``: General pre-AOT FX graph pass
  that automatically fuses unfused PyTorch depthwise causal conv1d (+ optional SiLU)
  subgraphs into ``fused_causal_conv1d`` across any model without model source edits.
"""

import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor

from torchtitan.distributed.execution_plan.compiler.kernel_backends import (
    try_external_causal_conv1d,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _causal_conv1d_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        D,
        S,
        stride_xb,
        stride_xd,
        stride_wd,
        stride_yb,
        stride_yd,
        HAS_BIAS: tl.constexpr,
        USE_SILU: tl.constexpr,
        K: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        bd = tl.program_id(0).to(tl.int64)
        s_blk = tl.program_id(1).to(tl.int64)
        b = bd // D
        d = bd % D

        x_row = x_ptr + b * stride_xb + d * stride_xd
        w_row = w_ptr + d * stride_wd
        y_row = y_ptr + b * stride_yb + d * stride_yd

        offs_s = s_blk * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S

        if HAS_BIAS:
            acc = tl.zeros((BLOCK_S,), dtype=tl.float32) + tl.load(b_ptr + d).to(tl.float32)
        else:
            acc = tl.zeros((BLOCK_S,), dtype=tl.float32)

        for k in tl.static_range(K):
            wk = tl.load(w_row + k).to(tl.float32)
            src_s = offs_s + (k - (K - 1))
            src_mask = (src_s >= 0) & (src_s < S)
            xv = tl.load(x_row + src_s, mask=src_mask, other=0.0).to(tl.float32)
            acc += wk * xv

        if USE_SILU:
            acc = acc * tl.sigmoid(acc)

        tl.store(y_row + offs_s, acc, mask=mask_s)

    @triton.jit
    def _causal_conv1d_bwd_dpre_dw_db_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        dy_ptr,
        dpre_ptr,
        dw_ptr,
        db_ptr,
        S,
        stride_xb,
        stride_xd,
        stride_wd,
        stride_dyb,
        stride_dyd,
        stride_dpb,
        stride_dpd,
        HAS_BIAS: tl.constexpr,
        USE_SILU: tl.constexpr,
        NEED_DW: tl.constexpr,
        NEED_DB: tl.constexpr,
        K: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        d = tl.program_id(1).to(tl.int64)

        x_row = x_ptr + b * stride_xb + d * stride_xd
        w_row = w_ptr + d * stride_wd
        dy_row = dy_ptr + b * stride_dyb + d * stride_dyd
        dp_row = dpre_ptr + b * stride_dpb + d * stride_dpd

        bias_val = tl.load(b_ptr + d).to(tl.float32) if HAS_BIAS else 0.0
        db_acc = tl.zeros((), dtype=tl.float32)

        # Accumulate dw[d, k] across sequence tiles in FP32 registers (1 atomic per (b, d, k)).
        dw0 = tl.zeros((), dtype=tl.float32)
        dw1 = tl.zeros((), dtype=tl.float32)
        dw2 = tl.zeros((), dtype=tl.float32)
        dw3 = tl.zeros((), dtype=tl.float32)
        dw4 = tl.zeros((), dtype=tl.float32)
        dw5 = tl.zeros((), dtype=tl.float32)
        dw6 = tl.zeros((), dtype=tl.float32)
        dw7 = tl.zeros((), dtype=tl.float32)

        w0 = tl.load(w_row + 0).to(tl.float32) if K > 0 else 0.0
        w1 = tl.load(w_row + 1).to(tl.float32) if K > 1 else 0.0
        w2 = tl.load(w_row + 2).to(tl.float32) if K > 2 else 0.0
        w3 = tl.load(w_row + 3).to(tl.float32) if K > 3 else 0.0
        w4 = tl.load(w_row + 4).to(tl.float32) if K > 4 else 0.0
        w5 = tl.load(w_row + 5).to(tl.float32) if K > 5 else 0.0
        w6 = tl.load(w_row + 6).to(tl.float32) if K > 6 else 0.0
        w7 = tl.load(w_row + 7).to(tl.float32) if K > 7 else 0.0

        for s_start in range(0, S, BLOCK_S):
            offs_s = s_start + tl.arange(0, BLOCK_S)
            mask_s = offs_s < S
            dy = tl.load(dy_row + offs_s, mask=mask_s, other=0.0).to(tl.float32)

            if USE_SILU:
                pre = tl.zeros((BLOCK_S,), dtype=tl.float32) + bias_val
                if K > 0:
                    s0 = offs_s + (0 - (K - 1))
                    pre += w0 * tl.load(x_row + s0, mask=(s0 >= 0) & (s0 < S), other=0.0).to(tl.float32)
                if K > 1:
                    s1 = offs_s + (1 - (K - 1))
                    pre += w1 * tl.load(x_row + s1, mask=(s1 >= 0) & (s1 < S), other=0.0).to(tl.float32)
                if K > 2:
                    s2 = offs_s + (2 - (K - 1))
                    pre += w2 * tl.load(x_row + s2, mask=(s2 >= 0) & (s2 < S), other=0.0).to(tl.float32)
                if K > 3:
                    s3 = offs_s + (3 - (K - 1))
                    pre += w3 * tl.load(x_row + s3, mask=(s3 >= 0) & (s3 < S), other=0.0).to(tl.float32)
                if K > 4:
                    s4 = offs_s + (4 - (K - 1))
                    pre += w4 * tl.load(x_row + s4, mask=(s4 >= 0) & (s4 < S), other=0.0).to(tl.float32)
                if K > 5:
                    s5 = offs_s + (5 - (K - 1))
                    pre += w5 * tl.load(x_row + s5, mask=(s5 >= 0) & (s5 < S), other=0.0).to(tl.float32)
                if K > 6:
                    s6 = offs_s + (6 - (K - 1))
                    pre += w6 * tl.load(x_row + s6, mask=(s6 >= 0) & (s6 < S), other=0.0).to(tl.float32)
                if K > 7:
                    s7 = offs_s + (7 - (K - 1))
                    pre += w7 * tl.load(x_row + s7, mask=(s7 >= 0) & (s7 < S), other=0.0).to(tl.float32)
                sig = tl.sigmoid(pre)
                dpre = dy * (sig * (1.0 + pre * (1.0 - sig)))
                tl.store(dp_row + offs_s, dpre, mask=mask_s)
            else:
                dpre = dy

            if NEED_DB:
                db_acc += tl.sum(tl.where(mask_s, dpre, 0.0), axis=0)

            if NEED_DW:
                if K > 0:
                    s0 = offs_s + (0 - (K - 1))
                    x0 = tl.load(x_row + s0, mask=(s0 >= 0) & (s0 < S), other=0.0).to(tl.float32)
                    dw0 += tl.sum(tl.where(mask_s, dpre * x0, 0.0), axis=0)
                if K > 1:
                    s1 = offs_s + (1 - (K - 1))
                    x1 = tl.load(x_row + s1, mask=(s1 >= 0) & (s1 < S), other=0.0).to(tl.float32)
                    dw1 += tl.sum(tl.where(mask_s, dpre * x1, 0.0), axis=0)
                if K > 2:
                    s2 = offs_s + (2 - (K - 1))
                    x2 = tl.load(x_row + s2, mask=(s2 >= 0) & (s2 < S), other=0.0).to(tl.float32)
                    dw2 += tl.sum(tl.where(mask_s, dpre * x2, 0.0), axis=0)
                if K > 3:
                    s3 = offs_s + (3 - (K - 1))
                    x3 = tl.load(x_row + s3, mask=(s3 >= 0) & (s3 < S), other=0.0).to(tl.float32)
                    dw3 += tl.sum(tl.where(mask_s, dpre * x3, 0.0), axis=0)
                if K > 4:
                    s4 = offs_s + (4 - (K - 1))
                    x4 = tl.load(x_row + s4, mask=(s4 >= 0) & (s4 < S), other=0.0).to(tl.float32)
                    dw4 += tl.sum(tl.where(mask_s, dpre * x4, 0.0), axis=0)
                if K > 5:
                    s5 = offs_s + (5 - (K - 1))
                    x5 = tl.load(x_row + s5, mask=(s5 >= 0) & (s5 < S), other=0.0).to(tl.float32)
                    dw5 += tl.sum(tl.where(mask_s, dpre * x5, 0.0), axis=0)
                if K > 6:
                    s6 = offs_s + (6 - (K - 1))
                    x6 = tl.load(x_row + s6, mask=(s6 >= 0) & (s6 < S), other=0.0).to(tl.float32)
                    dw6 += tl.sum(tl.where(mask_s, dpre * x6, 0.0), axis=0)
                if K > 7:
                    s7 = offs_s + (7 - (K - 1))
                    x7 = tl.load(x_row + s7, mask=(s7 >= 0) & (s7 < S), other=0.0).to(tl.float32)
                    dw7 += tl.sum(tl.where(mask_s, dpre * x7, 0.0), axis=0)

        if NEED_DB:
            tl.atomic_add(db_ptr + d, db_acc)
        if NEED_DW:
            dw_row = dw_ptr + d * K
            if K > 0:
                tl.atomic_add(dw_row + 0, dw0)
            if K > 1:
                tl.atomic_add(dw_row + 1, dw1)
            if K > 2:
                tl.atomic_add(dw_row + 2, dw2)
            if K > 3:
                tl.atomic_add(dw_row + 3, dw3)
            if K > 4:
                tl.atomic_add(dw_row + 4, dw4)
            if K > 5:
                tl.atomic_add(dw_row + 5, dw5)
            if K > 6:
                tl.atomic_add(dw_row + 6, dw6)
            if K > 7:
                tl.atomic_add(dw_row + 7, dw7)

    @triton.jit
    def _causal_conv1d_bwd_dx_kernel(
        dpre_ptr,
        w_ptr,
        dx_ptr,
        D,
        S,
        stride_dpb,
        stride_dpd,
        stride_wd,
        stride_dxb,
        stride_dxd,
        K: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        bd = tl.program_id(0).to(tl.int64)
        s_blk = tl.program_id(1).to(tl.int64)
        b = bd // D
        d = bd % D

        dp_row = dpre_ptr + b * stride_dpb + d * stride_dpd
        w_row = w_ptr + d * stride_wd
        dx_row = dx_ptr + b * stride_dxb + d * stride_dxd

        offs_s = s_blk * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)

        for k in tl.static_range(K):
            wk = tl.load(w_row + k).to(tl.float32)
            t_idx = offs_s + ((K - 1) - k)
            t_mask = (t_idx >= 0) & (t_idx < S)
            dpv = tl.load(dp_row + t_idx, mask=t_mask, other=0.0).to(tl.float32)
            acc += wk * dpv

        tl.store(dx_row + offs_s, acc, mask=mask_s)


def _causal_conv1d_eager(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    use_silu: bool,
) -> torch.Tensor:
    _, hidden_size, seq_len = x.shape
    padding = int(weight.shape[-1]) - 1
    out = F.conv1d(
        x.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    if use_silu:
        out = F.silu(out)
    return out.to(x.dtype).contiguous()


@torch.library.custom_op("torchtitan_ep::causal_conv1d_fwd", mutates_args=())
def _causal_conv1d_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    use_silu: bool,
) -> torch.Tensor:
    B, D, S = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    K = int(weight.shape[1])
    if B == 0 or D == 0 or S == 0:
        return torch.empty((B, D, S), dtype=x.dtype, device=x.device)
    if _HAS_TRITON and x.is_cuda and 1 <= K <= 8:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous() if bias is not None else w_c
        y = torch.empty((B, D, S), dtype=x_c.dtype, device=x_c.device)
        block_s = 256 if S >= 256 else 128
        grid = (B * D, triton.cdiv(S, block_s))
        _causal_conv1d_fwd_kernel[grid](
            x_c,
            w_c,
            b_c,
            y,
            D,
            S,
            x_c.stride(0),
            x_c.stride(1),
            w_c.stride(0),
            y.stride(0),
            y.stride(1),
            HAS_BIAS=bias is not None,
            USE_SILU=use_silu,
            K=K,
            BLOCK_S=block_s,
        )
        return y
    return _causal_conv1d_eager(x, weight, bias, use_silu)


@_causal_conv1d_fwd_op.register_fake
def _causal_conv1d_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    use_silu: bool,
) -> torch.Tensor:
    del weight, bias, use_silu
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("torchtitan_ep::causal_conv1d_bwd", mutates_args=())
def _causal_conv1d_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    use_silu: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, D, S = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    K = int(weight.shape[1])
    has_bias = bias is not None
    if B == 0 or D == 0 or S == 0:
        return (
            torch.zeros_like(x),
            torch.zeros_like(weight),
            torch.zeros_like(bias) if has_bias else x.new_empty(0),
        )
    if _HAS_TRITON and x.is_cuda and 1 <= K <= 8:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        dy_c = dy.contiguous()
        b_c = bias.contiguous() if has_bias else w_c

        if use_silu:
            dpre = torch.empty((B, D, S), dtype=x_c.dtype, device=x_c.device)
        else:
            dpre = dy_c

        dw_fp32 = torch.zeros((D, K), dtype=torch.float32, device=x_c.device) if need_dw else w_c
        db_fp32 = torch.zeros((D,), dtype=torch.float32, device=x_c.device) if (need_db and has_bias) else w_c

        if use_silu or need_dw or (need_db and has_bias):
            block_s = 512 if S >= 512 else 256
            _causal_conv1d_bwd_dpre_dw_db_kernel[(B, D)](
                x_c,
                w_c,
                b_c,
                dy_c,
                dpre,
                dw_fp32,
                db_fp32,
                S,
                x_c.stride(0),
                x_c.stride(1),
                w_c.stride(0),
                dy_c.stride(0),
                dy_c.stride(1),
                dpre.stride(0),
                dpre.stride(1),
                HAS_BIAS=has_bias,
                USE_SILU=use_silu,
                NEED_DW=need_dw,
                NEED_DB=bool(need_db and has_bias),
                K=K,
                BLOCK_S=block_s,
            )

        if need_dx:
            dx = torch.empty((B, D, S), dtype=x_c.dtype, device=x_c.device)
            block_s_dx = 256 if S >= 256 else 128
            _causal_conv1d_bwd_dx_kernel[(B * D, triton.cdiv(S, block_s_dx))](
                dpre,
                w_c,
                dx,
                D,
                S,
                dpre.stride(0),
                dpre.stride(1),
                w_c.stride(0),
                dx.stride(0),
                dx.stride(1),
                K=K,
                BLOCK_S=block_s_dx,
            )
        else:
            dx = torch.zeros_like(x_c)

        dw_out = dw_fp32.to(dtype=weight.dtype) if need_dw else torch.zeros_like(weight)
        db_out = (
            db_fp32.to(dtype=bias.dtype)
            if (need_db and has_bias)
            else (torch.zeros_like(bias) if has_bias else x.new_empty(0))
        )
        return dx, dw_out, db_out

    x_f = x.float()
    w_f = weight.float()
    dy_f = dy.float()
    x_pad = F.pad(x_f, (K - 1, 0))
    if use_silu:
        pre = F.conv1d(
            x_pad,
            w_f.unsqueeze(1),
            bias.float() if has_bias else None,
            groups=D,
        )
        sig = torch.sigmoid(pre)
        dpre_f = dy_f * sig * (1.0 + pre * (1.0 - sig))
    else:
        dpre_f = dy_f

    if need_dx:
        dpre_rpad = F.pad(dpre_f, (0, K - 1))
        dx_out = F.conv1d(dpre_rpad, w_f.flip(-1).unsqueeze(1), groups=D).to(dtype=x.dtype)
    else:
        dx_out = torch.zeros_like(x)
    if need_dw:
        x_unf = x_pad.unfold(-1, K, 1)
        dw_out = torch.einsum("bds,bdsk->dk", dpre_f, x_unf).to(dtype=weight.dtype)
    else:
        dw_out = torch.zeros_like(weight)
    if need_db and has_bias:
        assert bias is not None
        db_out = dpre_f.sum(dim=(0, 2)).to(dtype=bias.dtype)
    else:
        db_out = torch.zeros_like(bias) if has_bias else x.new_empty(0)
    return dx_out, dw_out, db_out


@_causal_conv1d_bwd_op.register_fake
def _causal_conv1d_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    use_silu: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dy, use_silu, need_dx, need_dw, need_db
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(weight.shape, dtype=weight.dtype, device=weight.device),
        torch.empty(bias.shape, dtype=bias.dtype, device=bias.device)
        if bias is not None
        else x.new_empty(0),
    )


def _setup_causal_conv1d_ctx(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple[object, ...],
    output: torch.Tensor,
) -> None:
    del output
    x, weight, bias, use_silu = inputs
    ctx.use_silu = bool(use_silu)  # type: ignore[attr-defined]
    ctx.has_bias = bias is not None  # type: ignore[attr-defined]
    ctx.save_for_backward(
        x,  # type: ignore[arg-type]
        weight,  # type: ignore[arg-type]
        bias if bias is not None else x.new_empty(0),  # type: ignore[union-attr]
    )


def _causal_conv1d_autograd_bwd(
    ctx: torch.autograd.function.FunctionCtx,
    dy: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
    x, weight, bias_tok = ctx.saved_tensors
    has_bias = bool(ctx.has_bias)  # type: ignore[attr-defined]
    bias = bias_tok if has_bias else None
    need_dx = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[1])
    need_db = bool(has_bias and ctx.needs_input_grad[2])
    dx, dw, db = torch.ops.torchtitan_ep.causal_conv1d_bwd(
        dy,
        x,
        weight,
        bias,
        bool(ctx.use_silu),  # type: ignore[attr-defined]
        need_dx,
        need_dw,
        need_db,
    )
    return (
        dx if need_dx else None,
        dw if need_dw else None,
        db if need_db else None,
        None,
    )


_causal_conv1d_fwd_op.register_autograd(
    _causal_conv1d_autograd_bwd,
    setup_context=_setup_causal_conv1d_ctx,
)


def fused_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Execute fused causal depthwise 1D convolution (+ optional bias and SiLU).

    Args:
        x: Input activations of shape ``(B, D, S)``.
        weight: Depthwise convolution weights of shape ``(D, K)`` (or ``(D, 1, K)``).
        bias: Optional per-channel bias of shape ``(D,)``.
        activation: ``None``, ``"silu"``, or ``"swish"``.
    """
    w_2d = weight.squeeze(1) if weight.ndim == 3 else weight
    if activation in (None, ""):
        use_silu = False
    elif activation in ("silu", "swish"):
        use_silu = True
    else:
        raise ValueError(f"Unsupported fused_causal_conv1d activation: {activation!r}")
    if (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and not x.is_meta
        and not isinstance(x, FakeTensor)
        and not isinstance(w_2d, FakeTensor)
    ):
        ext_out = try_external_causal_conv1d(x, w_2d, bias=bias, activation=activation)
        if ext_out is not None:
            return ext_out
    return torch.ops.torchtitan_ep.causal_conv1d_fwd(x, w_2d, bias, use_silu)


def _node_shape(node: Any) -> tuple[int, ...] | None:
    """Extract static concrete integer tensor shape from an FX node's metadata, if known."""
    if not isinstance(node, fx.Node):
        return None
    val = node.meta.get("example_value")
    if isinstance(val, torch.Tensor):
        shape: list[int] = []
        for s in val.shape:
            if isinstance(s, int):
                shape.append(s)
            else:
                return None
        return tuple(shape)
    tmeta = node.meta.get("tensor_meta")
    if tmeta is not None and hasattr(tmeta, "shape"):
        raw_shape = tmeta.shape
        if all(isinstance(s, int) for s in raw_shape):
            return tuple(int(s) for s in raw_shape)
    return None


def _as_int_1d(val: Any, default: int) -> int | None:
    if val is None:
        return default
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, (tuple, list)) and len(val) == 1 and isinstance(val[0], int):
        return int(val[0])
    return None


def _is_full_slice(obj: Any) -> bool:
    return isinstance(obj, slice) and obj.start is None and obj.stop is None and obj.step is None


def _matches_causal_crop_slice(idx: Any, seq_len: int, pad: int) -> bool:
    """Return True if ``idx`` selects ``[:, :, :seq_len]`` (or ``[..., :seq_len]``)."""
    if not isinstance(idx, tuple):
        return False
    if len(idx) == 3 and _is_full_slice(idx[0]) and _is_full_slice(idx[1]):
        last = idx[2]
    elif len(idx) == 2 and idx[0] is Ellipsis:
        last = idx[1]
    else:
        return False
    if not isinstance(last, slice) or last.step not in (None, 1):
        return False
    if last.start not in (None, 0):
        return False
    if last.stop == seq_len:
        return True
    if pad > 0 and last.stop == -pad:
        return True
    return False


def _match_optional_silu(node: fx.Node) -> fx.Node | None:
    """If ``node`` has a single user applying non-inplace SiLU, return that user node."""
    if len(node.users) != 1:
        return None
    user = next(iter(node.users))
    silu_targets = tuple(
        fn
        for fn in (F.silu, getattr(torch._C._nn, "silu", None), getattr(torch, "silu", None))
        if fn is not None
    )
    if user.op == "call_function" and user.target in silu_targets:
        if len(user.args) >= 1 and user.args[0] is node and not user.kwargs.get("inplace", False):
            return user
    if user.op == "call_method" and user.target == "silu":
        if len(user.args) == 1 and user.args[0] is node and not user.kwargs:
            return user
    return None


class FusedCausalConv1dPass:
    """General pre-AOT FX rewrite pass fusing causal depthwise ``conv1d`` (+ SiLU) subgraphs.

    Recognizes both standard PyTorch causal depthwise convolution idioms:
    1. Right-padded convolution followed by causal crop:
       ``F.conv1d(x, w, b, stride=1, padding=K-1, dilation=1, groups=D)[:, :, :S]``
       (plus optional trailing ``F.silu``).
    2. Explicit left zero-padding followed by unpadded convolution:
       ``F.conv1d(F.pad(x, (K-1, 0)), w, b, stride=1, padding=0, dilation=1, groups=D)``
       (plus optional trailing ``F.silu``).

    Rewrites every matched subgraph into ``fused_causal_conv1d(x, w, b, activation=...)``
    backed by ``torchtitan_ep::causal_conv1d_fwd`` / ``causal_conv1d_bwd`` so AOTAutograd
    automatically lowers both forward and backward to fused Triton kernels.
    """

    max_kernel_width: int = 8

    def run(self, gm: fx.GraphModule) -> int:
        """Apply causal depthwise conv1d fusion in-place and return the number of fusions."""
        graph = gm.graph
        fused_count = 0
        conv_targets = (torch.conv1d, F.conv1d)
        nodes_snapshot = list(graph.nodes)

        for node in nodes_snapshot:
            if node.op != "call_function" or node.target not in conv_targets:
                continue
            if node not in graph.nodes:
                continue

            args = node.args
            kwargs = node.kwargs
            x_node = args[0] if len(args) >= 1 else kwargs.get("input")
            w_node = args[1] if len(args) >= 2 else kwargs.get("weight")
            if x_node is None or w_node is None:
                continue
            bias_node = args[2] if len(args) >= 3 else kwargs.get("bias", None)
            stride_raw = args[3] if len(args) >= 4 else kwargs.get("stride", 1)
            pad_raw = args[4] if len(args) >= 5 else kwargs.get("padding", 0)
            dilation_raw = args[5] if len(args) >= 6 else kwargs.get("dilation", 1)
            groups_raw = args[6] if len(args) >= 7 else kwargs.get("groups", 1)

            if _as_int_1d(stride_raw, 1) != 1 or _as_int_1d(dilation_raw, 1) != 1:
                continue
            pad = _as_int_1d(pad_raw, 0)
            if pad is None or not isinstance(groups_raw, int):
                continue

            w_shape = _node_shape(w_node)
            x_shape = _node_shape(x_node)
            if w_shape is None or x_shape is None or len(w_shape) != 3 or len(x_shape) != 3:
                continue
            out_ch, in_ch_per_group, kernel_w = w_shape
            if in_ch_per_group != 1 or not (1 <= kernel_w <= self.max_kernel_width):
                continue
            if groups_raw != out_ch or x_shape[1] != out_ch:
                continue

            conv_x_node: fx.Node | None = None
            post_conv_node: fx.Node | None = None
            nodes_to_erase: list[fx.Node] = []

            # Idiom A: padding == K - 1 followed by single-user causal crop [:, :, :S].
            if pad == kernel_w - 1:
                if kernel_w == 1:
                    conv_x_node = x_node
                    post_conv_node = node
                    nodes_to_erase = [node]
                elif len(node.users) == 1:
                    crop_node = next(iter(node.users))
                    if (
                        crop_node.op == "call_function"
                        and crop_node.target is operator.getitem
                        and len(crop_node.args) == 2
                        and crop_node.args[0] is node
                        and _matches_causal_crop_slice(crop_node.args[1], x_shape[2], pad)
                    ):
                        conv_x_node = x_node
                        post_conv_node = crop_node
                        nodes_to_erase = [crop_node, node]

            # Idiom B: F.pad(orig_x, (K - 1, 0)) followed by padding == 0 conv1d.
            if conv_x_node is None and pad == 0 and kernel_w > 1:
                pad_targets = tuple(
                    fn for fn in (F.pad, getattr(torch._C._nn, "pad", None)) if fn is not None
                )
                if (
                    isinstance(x_node, fx.Node)
                    and x_node.op == "call_function"
                    and x_node.target in pad_targets
                    and len(x_node.users) == 1
                    and len(x_node.args) >= 2
                ):
                    pad_spec = x_node.args[1]
                    pad_mode = (
                        x_node.args[2] if len(x_node.args) >= 3 else x_node.kwargs.get("mode", "constant")
                    )
                    pad_val = (
                        x_node.args[3] if len(x_node.args) >= 4 else x_node.kwargs.get("value", None)
                    )
                    if (
                        isinstance(pad_spec, (tuple, list))
                        and tuple(pad_spec) == (kernel_w - 1, 0)
                        and pad_mode == "constant"
                        and pad_val in (None, 0, 0.0)
                    ):
                        orig_x = x_node.args[0]
                        orig_shape = _node_shape(orig_x)
                        if orig_shape is not None and len(orig_shape) == 3 and orig_shape[1] == out_ch:
                            conv_x_node = orig_x
                            post_conv_node = node
                            nodes_to_erase = [node, x_node]

            if conv_x_node is None or post_conv_node is None:
                continue

            silu_node = _match_optional_silu(post_conv_node)
            if silu_node is not None:
                tail_node = silu_node
                activation: str | None = "silu"
                nodes_to_erase = [silu_node, *nodes_to_erase]
            else:
                tail_node = post_conv_node
                activation = None

            with graph.inserting_before(tail_node):
                fused_node = graph.call_function(
                    fused_causal_conv1d,
                    args=(conv_x_node, w_node, bias_node),
                    kwargs={"activation": activation},
                )
                if "example_value" in tail_node.meta:
                    fused_node.meta["example_value"] = tail_node.meta["example_value"]
                if "tensor_meta" in tail_node.meta:
                    fused_node.meta["tensor_meta"] = tail_node.meta["tensor_meta"]

            tail_node.replace_all_uses_with(fused_node)
            for dead in nodes_to_erase:
                if dead in graph.nodes and not dead.users:
                    graph.erase_node(dead)
            fused_count += 1

        if fused_count > 0:
            graph.lint()
            gm.recompile()
        return fused_count


def fuse_causal_conv1d_graph(gm: fx.GraphModule) -> int:
    """Apply ``FusedCausalConv1dPass`` to a pre-AOT FX ``GraphModule`` in-place."""
    return FusedCausalConv1dPass().run(gm)
