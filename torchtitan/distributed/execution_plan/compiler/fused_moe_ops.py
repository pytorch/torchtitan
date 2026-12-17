# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fused Triton kernels for dynamic-shape MoE gated activations and combine backward.

Purpose and Design Rationale
----------------------------
Inside static-shape EP custom operators (``parallel/ep_ops.py``), routed token batches
have data-dependent row counts ``M_recv`` that vary every layer and microbatch. Eager
PyTorch executes gated-MLP activations (SwiGLU / GeGLU) and combine-backward weight
gradient prep as 10+ separate elementwise kernels, reading and writing ``[M_recv, 2H]``
tensors from HBM repeatedly.

This module provides zero-recompile, dynamic-row-count Triton kernels on CUDA (with exact
PyTorch fallbacks on CPU or exotic activation functions):

- ``fused_gated_act_fwd(gate_up, act_fn) -> act``: Single-pass load of ``(gate, up)``
  producing ``act_fn(gate) * up`` in one HBM sweep.
- ``fused_gated_act_bwd(gate_up, grad_act, act_fn) -> grad_gate_up``: Single-pass load
  of ``(gate, up, grad_act)`` writing contiguous ``[grad_gate, grad_up]`` directly with
  zero intermediate buffers and zero ``torch.cat``.
- ``fused_combine_bwd_prep(grad_out, sorted_token_ids, sorted_weights, returned)``:
  Single-pass gather + scale + dot-product producing ``(grad_returned, grad_sorted_w)``
  in one HBM sweep.
"""

from collections.abc import Callable
import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_ACT_SILU = 0
_ACT_GELU_TANH = 1
_ACT_GELU_ERF = 2
_ACT_RELU = 3


def _classify_act_fn(act_fn: Callable[[torch.Tensor], torch.Tensor]) -> int | None:
    act_name = getattr(act_fn, "__name__", type(act_fn).__name__).lower()
    approx = getattr(act_fn, "approximate", None)
    if act_fn is F.silu or "silu" in act_name:
        return _ACT_SILU
    if "gelu" in act_name and ("tanh" in act_name or "newgelu" in act_name or approx == "tanh"):
        return _ACT_GELU_TANH
    if act_fn is F.gelu or "gelu" in act_name:
        return _ACT_GELU_ERF
    if act_fn is F.relu or "relu" in act_name:
        return _ACT_RELU
    return None


if _HAS_TRITON:

    @triton.jit
    def _gated_act_fwd_kernel(
        gate_up_ptr,
        out_ptr,
        M,
        H,
        stride_in_m,
        stride_out_m,
        ACT_KIND: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        offs = col_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H

        row_in = gate_up_ptr + row * stride_in_m
        g = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row_in + H + offs, mask=mask, other=0.0).to(tl.float32)

        if ACT_KIND == 0:
            # SiLU: g * sigmoid(g)
            a = g * tl.sigmoid(g)
        elif ACT_KIND == 1:
            # GELU (tanh approximation): 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))
            k = 0.7978845608028654
            inner = k * (g + 0.044715 * g * g * g)
            # tanh(x) = 2*sigmoid(2*x) - 1
            t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
            a = 0.5 * g * (1.0 + t)
        elif ACT_KIND == 2:
            # Exact erf GELU
            cdf = 0.5 * (1.0 + tl.math.erf(g * 0.7071067811865475))
            a = g * cdf
        else:
            # ReLU
            a = tl.where(g > 0.0, g, 0.0)

        res = a * u
        tl.store(out_ptr + row * stride_out_m + offs, res, mask=mask)

    @triton.jit
    def _gated_act_bwd_kernel(
        gate_up_ptr,
        grad_act_ptr,
        grad_gate_up_ptr,
        M,
        H,
        stride_gu_m,
        stride_ga_m,
        stride_ggu_m,
        ACT_KIND: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        offs = col_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H

        row_gu = gate_up_ptr + row * stride_gu_m
        g = tl.load(row_gu + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row_gu + H + offs, mask=mask, other=0.0).to(tl.float32)
        da = tl.load(grad_act_ptr + row * stride_ga_m + offs, mask=mask, other=0.0).to(tl.float32)

        if ACT_KIND == 0:
            s = tl.sigmoid(g)
            a = g * s
            da_dg = s * (1.0 + g * (1.0 - s))
        elif ACT_KIND == 1:
            k = 0.7978845608028654
            g2 = g * g
            inner = k * (g + 0.044715 * g * g2)
            t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
            sech2 = 1.0 - t * t
            d_inner = k * (1.0 + 3.0 * 0.044715 * g2)
            a = 0.5 * g * (1.0 + t)
            da_dg = 0.5 * (1.0 + t) + 0.5 * g * sech2 * d_inner
        elif ACT_KIND == 2:
            cdf = 0.5 * (1.0 + tl.math.erf(g * 0.7071067811865475))
            pdf = tl.exp(-0.5 * g * g) * 0.3989422804014327
            a = g * cdf
            da_dg = cdf + g * pdf
        else:
            pos = g > 0.0
            a = tl.where(pos, g, 0.0)
            da_dg = tl.where(pos, 1.0, 0.0)

        dg = da * u * da_dg
        du = da * a
        row_out = grad_gate_up_ptr + row * stride_ggu_m
        tl.store(row_out + offs, dg, mask=mask)
        tl.store(row_out + H + offs, du, mask=mask)

    @triton.jit
    def _combine_bwd_prep_kernel(
        grad_out_ptr,
        tok_ids_ptr,
        weights_ptr,
        returned_ptr,
        grad_ret_ptr,
        grad_w_ptr,
        D,
        stride_go_m,
        stride_ret_m,
        stride_gret_m,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        tok_id = tl.load(tok_ids_ptr + row)
        w = tl.load(weights_ptr + row).to(tl.float32)

        acc = 0.0
        for start in range(0, D, BLOCK_D):
            offs = start + tl.arange(0, BLOCK_D)
            mask = offs < D
            go = tl.load(grad_out_ptr + tok_id * stride_go_m + offs, mask=mask, other=0.0).to(tl.float32)
            ret = tl.load(returned_ptr + row * stride_ret_m + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(grad_ret_ptr + row * stride_gret_m + offs, go * w, mask=mask)
            acc += tl.sum(go * ret, axis=0)
        tl.store(grad_w_ptr + row, acc)


def fused_gated_act_fwd(
    gate_up: torch.Tensor,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute ``act_fn(gate) * up`` in a single fused Triton kernel on CUDA."""
    M = int(gate_up.shape[0])
    H = int(gate_up.shape[-1]) // 2
    if M == 0:
        return gate_up.new_empty((0, H))
    kind = _classify_act_fn(act_fn)
    if _HAS_TRITON and gate_up.is_cuda and kind is not None:
        gu_c = gate_up.contiguous()
        out = torch.empty((M, H), dtype=gu_c.dtype, device=gu_c.device)
        block_h = 512 if H <= 512 else 1024
        grid = (M, triton.cdiv(H, block_h))
        _gated_act_fwd_kernel[grid](
            gu_c,
            out,
            M,
            H,
            gu_c.stride(0),
            out.stride(0),
            ACT_KIND=kind,
            BLOCK_H=block_h,
        )
        return out
    gate, up = gate_up.chunk(2, dim=-1)
    return act_fn(gate) * up


def fused_gated_act_bwd(
    gate_up: torch.Tensor,
    grad_act: torch.Tensor,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute contiguous ``[grad_gate, grad_up]`` in a single fused Triton kernel on CUDA."""
    M = int(gate_up.shape[0])
    H = int(gate_up.shape[-1]) // 2
    if M == 0:
        return torch.empty_like(gate_up)
    kind = _classify_act_fn(act_fn)
    if _HAS_TRITON and gate_up.is_cuda and kind is not None:
        gu_c = gate_up.contiguous()
        ga_c = grad_act.contiguous()
        grad_gu = torch.empty((M, 2 * H), dtype=gu_c.dtype, device=gu_c.device)
        block_h = 512 if H <= 512 else 1024
        grid = (M, triton.cdiv(H, block_h))
        _gated_act_bwd_kernel[grid](
            gu_c,
            ga_c,
            grad_gu,
            M,
            H,
            gu_c.stride(0),
            ga_c.stride(0),
            grad_gu.stride(0),
            ACT_KIND=kind,
            BLOCK_H=block_h,
        )
        return grad_gu

    gate, up = gate_up.chunk(2, dim=-1)
    if kind == _ACT_SILU:
        sig = torch.sigmoid(gate)
        a_g = gate * sig
        da_dg = sig * (1.0 + gate * (1.0 - sig))
    elif kind == _ACT_GELU_TANH:
        k = math.sqrt(2.0 / math.pi)
        g2 = gate * gate
        inner = k * (gate + 0.044715 * gate * g2)
        t = torch.tanh(inner)
        sech2 = 1.0 - t * t
        d_inner = k * (1.0 + 3.0 * 0.044715 * g2)
        a_g = 0.5 * gate * (1.0 + t)
        da_dg = 0.5 * (1.0 + t) + 0.5 * gate * sech2 * d_inner
    elif kind == _ACT_GELU_ERF:
        cdf = 0.5 * (1.0 + torch.erf(gate * 0.7071067811865475))
        pdf = torch.exp(-0.5 * gate * gate) * 0.3989422804014327
        a_g = gate * cdf
        da_dg = cdf + gate * pdf
    elif kind == _ACT_RELU:
        a_g = F.relu(gate)
        da_dg = (gate > 0).to(dtype=gate.dtype)
    else:
        a_g = act_fn(gate)
        eps = 1e-3 if gate.dtype in (torch.bfloat16, torch.float16) else 1e-5
        da_dg = (act_fn(gate + eps) - act_fn(gate - eps)) / (2.0 * eps)

    grad_gate = grad_act * up * da_dg
    grad_up = grad_act * a_g
    return torch.cat((grad_gate, grad_up), dim=-1)


def fused_combine_bwd_prep(
    grad_out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    returned_unweighted: torch.Tensor,
    weight_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass gather + scale + dot-product for EP combine backward."""
    num_routed = int(sorted_token_ids.shape[0])
    D = int(grad_out.shape[-1])
    if num_routed == 0:
        return (
            grad_out.new_empty((0, D)),
            torch.empty((0,), dtype=weight_dtype, device=grad_out.device),
        )
    if _HAS_TRITON and grad_out.is_cuda:
        go_c = grad_out.contiguous()
        ret_c = returned_unweighted.contiguous()
        tok_c = sorted_token_ids.contiguous()
        w_c = sorted_weights.contiguous()
        grad_ret = torch.empty((num_routed, D), dtype=go_c.dtype, device=go_c.device)
        grad_w_fp32 = torch.empty((num_routed,), dtype=torch.float32, device=go_c.device)
        block_d = 1024 if D >= 1024 else 512
        _combine_bwd_prep_kernel[(num_routed,)](
            go_c,
            tok_c,
            w_c,
            ret_c,
            grad_ret,
            grad_w_fp32,
            D,
            go_c.stride(0),
            ret_c.stride(0),
            grad_ret.stride(0),
            BLOCK_D=block_d,
        )
        return grad_ret, grad_w_fp32.to(dtype=weight_dtype)

    grad_weighted = grad_out.index_select(0, sorted_token_ids)
    grad_ret = grad_weighted * sorted_weights.to(dtype=grad_weighted.dtype).unsqueeze(-1)
    grad_sorted_w = (grad_weighted * returned_unweighted).sum(dim=-1).to(dtype=weight_dtype)
    return grad_ret, grad_sorted_w
