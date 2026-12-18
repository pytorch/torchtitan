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
from torch._subclasses.fake_tensor import FakeTensor


def _can_run_triton_cuda(t: torch.Tensor) -> bool:
    return bool(_HAS_TRITON and t.is_cuda and not t.is_meta and not isinstance(t, FakeTensor))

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
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1)
        offs = col_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H

        row_in = gate_up_ptr + row * stride_in_m
        g = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row_in + H + offs, mask=mask, other=0.0).to(tl.float32)

        if ACT_KIND == 0:
            a = g * tl.sigmoid(g)
        elif ACT_KIND == 1:
            k = 0.7978845608028654
            inner = k * (g + 0.044715 * g * g * g)
            t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
            a = 0.5 * g * (1.0 + t)
        elif ACT_KIND == 2:
            cdf = 0.5 * (1.0 + tl.math.erf(g * 0.7071067811865475))
            a = g * cdf
        else:
            a = tl.where(g > 0.0, g, 0.0)

        res = a * u
        tl.store(out_ptr + row * stride_out_m + offs, res, mask=mask)

    @triton.jit
    def _gated_act_bwd_kernel(
        gate_up_ptr,
        grad_act_ptr,
        grad_gate_up_ptr,
        act_ptr,
        M,
        H,
        stride_gu_m,
        stride_ga_m,
        stride_ggu_m,
        stride_act_m,
        ACT_KIND: tl.constexpr,
        SAVE_ACT: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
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
        if SAVE_ACT:
            tl.store(act_ptr + row * stride_act_m + offs, a * u, mask=mask)

    @triton.jit
    def _dispatch_gather_and_inv_order_kernel(
        hidden_ptr,
        weights_ptr,
        send_order_ptr,
        inv_order_ptr,
        sorted_tok_ptr,
        sorted_w_ptr,
        payload_ptr,
        D,
        TOP_K: tl.constexpr,
        stride_x_n,
        stride_pay_m,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1)
        orig_pos = tl.load(send_order_ptr + row).to(tl.int64)
        tok_id = orig_pos // TOP_K

        if col_blk == 0:
            tl.store(inv_order_ptr + orig_pos, row)
            tl.store(sorted_tok_ptr + row, tok_id)
            w_val = tl.load(weights_ptr + orig_pos)
            tl.store(sorted_w_ptr + row, w_val)

        offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        x_val = tl.load(hidden_ptr + tok_id * stride_x_n + offs, mask=mask)
        tl.store(payload_ptr + row * stride_pay_m + offs, x_val, mask=mask)

    @triton.jit
    def _ep_block_permute_table_kernel(
        counts_ptr,
        src_starts_ptr,
        dst_starts_ptr,
        flat_counts_ptr,
        tokens_per_local_ptr,
        offs_i32_ptr,
        P: tl.constexpr,
        E: tl.constexpr,
        P_PAD: tl.constexpr,
        E_PAD: tl.constexpr,
    ):
        r = tl.arange(0, P_PAD)[:, None]
        e = tl.arange(0, E_PAD)[None, :]
        mask = (r < P) & (e < E)
        idx = r * E + e

        c = tl.load(counts_ptr + idx, mask=mask, other=0).to(tl.int64)
        tl.store(flat_counts_ptr + idx, c, mask=mask)

        # Row-major exclusive prefix sum -> src_starts[r, e]
        row_sum = tl.sum(c, axis=1)
        row_base = tl.cumsum(row_sum, axis=0) - row_sum
        in_row = tl.cumsum(c, axis=1) - c
        src_starts = row_base[:, None] + in_row
        tl.store(src_starts_ptr + idx, src_starts, mask=mask)

        # Column-major exclusive prefix sum -> dst_starts[r, e], plus expert counts & int32 offs
        col_sum = tl.sum(c, axis=0)
        col_inc = tl.cumsum(col_sum, axis=0)
        col_base = col_inc - col_sum
        in_col = tl.cumsum(c, axis=0) - c
        dst_starts = col_base[None, :] + in_col
        tl.store(dst_starts_ptr + idx, dst_starts, mask=mask)

        e_1d = tl.arange(0, E_PAD)
        e_mask = e_1d < E
        tl.store(tokens_per_local_ptr + e_1d, col_sum, mask=e_mask)
        tl.store(offs_i32_ptr + e_1d, col_inc.to(tl.int32), mask=e_mask)

    @triton.jit
    def _ep_block_permute_kernel(
        src_ptr,
        dst_ptr,
        src_off_ptr,
        dst_off_ptr,
        counts_ptr,
        D,
        stride_src_m,
        stride_dst_m,
        ROW_CHUNKS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid0 = tl.program_id(0)
        col_blk = tl.program_id(1)
        blk_id = pid0 // ROW_CHUNKS
        chunk_id = pid0 % ROW_CHUNKS

        cnt = tl.load(counts_ptr + blk_id).to(tl.int64)
        if cnt <= chunk_id:
            return
        s_base = tl.load(src_off_ptr + blk_id).to(tl.int64)
        d_base = tl.load(dst_off_ptr + blk_id).to(tl.int64)

        offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        for i in range(chunk_id, cnt, ROW_CHUNKS):
            val = tl.load(src_ptr + (s_base + i) * stride_src_m + offs, mask=mask)
            tl.store(dst_ptr + (d_base + i) * stride_dst_m + offs, val, mask=mask)

    @triton.jit
    def _combine_bwd_prep_kernel(
        grad_out_ptr,
        tok_ids_ptr,
        weights_ptr,
        returned_ptr,
        send_order_ptr,
        grad_ret_ptr,
        grad_w_ptr,
        D,
        stride_go_m,
        stride_ret_m,
        stride_gret_m,
        HAS_SEND_ORDER: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tok_id = tl.load(tok_ids_ptr + row).to(tl.int64)
        w = tl.load(weights_ptr + row).to(tl.float32)

        acc = tl.zeros((), dtype=tl.float32)
        for start in range(0, D, BLOCK_D):
            offs = start + tl.arange(0, BLOCK_D)
            mask = offs < D
            go = tl.load(grad_out_ptr + tok_id * stride_go_m + offs, mask=mask, other=0.0).to(tl.float32)
            ret = tl.load(returned_ptr + row * stride_ret_m + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(grad_ret_ptr + row * stride_gret_m + offs, go * w, mask=mask)
            acc = acc + tl.sum(go * ret, axis=0)
        if HAS_SEND_ORDER:
            out_pos = tl.load(send_order_ptr + row).to(tl.int64)
            tl.store(grad_w_ptr + out_pos, acc)
        else:
            tl.store(grad_w_ptr + row, acc)

    @triton.jit
    def _gather_weighted_combine_kernel(
        returned_ptr,
        inv_order_ptr,
        topk_weights_ptr,
        out_ptr,
        D,
        TOP_K: tl.constexpr,
        stride_ret_m,
        stride_inv_n,
        stride_w_n,
        stride_out_n,
        WEIGHTED: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1)
        offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(0, TOP_K):
            slot = tl.load(inv_order_ptr + tok * stride_inv_n + k).to(tl.int64)
            val = tl.load(returned_ptr + slot * stride_ret_m + offs, mask=mask, other=0.0).to(tl.float32)
            if WEIGHTED:
                w = tl.load(topk_weights_ptr + tok * stride_w_n + k).to(tl.float32)
                acc = acc + val * w
            else:
                acc = acc + val
        tl.store(out_ptr + tok * stride_out_n + offs, acc, mask=mask)

    @triton.jit
    def _quantize_fp8_rowwise_single_pass_kernel(
        x_ptr,
        q_ptr,
        scale_ptr,
        C,
        stride_x_r,
        stride_q_r,
        FP8_MAX: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        x = tl.load(x_ptr + row * stride_x_r + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax, 1e-12) / FP8_MAX
        inv_scale = 1.0 / scale
        q = tl.minimum(tl.maximum(x * inv_scale, -FP8_MAX), FP8_MAX)
        tl.store(scale_ptr + row, scale)
        tl.store(q_ptr + row * stride_q_r + offs, q, mask=mask)

    @triton.jit
    def _quantize_fp8_rowwise_loop_kernel(
        x_ptr,
        q_ptr,
        scale_ptr,
        C,
        stride_x_r,
        stride_q_r,
        FP8_MAX: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        amax = tl.zeros((), dtype=tl.float32)
        for start in range(0, C, BLOCK_C):
            offs = start + tl.arange(0, BLOCK_C)
            mask = offs < C
            x = tl.load(x_ptr + row * stride_x_r + offs, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
        scale = tl.maximum(amax, 1e-12) / FP8_MAX
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for start in range(0, C, BLOCK_C):
            offs = start + tl.arange(0, BLOCK_C)
            mask = offs < C
            x = tl.load(x_ptr + row * stride_x_r + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.minimum(tl.maximum(x * inv_scale, -FP8_MAX), FP8_MAX)
            tl.store(q_ptr + row * stride_q_r + offs, q, mask=mask)

    @triton.jit
    def _quantize_fp8_blockwise_1x128_kernel(
        x_ptr,
        q_ptr,
        scale_ptr,
        R,
        K,
        stride_x_r,
        stride_q_r,
        stride_s_r,
        FP8_MAX: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = (offs_r[:, None] < R) & (offs_k[None, :] < K)
        x = tl.load(
            x_ptr + offs_r[:, None] * stride_x_r + offs_k[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax, 1e-12) / FP8_MAX
        inv_scale = 1.0 / scale
        q = tl.minimum(tl.maximum(x * inv_scale[:, None], -FP8_MAX), FP8_MAX)
        tl.store(scale_ptr + offs_r * stride_s_r + pid_k, scale, mask=offs_r < R)
        tl.store(q_ptr + offs_r[:, None] * stride_q_r + offs_k[None, :], q, mask=mask)

    @triton.jit
    def _quantize_fp8_blockwise_128x128_kernel(
        w_ptr,
        q_ptr,
        scale_ptr,
        N,
        K,
        stride_w_b,
        stride_w_n,
        stride_q_b,
        stride_q_n,
        stride_s_b,
        stride_s_n,
        FP8_MAX: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SUB_N: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        pid_k = tl.program_id(2).to(tl.int64)
        base_n = pid_n * BLOCK_N
        base_k = pid_k * BLOCK_K
        offs_k = base_k + tl.arange(0, BLOCK_K)
        w_base = w_ptr + pid_b * stride_w_b
        q_base = q_ptr + pid_b * stride_q_b

        amax = tl.zeros((), dtype=tl.float32)
        for sub in tl.static_range(0, BLOCK_N, SUB_N):
            offs_n = base_n + sub + tl.arange(0, SUB_N)
            mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
            vals = tl.load(
                w_base + offs_n[:, None] * stride_w_n + offs_k[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(vals)))

        scale = tl.maximum(amax, 1e-12) / FP8_MAX
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + pid_b * stride_s_b + pid_n * stride_s_n + pid_k, scale)

        for sub in tl.static_range(0, BLOCK_N, SUB_N):
            offs_n = base_n + sub + tl.arange(0, SUB_N)
            mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
            vals = tl.load(
                w_base + offs_n[:, None] * stride_w_n + offs_k[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            q = tl.minimum(tl.maximum(vals * inv_scale, -FP8_MAX), FP8_MAX)
            tl.store(q_base + offs_n[:, None] * stride_q_n + offs_k[None, :], q, mask=mask)

    @triton.jit
    def _ce_chunk_loss_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        V,
        stride_m,
        ignore_index,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tgt = tl.load(targets_ptr + row).to(tl.int64)
        if tgt == ignore_index:
            tl.store(losses_ptr + row, 0.0)
        else:
            row_ptr = logits_ptr + row * stride_m
            m = tl.full((), -1e38, dtype=tl.float32)
            d = tl.zeros((), dtype=tl.float32)
            for start in range(0, V, BLOCK_V):
                offs = start + tl.arange(0, BLOCK_V)
                mask = offs < V
                x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
                blk_m = tl.max(x, axis=0)
                new_m = tl.maximum(m, blk_m)
                d = d * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
                m = new_m
            lse = m + tl.log(d)
            tgt_logit = tl.load(row_ptr + tgt).to(tl.float32)
            tl.store(losses_ptr + row, lse - tgt_logit)

    @triton.jit
    def _ce_chunk_grad_inplace_kernel(
        logits_ptr,
        targets_ptr,
        scale_ptr,
        V,
        stride_m,
        ignore_index,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tgt = tl.load(targets_ptr + row).to(tl.int64)
        row_ptr = logits_ptr + row * stride_m
        if tgt == ignore_index:
            z = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for start in range(0, V, BLOCK_V):
                offs = start + tl.arange(0, BLOCK_V)
                mask = offs < V
                tl.store(row_ptr + offs, z, mask=mask)
        else:
            scale = tl.load(scale_ptr).to(tl.float32)
            m = tl.full((), -1e38, dtype=tl.float32)
            d = tl.zeros((), dtype=tl.float32)
            for start in range(0, V, BLOCK_V):
                offs = start + tl.arange(0, BLOCK_V)
                mask = offs < V
                x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
                blk_m = tl.max(x, axis=0)
                new_m = tl.maximum(m, blk_m)
                d = d * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
                m = new_m
            lse = m + tl.log(d)
            for start in range(0, V, BLOCK_V):
                offs = start + tl.arange(0, BLOCK_V)
                mask = offs < V
                x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
                p = tl.exp(x - lse)
                p = tl.where(offs == tgt, p - 1.0, p)
                tl.store(row_ptr + offs, p * scale, mask=mask)

    @triton.jit
    def _ce_chunk_loss_and_grad_inplace_kernel(
        logits_ptr,
        targets_ptr,
        scale_ptr,
        losses_ptr,
        V,
        stride_m,
        ignore_index,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tgt = tl.load(targets_ptr + row).to(tl.int64)
        row_ptr = logits_ptr + row * stride_m
        if tgt == ignore_index:
            tl.store(losses_ptr + row, 0.0)
            z = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for start in range(0, V, BLOCK_V):
                offs = start + tl.arange(0, BLOCK_V)
                mask = offs < V
                tl.store(row_ptr + offs, z, mask=mask)
        else:
            scale = tl.load(scale_ptr).to(tl.float32)
            m = tl.full((), -1e38, dtype=tl.float32)
            d = tl.zeros((), dtype=tl.float32)
            for start in range(0, V, BLOCK_V):
                offs = start + tl.arange(0, BLOCK_V)
                mask = offs < V
                x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
                blk_m = tl.max(x, axis=0)
                new_m = tl.maximum(m, blk_m)
                d = d * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
                m = new_m
            lse = m + tl.log(d)
            tgt_logit = tl.load(row_ptr + tgt).to(tl.float32)
            tl.store(losses_ptr + row, lse - tgt_logit)
            for start in range(0, V, BLOCK_V):
                offs = start + tl.arange(0, BLOCK_V)
                mask = offs < V
                x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
                p = tl.exp(x - lse)
                p = tl.where(offs == tgt, p - 1.0, p)
                tl.store(row_ptr + offs, p * scale, mask=mask)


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


def _fused_gated_act_bwd_impl(
    gate_up: torch.Tensor,
    grad_act: torch.Tensor,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    return_act: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    M = int(gate_up.shape[0])
    H = int(gate_up.shape[-1]) // 2
    if M == 0:
        empty_act = gate_up.new_empty((0, H)) if return_act else None
        return torch.empty_like(gate_up), empty_act
    kind = _classify_act_fn(act_fn)
    if _HAS_TRITON and gate_up.is_cuda and kind is not None:
        gu_c = gate_up.contiguous()
        ga_c = grad_act.contiguous()
        grad_gu = torch.empty((M, 2 * H), dtype=gu_c.dtype, device=gu_c.device)
        act_out = torch.empty((M, H), dtype=gu_c.dtype, device=gu_c.device) if return_act else ga_c
        block_h = 512 if H <= 512 else 1024
        grid = (M, triton.cdiv(H, block_h))
        _gated_act_bwd_kernel[grid](
            gu_c,
            ga_c,
            grad_gu,
            act_out,
            M,
            H,
            gu_c.stride(0),
            ga_c.stride(0),
            grad_gu.stride(0),
            act_out.stride(0),
            ACT_KIND=kind,
            SAVE_ACT=return_act,
            BLOCK_H=block_h,
        )
        return grad_gu, (act_out if return_act else None)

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
    act_val = (a_g * up) if return_act else None
    return torch.cat((grad_gate, grad_up), dim=-1), act_val


def fused_gated_act_bwd(
    gate_up: torch.Tensor,
    grad_act: torch.Tensor,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute contiguous ``[grad_gate, grad_up]`` in a single fused Triton kernel on CUDA."""
    grad_gu, _ = _fused_gated_act_bwd_impl(gate_up, grad_act, act_fn, return_act=False)
    return grad_gu


def fused_gated_act_bwd_with_act(
    gate_up: torch.Tensor,
    grad_act: torch.Tensor,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute both ``[grad_gate, grad_up]`` and ``act = act_fn(gate) * up`` in one HBM sweep."""
    grad_gu, act_val = _fused_gated_act_bwd_impl(gate_up, grad_act, act_fn, return_act=True)
    assert act_val is not None
    return grad_gu, act_val


def fused_dispatch_gather_and_inv_order(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    send_order: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch Triton kernel replacing ``arange + scatter_ + 3x index_select`` in EP dispatch.

    Returns ``(inv_order_2d, sorted_token_ids, sorted_weights, send_payload)`` with contiguous
    ``send_payload`` ready for NCCL ``all_to_all_single``.
    """
    num_tokens, D = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    num_routed = int(send_order.numel())
    if num_routed == 0:
        return (
            torch.empty((num_tokens, top_k), dtype=send_order.dtype, device=send_order.device),
            torch.empty((0,), dtype=torch.long, device=send_order.device),
            torch.empty((0,), dtype=topk_weights.dtype, device=topk_weights.device),
            hidden_states.new_empty((0, D)),
        )
    if _HAS_TRITON and hidden_states.is_cuda:
        x_c = hidden_states.detach().contiguous()
        w_c = topk_weights.reshape(-1).contiguous()
        so_c = send_order.contiguous()
        inv_order = torch.empty((num_routed,), dtype=so_c.dtype, device=so_c.device)
        sorted_token_ids = torch.empty((num_routed,), dtype=torch.long, device=so_c.device)
        sorted_weights = torch.empty((num_routed,), dtype=w_c.dtype, device=w_c.device)
        send_payload = torch.empty((num_routed, D), dtype=x_c.dtype, device=x_c.device)
        block_d = 512 if D <= 512 else 1024
        grid = (num_routed, triton.cdiv(D, block_d))
        _dispatch_gather_and_inv_order_kernel[grid](
            x_c,
            w_c,
            so_c,
            inv_order,
            sorted_token_ids,
            sorted_weights,
            send_payload,
            D,
            TOP_K=int(top_k),
            stride_x_n=x_c.stride(0),
            stride_pay_m=send_payload.stride(0),
            BLOCK_D=block_d,
        )
        return inv_order.view(num_tokens, top_k), sorted_token_ids, sorted_weights, send_payload

    inv_order = torch.empty_like(send_order)
    inv_order.scatter_(
        0,
        send_order,
        torch.arange(num_routed, device=send_order.device, dtype=send_order.dtype),
    )
    sorted_token_ids = torch.div(send_order, top_k, rounding_mode="floor").to(dtype=torch.long)
    sorted_weights = topk_weights.reshape(-1).index_select(0, send_order)
    send_payload = hidden_states.detach().index_select(0, sorted_token_ids).contiguous()
    return inv_order.view(num_tokens, top_k), sorted_token_ids, sorted_weights, send_payload


def compute_ep_block_permute_table(
    recv_counts_per_rank: torch.Tensor,
    *,
    return_offs: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Compute ``(src_starts, dst_starts, flat_counts, tokens_per_local[, offs_i32])`` for EP block transpose.

    Tokens received from ``all_to_all_single`` arrive in contiguous ``(rank, local_expert)``
    blocks of sizes ``recv_counts_per_rank[r, e]``. Transposing those blocks into
    ``(local_expert, rank)`` order for ``torch._grouped_mm`` is purely deterministic from
    the ``[P, E_local]`` count table -- collapsing 11 small ATen prefix/transpose ops into
    one single-CTA Triton kernel on CUDA.
    """
    ep_size, experts_per_rank = int(recv_counts_per_rank.shape[0]), int(recv_counts_per_rank.shape[1])
    num_blocks = ep_size * experts_per_rank
    if _HAS_TRITON and recv_counts_per_rank.is_cuda and ep_size > 0 and experts_per_rank > 0:
        p_pad = triton.next_power_of_2(ep_size)
        e_pad = triton.next_power_of_2(experts_per_rank)
        if p_pad * e_pad <= 1024:
            counts_c = recv_counts_per_rank.contiguous()
            dev = counts_c.device
            src_starts = torch.empty((num_blocks,), dtype=torch.int64, device=dev)
            dst_starts = torch.empty((num_blocks,), dtype=torch.int64, device=dev)
            flat_counts = torch.empty((num_blocks,), dtype=torch.int64, device=dev)
            tokens_per_local = torch.empty((experts_per_rank,), dtype=torch.int64, device=dev)
            offs_i32 = torch.empty((experts_per_rank,), dtype=torch.int32, device=dev)
            _ep_block_permute_table_kernel[(1,)](
                counts_c,
                src_starts,
                dst_starts,
                flat_counts,
                tokens_per_local,
                offs_i32,
                P=ep_size,
                E=experts_per_rank,
                P_PAD=p_pad,
                E_PAD=e_pad,
            )
            if return_offs:
                return src_starts, dst_starts, flat_counts, tokens_per_local, offs_i32
            return src_starts, dst_starts, flat_counts, tokens_per_local

    flat_counts = recv_counts_per_rank.reshape(-1).to(dtype=torch.int64).contiguous()
    src_starts = torch.cumsum(flat_counts, dim=0) - flat_counts

    counts_er = recv_counts_per_rank.transpose(0, 1).contiguous().reshape(-1).to(dtype=torch.int64)
    dst_starts_er = torch.cumsum(counts_er, dim=0) - counts_er
    dst_starts = (
        dst_starts_er.view(experts_per_rank, ep_size).transpose(0, 1).contiguous().reshape(-1)
    )
    tokens_per_local = recv_counts_per_rank.sum(dim=0).to(dtype=torch.int64)
    if return_offs:
        offs_i32 = torch.cumsum(tokens_per_local, dim=0, dtype=torch.int32)
        return src_starts, dst_starts, flat_counts, tokens_per_local, offs_i32
    return src_starts, dst_starts, flat_counts, tokens_per_local


def fused_ep_block_permute(
    src: torch.Tensor,
    src_starts: torch.Tensor,
    dst_starts: torch.Tensor,
    flat_counts: torch.Tensor,
) -> torch.Tensor:
    """Coalesced block-transpose copy mapping ``src[src_starts[b]:+c] -> dst[dst_starts[b]:+c]``.

    Passing ``(src_starts, dst_starts)`` sorts ``(rank, expert) -> (expert, rank)``;
    swapping to ``(dst_starts, src_starts)`` performs the exact inverse unsort without
    random-scatter ``index_copy_``.
    """
    num_rows, D = int(src.shape[0]), int(src.shape[1])
    if num_rows == 0 or flat_counts.numel() == 0:
        return src.new_empty((num_rows, D))
    if _HAS_TRITON and src.is_cuda:
        src_c = src.contiguous()
        dst = torch.empty((num_rows, D), dtype=src_c.dtype, device=src_c.device)
        num_blocks = int(flat_counts.numel())
        row_chunks = 1 if num_blocks >= 64 else 4
        block_d = 512 if D <= 512 else 1024
        grid = (num_blocks * row_chunks, triton.cdiv(D, block_d))
        _ep_block_permute_kernel[grid](
            src_c,
            dst,
            src_starts,
            dst_starts,
            flat_counts,
            D,
            stride_src_m=src_c.stride(0),
            stride_dst_m=dst.stride(0),
            ROW_CHUNKS=row_chunks,
            BLOCK_D=block_d,
        )
        return dst

    dst = torch.empty((num_rows, D), dtype=src.dtype, device=src.device)
    s_list = src_starts.tolist()
    d_list = dst_starts.tolist()
    c_list = flat_counts.tolist()
    for s_off, d_off, cnt in zip(s_list, d_list, c_list, strict=True):
        if cnt > 0:
            dst[d_off : d_off + cnt].copy_(src[s_off : s_off + cnt])
    return dst


def fused_combine_bwd_prep(
    grad_out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    returned_unweighted: torch.Tensor,
    weight_dtype: torch.dtype,
    *,
    send_order: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass gather + scale + dot-product (+ optional scatter) for EP combine backward."""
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
        has_so = send_order is not None
        so_c = send_order.contiguous() if has_so else tok_c
        grad_ret = torch.empty((num_routed, D), dtype=go_c.dtype, device=go_c.device)
        grad_w = torch.empty((num_routed,), dtype=weight_dtype, device=go_c.device)
        block_d = 1024 if D >= 1024 else 512
        _combine_bwd_prep_kernel[(num_routed,)](
            go_c,
            tok_c,
            w_c,
            ret_c,
            so_c,
            grad_ret,
            grad_w,
            D,
            go_c.stride(0),
            ret_c.stride(0),
            grad_ret.stride(0),
            HAS_SEND_ORDER=has_so,
            BLOCK_D=block_d,
        )
        return grad_ret, grad_w

    grad_weighted = grad_out.index_select(0, sorted_token_ids)
    grad_ret = grad_weighted * sorted_weights.to(dtype=grad_weighted.dtype).unsqueeze(-1)
    grad_sorted_w = (grad_weighted * returned_unweighted).sum(dim=-1).to(dtype=weight_dtype)
    if send_order is not None:
        grad_flat_w = torch.empty_like(grad_sorted_w)
        grad_flat_w.index_copy_(0, send_order, grad_sorted_w)
        return grad_ret, grad_flat_w
    return grad_ret, grad_sorted_w


def fused_gather_weighted_combine_fwd(
    returned: torch.Tensor,
    inv_order_2d: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Atomic-free deterministic Triton gather-weighted-sum replacing ``mul + index_add_``."""
    num_tokens, top_k = int(inv_order_2d.shape[0]), int(inv_order_2d.shape[1])
    D = int(returned.shape[-1])
    if num_tokens == 0:
        return returned.new_empty((0, D))
    if _HAS_TRITON and returned.is_cuda and top_k <= 16:
        ret_c = returned.contiguous()
        inv_c = inv_order_2d.contiguous()
        w_c = topk_weights.contiguous()
        out = torch.empty((num_tokens, D), dtype=ret_c.dtype, device=ret_c.device)
        block_d = 512 if D <= 512 else 1024
        grid = (num_tokens, triton.cdiv(D, block_d))
        _gather_weighted_combine_kernel[grid](
            ret_c,
            inv_c,
            w_c,
            out,
            D,
            TOP_K=top_k,
            stride_ret_m=ret_c.stride(0),
            stride_inv_n=inv_c.stride(0),
            stride_w_n=w_c.stride(0),
            stride_out_n=out.stride(0),
            WEIGHTED=True,
            BLOCK_D=block_d,
        )
        return out
    gathered = returned.index_select(0, inv_order_2d.reshape(-1)).view(num_tokens, top_k, D)
    return (gathered * topk_weights.to(dtype=gathered.dtype).unsqueeze(-1)).sum(dim=1)


def fused_gather_sum_bwd(
    grad_send_payload: torch.Tensor,
    inv_order_2d: torch.Tensor,
) -> torch.Tensor:
    """Atomic-free deterministic Triton gather-sum replacing ``new_zeros + index_add_``."""
    num_tokens, top_k = int(inv_order_2d.shape[0]), int(inv_order_2d.shape[1])
    D = int(grad_send_payload.shape[-1])
    if num_tokens == 0:
        return grad_send_payload.new_empty((0, D))
    if _HAS_TRITON and grad_send_payload.is_cuda and top_k <= 16:
        g_c = grad_send_payload.contiguous()
        inv_c = inv_order_2d.contiguous()
        out = torch.empty((num_tokens, D), dtype=g_c.dtype, device=g_c.device)
        block_d = 512 if D <= 512 else 1024
        grid = (num_tokens, triton.cdiv(D, block_d))
        _gather_weighted_combine_kernel[grid](
            g_c,
            inv_c,
            g_c,  # unused when WEIGHTED=False
            out,
            D,
            TOP_K=top_k,
            stride_ret_m=g_c.stride(0),
            stride_inv_n=inv_c.stride(0),
            stride_w_n=0,
            stride_out_n=out.stride(0),
            WEIGHTED=False,
            BLOCK_D=block_d,
        )
        return out
    return grad_send_payload.index_select(0, inv_order_2d.reshape(-1)).view(num_tokens, top_k, D).sum(dim=1)


def fused_ce_chunk_loss_sum(
    logits_c: torch.Tensor,
    targets_c: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute sum cross-entropy loss over a chunk without allocating an FP32 ``[C, V]`` copy."""
    C, V = int(logits_c.shape[0]), int(logits_c.shape[1])
    if C == 0:
        return logits_c.new_zeros((), dtype=torch.float32)
    if _HAS_TRITON and logits_c.is_cuda:
        l_c = logits_c.contiguous()
        t_c = targets_c.contiguous()
        losses = torch.empty((C,), dtype=torch.float32, device=l_c.device)
        block_v = 4096 if V >= 4096 else 1024
        _ce_chunk_loss_kernel[(C,)](
            l_c,
            t_c,
            losses,
            V,
            l_c.stride(0),
            int(ignore_index),
            BLOCK_V=block_v,
        )
        return losses.sum()
    return F.cross_entropy(
        logits_c.float(),
        targets_c,
        ignore_index=ignore_index,
        reduction="sum",
    )


def fused_ce_chunk_grad_inplace(
    logits_c: torch.Tensor,
    targets_c: torch.Tensor,
    scale: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute scaled cross-entropy gradient in-place on ``logits_c`` with zero FP32 ``[C, V]`` copy."""
    C, V = int(logits_c.shape[0]), int(logits_c.shape[1])
    if C == 0:
        return logits_c
    if _HAS_TRITON and logits_c.is_cuda:
        l_c = logits_c.contiguous()
        t_c = targets_c.contiguous()
        s_c = scale.to(dtype=torch.float32, device=l_c.device).reshape(1).contiguous()
        block_v = 4096 if V >= 4096 else 1024
        _ce_chunk_grad_inplace_kernel[(C,)](
            l_c,
            t_c,
            s_c,
            V,
            l_c.stride(0),
            int(ignore_index),
            BLOCK_V=block_v,
        )
        return l_c

    probs_c = torch.softmax(logits_c.float(), dim=-1)
    valid_c = targets_c != ignore_index
    if valid_c.any():
        rows = torch.arange(C, device=logits_c.device)[valid_c]
        probs_c[rows, targets_c[valid_c]] -= 1.0
        probs_c = probs_c * valid_c.to(dtype=probs_c.dtype).unsqueeze(-1)
    else:
        probs_c.zero_()
    return (probs_c * scale.to(dtype=torch.float32)).to(dtype=logits_c.dtype)


def fused_ce_chunk_loss_and_grad_inplace(
    logits_c: torch.Tensor,
    targets_c: torch.Tensor,
    scale: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sum loss and in-place scaled gradient in a single online-softmax Triton pass."""
    C, V = int(logits_c.shape[0]), int(logits_c.shape[1])
    if C == 0:
        return logits_c.new_zeros((), dtype=torch.float32), logits_c
    if _HAS_TRITON and logits_c.is_cuda:
        l_c = logits_c.contiguous()
        t_c = targets_c.contiguous()
        s_c = scale.to(dtype=torch.float32, device=l_c.device).reshape(1).contiguous()
        losses = torch.empty((C,), dtype=torch.float32, device=l_c.device)
        block_v = 4096 if V >= 4096 else 1024
        _ce_chunk_loss_and_grad_inplace_kernel[(C,)](
            l_c,
            t_c,
            s_c,
            losses,
            V,
            l_c.stride(0),
            int(ignore_index),
            BLOCK_V=block_v,
        )
        return losses.sum(), l_c

    loss_sum = F.cross_entropy(
        logits_c.float(),
        targets_c,
        ignore_index=ignore_index,
        reduction="sum",
    )
    grad_logits = fused_ce_chunk_grad_inplace(
        logits_c,
        targets_c,
        scale,
        ignore_index=ignore_index,
    )
    return loss_sum, grad_logits


def fused_quantize_fp8_rowwise(
    x: torch.Tensor,
    *,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    fp8_max: float = 448.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Triton rowwise FP8 quantizer along the trailing dimension.

    Supports both 2D ``[M, K]`` (returning ``scales: [M]``) and 3D ``[E, N, K]``
    (returning ``scales: [E, N]``) tensors with zero intermediate FP32 full-tensor
    allocations on CUDA.
    """
    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(f"fused_quantize_fp8_rowwise expects >=2D tensor, got shape {orig_shape}.")
    C = int(orig_shape[-1])
    x_2d = x.reshape(-1, C).contiguous()
    R = int(x_2d.shape[0])
    scale_shape = orig_shape[:-1]
    if R == 0 or C == 0:
        return (
            torch.empty(orig_shape, dtype=fp8_dtype, device=x.device),
            torch.ones(scale_shape, dtype=torch.float32, device=x.device),
        )
    if _can_run_triton_cuda(x_2d):
        q_2d = torch.empty((R, C), dtype=fp8_dtype, device=x_2d.device)
        scales_1d = torch.empty((R,), dtype=torch.float32, device=x_2d.device)
        if C <= 4096:
            block_c = max(16, triton.next_power_of_2(C))
            _quantize_fp8_rowwise_single_pass_kernel[(R,)](
                x_2d,
                q_2d,
                scales_1d,
                C,
                x_2d.stride(0),
                q_2d.stride(0),
                FP8_MAX=float(fp8_max),
                BLOCK_C=block_c,
            )
        else:
            _quantize_fp8_rowwise_loop_kernel[(R,)](
                x_2d,
                q_2d,
                scales_1d,
                C,
                x_2d.stride(0),
                q_2d.stride(0),
                FP8_MAX=float(fp8_max),
                BLOCK_C=2048,
            )
        return q_2d.view(orig_shape), scales_1d.view(scale_shape)

    x_f = x_2d.float()
    amax = x_f.abs().amax(dim=-1).clamp_min(1e-12)
    scales_1d = amax / float(fp8_max)
    q_2d = (x_f / scales_1d.unsqueeze(-1)).clamp(-float(fp8_max), float(fp8_max)).to(fp8_dtype)
    return q_2d.view(orig_shape), scales_1d.view(scale_shape)


def fused_quantize_fp8_blockwise_1x128(
    x: torch.Tensor,
    *,
    block_size: int = 128,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    fp8_max: float = 448.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Triton ``1 x 128`` blockwise FP8 quantizer for DeepSeek-V3 style activations.

    Quantizes trailing-dim chunks of ``block_size`` (128) elements independently per row,
    returning ``(q_fp8, scales_fp32)`` where ``scales_fp32`` has shape ``(*x.shape[:-1], K // 128)``.
    """
    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"fused_quantize_fp8_blockwise_1x128 expects >=2D tensor, got shape {orig_shape}."
        )
    K = int(orig_shape[-1])
    if K % block_size != 0:
        raise ValueError(f"Last dim K={K} must be divisible by block_size={block_size}.")
    x_2d = x.reshape(-1, K).contiguous()
    R = int(x_2d.shape[0])
    num_k_blocks = K // block_size
    scale_shape = (*orig_shape[:-1], num_k_blocks)
    if R == 0 or K == 0:
        return (
            torch.empty(orig_shape, dtype=fp8_dtype, device=x.device),
            torch.ones(scale_shape, dtype=torch.float32, device=x.device),
        )
    if _can_run_triton_cuda(x_2d) and block_size == 128:
        q_2d = torch.empty((R, K), dtype=fp8_dtype, device=x_2d.device)
        scales_2d = torch.empty((R, num_k_blocks), dtype=torch.float32, device=x_2d.device)
        block_r = 8
        grid = (triton.cdiv(R, block_r), num_k_blocks)
        _quantize_fp8_blockwise_1x128_kernel[grid](
            x_2d,
            q_2d,
            scales_2d,
            R,
            K,
            x_2d.stride(0),
            q_2d.stride(0),
            scales_2d.stride(0),
            FP8_MAX=float(fp8_max),
            BLOCK_R=block_r,
            BLOCK_K=128,
        )
        return q_2d.view(orig_shape), scales_2d.view(scale_shape)

    x_blk = x_2d.float().view(R, num_k_blocks, block_size)
    amax = x_blk.abs().amax(dim=-1).clamp_min(1e-12)
    scales_2d = amax / float(fp8_max)
    q_blk = (x_blk / scales_2d.unsqueeze(-1)).clamp(-float(fp8_max), float(fp8_max)).to(fp8_dtype)
    return q_blk.view(orig_shape), scales_2d.view(scale_shape)


def fused_quantize_fp8_blockwise_128x128(
    w: torch.Tensor,
    *,
    block_size: int = 128,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    fp8_max: float = 448.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton ``128 x 128`` 2D-blockwise FP8 quantizer for 2D ``[N, K]`` or 3D ``[E, N, K]`` weights."""
    orig_shape = w.shape
    if w.ndim not in (2, 3):
        raise ValueError(
            f"fused_quantize_fp8_blockwise_128x128 expects 2D or 3D tensor, got shape {orig_shape}."
        )
    N = int(orig_shape[-2])
    K = int(orig_shape[-1])
    if N % block_size != 0 or K % block_size != 0:
        raise ValueError(
            f"Weight shape {orig_shape} must have last two dims divisible by {block_size}."
        )
    B_mat = 1 if w.ndim == 2 else int(orig_shape[0])
    w_3d = w.reshape(B_mat, N, K).contiguous()
    num_n_blocks = N // block_size
    num_k_blocks = K // block_size
    scale_shape = (
        (num_n_blocks, num_k_blocks)
        if w.ndim == 2
        else (B_mat, num_n_blocks, num_k_blocks)
    )
    if B_mat == 0 or N == 0 or K == 0:
        return (
            torch.empty(orig_shape, dtype=fp8_dtype, device=w.device),
            torch.ones(scale_shape, dtype=torch.float32, device=w.device),
        )
    if _can_run_triton_cuda(w_3d) and block_size == 128:
        q_3d = torch.empty((B_mat, N, K), dtype=fp8_dtype, device=w_3d.device)
        scales_3d = torch.empty(
            (B_mat, num_n_blocks, num_k_blocks),
            dtype=torch.float32,
            device=w_3d.device,
        )
        grid = (B_mat, num_n_blocks, num_k_blocks)
        _quantize_fp8_blockwise_128x128_kernel[grid](
            w_3d,
            q_3d,
            scales_3d,
            N,
            K,
            w_3d.stride(0),
            w_3d.stride(1),
            q_3d.stride(0),
            q_3d.stride(1),
            scales_3d.stride(0),
            scales_3d.stride(1),
            FP8_MAX=float(fp8_max),
            BLOCK_N=128,
            BLOCK_K=128,
            SUB_N=32,
        )
        return q_3d.view(orig_shape), scales_3d.view(scale_shape)

    w_blk = w_3d.float().view(B_mat, num_n_blocks, block_size, num_k_blocks, block_size)
    amax = w_blk.abs().amax(dim=(2, 4)).clamp_min(1e-12)
    scales_3d = amax / float(fp8_max)
    q_blk = (
        (w_blk / scales_3d.unsqueeze(2).unsqueeze(4))
        .clamp(-float(fp8_max), float(fp8_max))
        .to(fp8_dtype)
    )
    return q_blk.reshape(orig_shape), scales_3d.view(scale_shape)
