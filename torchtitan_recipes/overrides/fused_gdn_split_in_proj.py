# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyrefly: ignore-errors

"""Fused Triton override for GDN's grouped ``in_proj`` split and backward merge.

Replaces the compiled ``_split_in_proj`` rearrange in ``GDN`` with a single
vectorized Triton kernel per direction (1 launch forward, 1 launch backward),
bitwise equal to ``_split_grouped_in_proj``.

Tensor shape letters: ``T`` tokens, ``C`` channels, ``H`` value heads,
``V`` value head dim.

Example (4 key heads, 3 value heads per key head, head dim 128)::

    projected_TC [T, 4 * 1030]  per key head [q 128 | k 128 | v 384 | z 384 | a 3 | b 3]
        -> mixed_qkv_TC [T, 2560]  [q 512 | k 512 | v 1536]
           a_TH, b_TH   [T, 12]
           gate_THV     [T, 12, 128]
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from torchtitan.config import derive, override
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.tools.utils import device_type

__all__ = [
    "FusedGDNSplitInProj",
    "fused_gdn_split_in_proj",
    "fused_split_grouped_in_proj",
]


@triton.jit(do_not_specialize=["num_tokens"])
def _split_grouped_in_proj_fwd_kernel(
    proj_ptr,
    qkv_ptr,
    a_ptr,
    b_ptr,
    z_ptr,
    num_tokens,
    proj_stride_t,
    qkv_stride_t,
    a_stride_t,
    b_stride_t,
    z_stride_t,
    G: tl.constexpr,
    DQ: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    DZ: tl.constexpr,
    DA: tl.constexpr,
    DB: tl.constexpr,
    GC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_A: tl.constexpr,
) -> None:
    """Split ``projected_TC`` into contiguous ``(mixed_qkv, a, b, gate)``."""
    pid = tl.program_id(0).to(tl.int64)
    tg = pid // G
    g = pid % G
    ts = (tg * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    mt = ts < num_tokens

    row_proj = proj_ptr + ts[:, None] * proj_stride_t + g * GC
    row_qkv = qkv_ptr + ts[:, None] * qkv_stride_t

    offs_q = tl.arange(0, BLOCK_Q)[None, :]
    offs_v = tl.arange(0, BLOCK_V)[None, :]
    offs_a = tl.arange(0, BLOCK_A)[None, :]
    mq = mt[:, None] & (offs_q < DQ)
    mk = mt[:, None] & (offs_q < DK)
    mv = mt[:, None] & (offs_v < DV)
    mz = mt[:, None] & (offs_v < DZ)
    ma = mt[:, None] & (offs_a < DA)
    mb = mt[:, None] & (offs_a < DB)

    # Load all six segments before storing.
    q = tl.load(row_proj + offs_q, mask=mq)
    k = tl.load(row_proj + DQ + offs_q, mask=mk)
    v = tl.load(row_proj + (DQ + DK) + offs_v, mask=mv)
    z = tl.load(row_proj + (DQ + DK + DV) + offs_v, mask=mz)
    a = tl.load(row_proj + (DQ + DK + DV + DZ) + offs_a, mask=ma)
    b = tl.load(row_proj + (DQ + DK + DV + DZ + DA) + offs_a, mask=mb)

    tl.store(row_qkv + g * DQ + offs_q, q, mask=mq)
    tl.store(row_qkv + G * DQ + g * DK + offs_q, k, mask=mk)
    tl.store(row_qkv + G * (DQ + DK) + g * DV + offs_v, v, mask=mv)
    tl.store(z_ptr + ts[:, None] * z_stride_t + g * DZ + offs_v, z, mask=mz)
    tl.store(a_ptr + ts[:, None] * a_stride_t + g * DA + offs_a, a, mask=ma)
    tl.store(b_ptr + ts[:, None] * b_stride_t + g * DB + offs_a, b, mask=mb)


@triton.jit(do_not_specialize=["num_tokens"])
def _split_grouped_in_proj_bwd_kernel(
    dproj_ptr,
    dqkv_ptr,
    da_ptr,
    db_ptr,
    dz_ptr,
    num_tokens,
    dproj_stride_t,
    dqkv_stride_t,
    da_stride_t,
    db_stride_t,
    dz_stride_t,
    G: tl.constexpr,
    DQ: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    DZ: tl.constexpr,
    DA: tl.constexpr,
    DB: tl.constexpr,
    GC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_A: tl.constexpr,
    HAS_QKV: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_B: tl.constexpr,
    HAS_Z: tl.constexpr,
) -> None:
    """Merge ``(d_qkv, d_a, d_b, d_gate)`` back into the grouped ``in_proj`` layout."""
    pid = tl.program_id(0).to(tl.int64)
    tg = pid // G
    g = pid % G
    ts = (tg * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    mt = ts < num_tokens

    row_dproj = dproj_ptr + ts[:, None] * dproj_stride_t + g * GC
    row_dqkv = dqkv_ptr + ts[:, None] * dqkv_stride_t

    offs_q = tl.arange(0, BLOCK_Q)[None, :]
    offs_v = tl.arange(0, BLOCK_V)[None, :]
    offs_a = tl.arange(0, BLOCK_A)[None, :]
    mq = mt[:, None] & (offs_q < DQ)
    mk = mt[:, None] & (offs_q < DK)
    mv = mt[:, None] & (offs_v < DV)
    mz = mt[:, None] & (offs_v < DZ)
    ma = mt[:, None] & (offs_a < DA)
    mb = mt[:, None] & (offs_a < DB)

    if HAS_QKV:
        dq = tl.load(row_dqkv + g * DQ + offs_q, mask=mq)
        dk = tl.load(row_dqkv + G * DQ + g * DK + offs_q, mask=mk)
        dv = tl.load(row_dqkv + G * (DQ + DK) + g * DV + offs_v, mask=mv)
    else:
        dq = tl.zeros((BLOCK_T, BLOCK_Q), dtype=dproj_ptr.dtype.element_ty)
        dk = dq
        dv = tl.zeros((BLOCK_T, BLOCK_V), dtype=dproj_ptr.dtype.element_ty)

    if HAS_Z:
        dz = tl.load(dz_ptr + ts[:, None] * dz_stride_t + g * DZ + offs_v, mask=mz)
    else:
        dz = tl.zeros((BLOCK_T, BLOCK_V), dtype=dproj_ptr.dtype.element_ty)

    if HAS_A:
        da = tl.load(da_ptr + ts[:, None] * da_stride_t + g * DA + offs_a, mask=ma)
    else:
        da = tl.zeros((BLOCK_T, BLOCK_A), dtype=dproj_ptr.dtype.element_ty)

    if HAS_B:
        db = tl.load(db_ptr + ts[:, None] * db_stride_t + g * DB + offs_a, mask=mb)
    else:
        db = tl.zeros((BLOCK_T, BLOCK_A), dtype=dproj_ptr.dtype.element_ty)

    tl.store(row_dproj + offs_q, dq, mask=mq)
    tl.store(row_dproj + DQ + offs_q, dk, mask=mk)
    tl.store(row_dproj + (DQ + DK) + offs_v, dv, mask=mv)
    tl.store(row_dproj + (DQ + DK + DV) + offs_v, dz, mask=mz)
    tl.store(row_dproj + (DQ + DK + DV + DZ) + offs_a, da, mask=ma)
    tl.store(row_dproj + (DQ + DK + DV + DZ + DA) + offs_a, db, mask=mb)


def _with_unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` with stride 1 on the last axis, copying only if needed."""
    if tensor.stride(-1) != 1:
        return tensor.contiguous()
    return tensor


def _pick_block_t(num_tokens: int) -> int:
    # One token per program keeps parallelism wide for small token counts;
    # two tokens per program reduces grid overhead for larger batches.
    return 1 if num_tokens <= 128 else 2


class _FusedSplitGroupedInProj(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        projected_TC: torch.Tensor,
        split_sizes: tuple[int, ...],
        value_head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dq, dk, dv, dz, da, db = split_sizes
        if min(split_sizes) <= 0:
            raise ValueError(
                f"all six split_sizes must be positive, got {split_sizes}"
            )
        group_channels = dq + dk + dv + dz + da + db
        num_tokens, total_channels = projected_TC.shape
        if total_channels % group_channels != 0:
            raise ValueError(
                f"projected_TC last dim {total_channels} must be divisible by "
                f"sum(split_sizes)={group_channels}"
            )
        num_groups = total_channels // group_channels
        if (num_groups * dz) % value_head_dim != 0:
            raise ValueError(
                f"gate channels {num_groups * dz} must be divisible by "
                f"value_head_dim={value_head_dim}"
            )

        ctx.set_materialize_grads(False)
        ctx.split_sizes = split_sizes
        ctx.num_groups = num_groups
        ctx.total_channels = total_channels

        projected_TC = _with_unit_last_stride(projected_TC)
        mixed_qkv_TC = projected_TC.new_empty(
            (num_tokens, num_groups * (dq + dk + dv))
        )
        a_TH = projected_TC.new_empty((num_tokens, num_groups * da))
        b_TH = projected_TC.new_empty((num_tokens, num_groups * db))
        gate_THV = projected_TC.new_empty(
            (num_tokens, (num_groups * dz) // value_head_dim, value_head_dim)
        )
        if num_tokens == 0:
            return mixed_qkv_TC, a_TH, b_TH, gate_THV

        block_t = _pick_block_t(num_tokens)
        grid = (triton.cdiv(num_tokens, block_t) * num_groups,)
        _split_grouped_in_proj_fwd_kernel[grid](
            projected_TC,
            mixed_qkv_TC,
            a_TH,
            b_TH,
            gate_THV,
            num_tokens,
            projected_TC.stride(0),
            mixed_qkv_TC.stride(0),
            a_TH.stride(0),
            b_TH.stride(0),
            gate_THV.stride(0),
            G=num_groups,
            DQ=dq,
            DK=dk,
            DV=dv,
            DZ=dz,
            DA=da,
            DB=db,
            GC=group_channels,
            BLOCK_T=block_t,
            BLOCK_Q=triton.next_power_of_2(max(dq, dk)),
            BLOCK_V=triton.next_power_of_2(max(dv, dz)),
            BLOCK_A=triton.next_power_of_2(max(da, db)),
            num_warps=2,
        )
        return mixed_qkv_TC, a_TH, b_TH, gate_THV

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        grad_qkv: torch.Tensor | None,
        grad_a: torch.Tensor | None,
        grad_b: torch.Tensor | None,
        grad_gate: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, None, None]:
        # Autograd can pass all-None grads when set_materialize_grads(False).
        present = next(
            (g for g in (grad_qkv, grad_a, grad_b, grad_gate) if g is not None),
            None,
        )
        if present is None:
            return None, None, None

        num_tokens = present.shape[0]
        grad_projected_TC = present.new_empty((num_tokens, ctx.total_channels))
        if num_tokens == 0:
            return grad_projected_TC, None, None

        dq, dk, dv, dz, da, db = ctx.split_sizes
        group_channels = dq + dk + dv + dz + da + db
        num_groups = ctx.num_groups

        if grad_qkv is not None:
            grad_qkv = _with_unit_last_stride(grad_qkv)
        if grad_a is not None:
            grad_a = _with_unit_last_stride(grad_a)
        if grad_b is not None:
            grad_b = _with_unit_last_stride(grad_b)
        if grad_gate is not None:
            grad_gate_2d = _with_unit_last_stride(
                grad_gate.reshape(num_tokens, num_groups * dz)
            )
        else:
            grad_gate_2d = None

        block_t = _pick_block_t(num_tokens)
        grid = (triton.cdiv(num_tokens, block_t) * num_groups,)
        _split_grouped_in_proj_bwd_kernel[grid](
            grad_projected_TC,
            grad_qkv if grad_qkv is not None else grad_projected_TC,
            grad_a if grad_a is not None else grad_projected_TC,
            grad_b if grad_b is not None else grad_projected_TC,
            grad_gate_2d if grad_gate_2d is not None else grad_projected_TC,
            num_tokens,
            grad_projected_TC.stride(0),
            grad_qkv.stride(0) if grad_qkv is not None else 0,
            grad_a.stride(0) if grad_a is not None else 0,
            grad_b.stride(0) if grad_b is not None else 0,
            grad_gate_2d.stride(0) if grad_gate_2d is not None else 0,
            G=num_groups,
            DQ=dq,
            DK=dk,
            DV=dv,
            DZ=dz,
            DA=da,
            DB=db,
            GC=group_channels,
            BLOCK_T=block_t,
            BLOCK_Q=triton.next_power_of_2(max(dq, dk)),
            BLOCK_V=triton.next_power_of_2(max(dv, dz)),
            BLOCK_A=triton.next_power_of_2(max(da, db)),
            HAS_QKV=grad_qkv is not None,
            HAS_A=grad_a is not None,
            HAS_B=grad_b is not None,
            HAS_Z=grad_gate_2d is not None,
            num_warps=2,
        )
        return grad_projected_TC, None, None


spmd.register_local_autograd_function(_FusedSplitGroupedInProj)


@spmd.local_map(
    in_types=(spmd.PartitionSpec(("dp", "cp"), "tp"), [None] * 6, None),
    out_types=(
        spmd.PartitionSpec(("dp", "cp"), "tp"),  # mixed_qkv_TC
        spmd.PartitionSpec(("dp", "cp"), "tp"),  # a_TH
        spmd.PartitionSpec(("dp", "cp"), "tp"),  # b_TH
        spmd.PartitionSpec(("dp", "cp"), "tp", None),  # gate_THV
    ),
)
def fused_split_grouped_in_proj(
    projected_TC: torch.Tensor,
    split_sizes: list[int],
    value_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``_split_grouped_in_proj`` via one fused Triton kernel per direction."""
    return _FusedSplitGroupedInProj.apply(
        projected_TC, tuple(split_sizes), value_head_dim
    )


class FusedGDNSplitInProj(GDN):
    """``GDN`` using one fused Triton kernel for the grouped ``in_proj`` split."""

    @dataclass(kw_only=True, slots=True)
    class Config(GDN.Config):
        def __post_init__(self) -> None:
            GDN.Config.__post_init__(self)
            if device_type != "cuda":
                raise ValueError("FusedGDNSplitInProj requires a CUDA device")

    def _split_projected(
        self, projected_TC: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return fused_split_grouped_in_proj(
            projected_TC, self.in_proj_split_sizes, self.value_head_dim
        )


@override(
    target=GDN.Config,
    exact=True,
    description=(
        "Replace GDN's compiled in_proj split/merge with one fused Triton kernel "
        "forward and one backward, bitwise equal to _split_grouped_in_proj."
    ),
)
def fused_gdn_split_in_proj(cfg: GDN.Config) -> FusedGDNSplitInProj.Config:
    return derive(cfg, FusedGDNSplitInProj.Config)
