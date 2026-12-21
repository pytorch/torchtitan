# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyrefly: ignore-errors

"""Fused Triton override for GDN's grouped ``in_proj`` split and backward merge.

Replaces ``GDN``'s compiled ``_split_in_proj`` rearrange with a single Triton
kernel per direction registered via ``torch.library.custom_op`` (1 launch
forward, 1 launch backward, bitwise equal to ``_split_grouped_in_proj``).

Why this beats Inductor's ``combo_kernels`` backward (``triton_for_fused_0``):
Inductor emits six horizontal ``pid`` partitions writing non-contiguous slices
of ``d_projected`` (stride ``2 * (KD + VD + HPK)``) and casts every load to
FP32 and back. The narrow ``a`` and ``b`` slices (``HPK`` elements, e.g. 8 B)
trigger read-modify-write cache-line bounces and scalar stores. Grouping all
six segments of one ``(token, key_head)`` into one program writes every group
row contiguously once in native dtype.

TODO(https://github.com/pytorch/pytorch/issues/210603): Revisit deprecating
this override once PyTorch Inductor fuses grouped ``cat`` backward into a
single per-group pass without horizontal slice partitioning or unnecessary
FP32 casts.

Tensor shape letters: ``T`` tokens, ``D`` model dim, ``C`` channels, ``H`` value
heads, ``V`` value head dim.

Example (4 key heads, 3 value heads per key head, head dim 128)::

    projected_TC [T, 4 * 1030]  per key head [q 128 | k 128 | v 384 | z 384 | a 3 | b 3]
        -> mixed_qkv_TC [T, 2560]  [q 512 | k 512 | v 1536]
           a_TH, b_TH   [T, 12]
           gate_THV     [T, 12, 128]
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat
import triton
import triton.language as tl

from torchtitan.config import derive, override
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.tools.utils import device_type

__all__ = [
    "FusedGDNSplitInProj",
    "fused_gdn_split_in_proj",
    "fused_gdn_split_in_proj_op",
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
    KD: tl.constexpr,
    VD: tl.constexpr,
    HPK: tl.constexpr,
    GC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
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

    offs_k = tl.arange(0, BLOCK_K)[None, :]
    offs_v = tl.arange(0, BLOCK_V)[None, :]
    offs_a = tl.arange(0, BLOCK_A)[None, :]
    mk = mt[:, None] & (offs_k < KD)
    mv = mt[:, None] & (offs_v < VD)
    ma = mt[:, None] & (offs_a < HPK)

    # Load all six segments before storing.
    q = tl.load(row_proj + offs_k, mask=mk)
    k = tl.load(row_proj + KD + offs_k, mask=mk)
    v = tl.load(row_proj + (2 * KD) + offs_v, mask=mv)
    z = tl.load(row_proj + (2 * KD + VD) + offs_v, mask=mv)
    a = tl.load(row_proj + (2 * KD + 2 * VD) + offs_a, mask=ma)
    b = tl.load(row_proj + (2 * KD + 2 * VD + HPK) + offs_a, mask=ma)

    tl.store(row_qkv + g * KD + offs_k, q, mask=mk)
    tl.store(row_qkv + G * KD + g * KD + offs_k, k, mask=mk)
    tl.store(row_qkv + G * (2 * KD) + g * VD + offs_v, v, mask=mv)
    tl.store(z_ptr + ts[:, None] * z_stride_t + g * VD + offs_v, z, mask=mv)
    tl.store(a_ptr + ts[:, None] * a_stride_t + g * HPK + offs_a, a, mask=ma)
    tl.store(b_ptr + ts[:, None] * b_stride_t + g * HPK + offs_a, b, mask=ma)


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
    KD: tl.constexpr,
    VD: tl.constexpr,
    HPK: tl.constexpr,
    GC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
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

    offs_k = tl.arange(0, BLOCK_K)[None, :]
    offs_v = tl.arange(0, BLOCK_V)[None, :]
    offs_a = tl.arange(0, BLOCK_A)[None, :]
    mk = mt[:, None] & (offs_k < KD)
    mv = mt[:, None] & (offs_v < VD)
    ma = mt[:, None] & (offs_a < HPK)

    if HAS_QKV:
        dq = tl.load(row_dqkv + g * KD + offs_k, mask=mk)
        dk = tl.load(row_dqkv + G * KD + g * KD + offs_k, mask=mk)
        dv = tl.load(row_dqkv + G * (2 * KD) + g * VD + offs_v, mask=mv)
    else:
        dq = tl.zeros((BLOCK_T, BLOCK_K), dtype=dproj_ptr.dtype.element_ty)
        dk = dq
        dv = tl.zeros((BLOCK_T, BLOCK_V), dtype=dproj_ptr.dtype.element_ty)

    if HAS_Z:
        dz = tl.load(dz_ptr + ts[:, None] * dz_stride_t + g * VD + offs_v, mask=mv)
    else:
        dz = tl.zeros((BLOCK_T, BLOCK_V), dtype=dproj_ptr.dtype.element_ty)

    if HAS_A:
        da = tl.load(da_ptr + ts[:, None] * da_stride_t + g * HPK + offs_a, mask=ma)
    else:
        da = tl.zeros((BLOCK_T, BLOCK_A), dtype=dproj_ptr.dtype.element_ty)

    if HAS_B:
        db = tl.load(db_ptr + ts[:, None] * db_stride_t + g * HPK + offs_a, mask=ma)
    else:
        db = tl.zeros((BLOCK_T, BLOCK_A), dtype=dproj_ptr.dtype.element_ty)

    tl.store(row_dproj + offs_k, dq, mask=mk)
    tl.store(row_dproj + KD + offs_k, dk, mask=mk)
    tl.store(row_dproj + (2 * KD) + offs_v, dv, mask=mv)
    tl.store(row_dproj + (2 * KD + VD) + offs_v, dz, mask=mv)
    tl.store(row_dproj + (2 * KD + 2 * VD) + offs_a, da, mask=ma)
    tl.store(row_dproj + (2 * KD + 2 * VD + HPK) + offs_a, db, mask=ma)


def _with_unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` with stride 1 on the last axis, copying only if needed."""
    if tensor.stride(-1) != 1:
        return tensor.contiguous()
    return tensor


def _pick_block_t(num_tokens: int) -> int:
    # One token per program keeps parallelism wide for small token counts;
    # two tokens per program reduces grid overhead for larger batches.
    return 1 if num_tokens <= 128 else 2


@torch.library.custom_op(
    "torchtitan::fused_gdn_split_in_proj",
    mutates_args=(),
    device_types="cuda",
)
def fused_gdn_split_in_proj_op(
    projected_TC: torch.Tensor,
    key_head_dim: int,
    value_head_dim: int,
    heads_per_key: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split grouped ``in_proj`` output into ``(mixed_qkv, a, b, gate)``."""
    value_dim = heads_per_key * value_head_dim
    group_channels = 2 * key_head_dim + 2 * value_dim + 2 * heads_per_key
    num_tokens, total_channels = projected_TC.shape
    num_groups = total_channels // group_channels

    projected_TC = _with_unit_last_stride(projected_TC)
    mixed_qkv_TC = projected_TC.new_empty(
        (num_tokens, num_groups * (2 * key_head_dim + value_dim))
    )
    a_TH = projected_TC.new_empty((num_tokens, num_groups * heads_per_key))
    b_TH = projected_TC.new_empty((num_tokens, num_groups * heads_per_key))
    gate_THV = projected_TC.new_empty(
        (num_tokens, num_groups * heads_per_key, value_head_dim)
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
        KD=key_head_dim,
        VD=value_dim,
        HPK=heads_per_key,
        GC=group_channels,
        BLOCK_T=block_t,
        BLOCK_K=triton.next_power_of_2(key_head_dim),
        BLOCK_V=triton.next_power_of_2(value_dim),
        BLOCK_A=triton.next_power_of_2(heads_per_key),
        num_warps=2,
    )
    return mixed_qkv_TC, a_TH, b_TH, gate_THV


@fused_gdn_split_in_proj_op.register_fake
def _fused_gdn_split_in_proj_op_fake(
    projected_TC: torch.Tensor,
    key_head_dim: int,
    value_head_dim: int,
    heads_per_key: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    value_dim = heads_per_key * value_head_dim
    group_channels = 2 * key_head_dim + 2 * value_dim + 2 * heads_per_key
    num_tokens, total_channels = projected_TC.shape
    num_groups = total_channels // group_channels
    return (
        projected_TC.new_empty(
            (num_tokens, num_groups * (2 * key_head_dim + value_dim))
        ),
        projected_TC.new_empty((num_tokens, num_groups * heads_per_key)),
        projected_TC.new_empty((num_tokens, num_groups * heads_per_key)),
        projected_TC.new_empty(
            (num_tokens, num_groups * heads_per_key, value_head_dim)
        ),
    )


@torch.library.custom_op(
    "torchtitan::fused_gdn_split_in_proj_backward",
    mutates_args=(),
    device_types="cuda",
)
def fused_gdn_split_in_proj_backward_op(
    grad_qkv: torch.Tensor | None,
    grad_a: torch.Tensor | None,
    grad_b: torch.Tensor | None,
    grad_gate: torch.Tensor | None,
    total_channels: int,
    key_head_dim: int,
    value_head_dim: int,
    heads_per_key: int,
) -> torch.Tensor:
    """Backward merge for ``torchtitan::fused_gdn_split_in_proj``."""
    present = next(g for g in (grad_qkv, grad_a, grad_b, grad_gate) if g is not None)
    num_tokens = present.shape[0]
    grad_projected_TC = present.new_empty((num_tokens, total_channels))
    if num_tokens == 0:
        return grad_projected_TC

    value_dim = heads_per_key * value_head_dim
    group_channels = 2 * key_head_dim + 2 * value_dim + 2 * heads_per_key
    num_groups = total_channels // group_channels

    if grad_qkv is not None:
        grad_qkv = _with_unit_last_stride(grad_qkv)
    if grad_a is not None:
        grad_a = _with_unit_last_stride(grad_a)
    if grad_b is not None:
        grad_b = _with_unit_last_stride(grad_b)
    if grad_gate is not None:
        grad_gate_2d = _with_unit_last_stride(
            grad_gate.reshape(num_tokens, num_groups * value_dim)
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
        KD=key_head_dim,
        VD=value_dim,
        HPK=heads_per_key,
        GC=group_channels,
        BLOCK_T=block_t,
        BLOCK_K=triton.next_power_of_2(key_head_dim),
        BLOCK_V=triton.next_power_of_2(value_dim),
        BLOCK_A=triton.next_power_of_2(heads_per_key),
        HAS_QKV=grad_qkv is not None,
        HAS_A=grad_a is not None,
        HAS_B=grad_b is not None,
        HAS_Z=grad_gate_2d is not None,
        num_warps=2,
    )
    return grad_projected_TC


@fused_gdn_split_in_proj_backward_op.register_fake
def _fused_gdn_split_in_proj_backward_op_fake(
    grad_qkv: torch.Tensor | None,
    grad_a: torch.Tensor | None,
    grad_b: torch.Tensor | None,
    grad_gate: torch.Tensor | None,
    total_channels: int,
    key_head_dim: int,
    value_head_dim: int,
    heads_per_key: int,
) -> torch.Tensor:
    del key_head_dim, value_head_dim, heads_per_key
    present = next(g for g in (grad_qkv, grad_a, grad_b, grad_gate) if g is not None)
    return present.new_empty((present.shape[0], total_channels))


def _fused_gdn_split_setup_context(ctx, inputs, output) -> None:
    del output
    projected_TC, key_head_dim, value_head_dim, heads_per_key = inputs
    ctx.set_materialize_grads(False)
    ctx.total_channels = projected_TC.shape[1]
    ctx.key_head_dim = key_head_dim
    ctx.value_head_dim = value_head_dim
    ctx.heads_per_key = heads_per_key


def _fused_gdn_split_autograd_backward(
    ctx, grad_qkv, grad_a, grad_b, grad_gate
) -> tuple[torch.Tensor | None, None, None, None]:
    if grad_qkv is None and grad_a is None and grad_b is None and grad_gate is None:
        return None, None, None, None
    grad_projected_TC = fused_gdn_split_in_proj_backward_op(
        grad_qkv,
        grad_a,
        grad_b,
        grad_gate,
        ctx.total_channels,
        ctx.key_head_dim,
        ctx.value_head_dim,
        ctx.heads_per_key,
    )
    return grad_projected_TC, None, None, None


fused_gdn_split_in_proj_op.register_autograd(
    _fused_gdn_split_autograd_backward,
    setup_context=_fused_gdn_split_setup_context,
)


@spmd.local_map(
    in_types=(spmd.PartitionSpec(("dp", "cp"), "tp"), None, None, None),
    out_types=(
        spmd.PartitionSpec(("dp", "cp"), "tp"),  # mixed_qkv_TC
        spmd.PartitionSpec(("dp", "cp"), "tp"),  # a_TH
        spmd.PartitionSpec(("dp", "cp"), "tp"),  # b_TH
        spmd.PartitionSpec(("dp", "cp"), "tp", None),  # gate_THV
    ),
)
def fused_split_grouped_in_proj(
    projected_TC: torch.Tensor,
    key_head_dim: int,
    value_head_dim: int,
    heads_per_key: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``_split_grouped_in_proj`` via one fused Triton kernel per direction."""
    return fused_gdn_split_in_proj_op(
        projected_TC, key_head_dim, value_head_dim, heads_per_key
    )


class FusedGDNSplitInProj(GDN):
    """``GDN`` using one fused Triton kernel for the grouped ``in_proj`` split."""

    @dataclass(kw_only=True, slots=True)
    class Config(GDN.Config):
        def __post_init__(self) -> None:
            GDN.Config.__post_init__(self)
            if device_type != "cuda":
                raise ValueError("FusedGDNSplitInProj requires a CUDA device")

    def __init__(self, config: Config):
        super().__init__(config)
        self.heads_per_key = config.n_heads // config.n_key_heads

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: LinearAttentionMetadata | None = None,
    ) -> torch.Tensor:
        x_TD = maybe_gather_tp_input(self, x_TD)

        num_tokens = x_TD.shape[0]
        projected_TC = self.in_proj(x_TD)
        remat.recompute_needs_tensor(projected_TC)
        mixed_qkv_TC, a_TH, b_TH, gate_THV = fused_split_grouped_in_proj(
            projected_TC,
            self.key_head_dim,
            self.value_head_dim,
            self.heads_per_key,
        )

        # From here on identical to GDN.forward; keep the two in sync.
        output_THV = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            mixed_qkv_TC,
            a_TH,
            b_TH,
            self.conv_q.weight,
            self.conv_k.weight,
            self.conv_v.weight,
            self.A_log,
            self.dt_bias,
            key_head_dim=self.key_head_dim,
            value_head_dim=self.value_head_dim,
            attention_metadata=attention_metadata,
        )
        remat.recompute_needs_tensor(output_THV, gate_THV)
        output_THV = self.norm(output_THV, gate_THV)
        out_TD = output_THV.reshape(num_tokens, -1)
        return self.out_proj(out_TD)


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
