# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 specialization of the generic FSDP unsharded-tensor lifecycle."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.functional import ScalingAlgorithm, ScalingType, SwizzleType

from torchtitan.distributed.local_compile import local_compile

from .._fsdp_tensor import _ShardedFSDPTensor


# Everything here is internal to the MXFP8 component; nothing is re-exported.
__all__: list[str] = []

# One E8M0 scale per 32 elements along the scaled axis, per the OCP
# microscaling spec. Weight quantization uses a *square* 32x32 tile --
# side equal to the block size is the only shape that is a valid MX
# group along both axes at once, which is what makes it transpose-
# invariant and lets FPROP and DGRAD share one qdata allocation.
_MXFP8_BLOCK_SIZE = 32

# Pin activation, gradient, and weight rounding together for both GEMM operands.
MXFP8_QUANTIZE_KWARGS = dict(
    qdata_dtype=torch.float8_e4m3fn,
    scaling_algorithm=ScalingAlgorithm.MXFP_E8M0_RU,
    scaling_type=ScalingType.BlockWise1x32,
    swizzle_type=SwizzleType.SWIZZLE_32_4_4,
)


@dataclass(frozen=True, slots=True)
class _MXFP8LinearOperands:
    """The independent MXFP8 tensors owned by one FSDP unshard lifetime.

    Everything here is quantized the same way: square 32x32 tiles, E4M3 qdata
    and one E8M0 scale per tile. ``swizzled`` on the scales names their memory
    layout, not their format -- they are pre-arranged into the blocked grid
    ``scaled_mm`` wants for ``SwizzleType.SWIZZLE_32_4_4``, so no rearrange is
    needed at the GEMM. Square tiles are transpose-invariant, so FPROP and
    DGRAD share one qdata allocation and differ only in scale layout.
    """

    weight_qdata_dgrad_NK: torch.Tensor  # noqa: N815
    weight_scale_fprop_swizzled: torch.Tensor
    weight_scale_dgrad_swizzled: torch.Tensor

    @property
    def weight_qdata_fprop_KN(self) -> torch.Tensor:  # noqa: N802
        return self.weight_qdata_dgrad_NK.t()


@local_compile("mxfp8_weight_scale_transpose", batch_invariant=True)
def _transpose_mxfp8_weight_scales(
    scale_fprop_swizzled_bytes: torch.Tensor,
    num_weight_rows: int,
    num_weight_cols: int,
) -> torch.Tensor:
    """Transpose 32x32 weight scales in SWIZZLE_32_4_4 layout.

    Input is contiguous uint8 storage of the padded FPROP scales. Output is
    a column tensor of DGRAD scale bytes, with zero-filled layout padding.
    Each square tile has one scale repeated across its 32 weight rows.

    TODO(https://github.com/pytorch/pytorch/issues/195481): Remove this helper
    when `F.quantize_tensor_dual` can return both 32x32 scale layouts with
    only one qdata tensor.
    """
    num_row_tiles = (num_weight_rows + 127) // 128
    num_col_tiles = (num_weight_cols + 127) // 128
    # A swizzled 128x4 tile is stored as [32, 4, 4]. Select one of the 32
    # identical rows per square block, then swap the outer tile coordinates
    # and the two coordinates within each tile.
    scale_tiles = scale_fprop_swizzled_bytes.view(
        num_row_tiles, num_col_tiles, 32, 4, 4
    )
    transposed_tiles = scale_tiles[:, :, 0].permute(1, 0, 3, 2)

    # Rebuild destination padding regardless of the bytes in source padding.
    if num_weight_rows % 128 or num_weight_cols % 128:
        device = scale_fprop_swizzled_bytes.device
        valid_rows = torch.arange(num_col_tiles * 4, device=device).view(
            num_col_tiles, 1, 4, 1
        ) < (num_weight_cols // 32)
        valid_cols = torch.arange(num_row_tiles * 4, device=device).view(
            1, num_row_tiles, 1, 4
        ) < (num_weight_rows // 32)
        transposed_tiles = torch.where(valid_rows & valid_cols, transposed_tiles, 0)

    return (
        transposed_tiles.unsqueeze(2)
        .expand(num_col_tiles, num_row_tiles, 32, 4, 4)
        .contiguous()
        .view(1, -1)
        .t()
    )


def _quantize_mxfp8_weight(weight_NK: torch.Tensor) -> _MXFP8LinearOperands:
    """Quantize a BF16 weight using fixed square 32x32 scale tiles."""
    if weight_NK.ndim != 2:
        raise ValueError(
            "MXFP8 32x32 weight quantization requires a 2D weight, "
            f"got {weight_NK.ndim} dimensions."
        )
    if weight_NK.dtype != torch.bfloat16:
        raise ValueError(
            "MXFP8 32x32 weight quantization requires BF16 weights, "
            f"got {weight_NK.dtype}."
        )
    if any(size % _MXFP8_BLOCK_SIZE for size in weight_NK.shape):
        raise ValueError(
            "MXFP8 32x32 weight quantization requires both matrix dimensions "
            f"divisible by {_MXFP8_BLOCK_SIZE}, got {tuple(weight_NK.shape)}."
        )
    weight_qdata_dgrad_NK, weight_scale_fprop_swizzled = F.quantize_tensor(
        weight_NK,
        dim=(-2, -1),
        **MXFP8_QUANTIZE_KWARGS,
        scaling_type_use_square_block_size=True,
    )
    weight_scale_dgrad_swizzled = _transpose_mxfp8_weight_scales(
        weight_scale_fprop_swizzled.view(torch.uint8), *weight_NK.shape
    ).view(torch.float8_e8m0fnu)
    return _MXFP8LinearOperands(
        weight_qdata_dgrad_NK=weight_qdata_dgrad_NK,
        weight_scale_fprop_swizzled=weight_scale_fprop_swizzled,
        weight_scale_dgrad_swizzled=weight_scale_dgrad_swizzled,
    )


class _LinearShardedTensorWithMXFP8Compute(_ShardedFSDPTensor):
    """The persistent BF16 linear parameter; quantizes to MXFP8 on unshard.

    This is the sharded state only. FSDP shards, all-gathers, reduces
    gradients into, and checkpoints this BF16 parameter. The MXFP8 operands it
    produces live on a ``_UnshardedFSDPTensor`` for one unshard lifetime; that
    holder is generic, so quantization is the only thing a format supplies.
    """

    def _build_operands(
        self,
        logical_tensor: torch.Tensor,
        out: _MXFP8LinearOperands | None = None,
    ) -> _MXFP8LinearOperands:
        if logical_tensor.ndim > 2 and logical_tensor.shape[-2] % _MXFP8_BLOCK_SIZE:
            raise ValueError(
                "MXFP8 requires local matrix out_features divisible by "
                f"{_MXFP8_BLOCK_SIZE}; got {logical_tensor.shape[-2]}. Adjust "
                "the Linear out_features or TP degree so quantization "
                "blocks do not span projection boundaries."
            )
        operands = _quantize_mxfp8_weight(logical_tensor.flatten(0, -2))
        if out is None:
            return operands
        out.weight_qdata_dgrad_NK.copy_(operands.weight_qdata_dgrad_NK)
        out.weight_scale_fprop_swizzled.copy_(operands.weight_scale_fprop_swizzled)
        out.weight_scale_dgrad_swizzled.copy_(operands.weight_scale_dgrad_swizzled)
        return out
