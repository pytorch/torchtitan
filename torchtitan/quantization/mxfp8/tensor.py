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

from torchao.prototype.mx_formats.kernels import (
    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
)

from .._fsdp_tensor import (
    _ShardedFSDPTensor,
    _UnshardedFSDPTensor,
    _validate_refilled_tensor_identity,
)

__all__: list[str] = []

# One E8M0 scale per 32 elements along the scaled axis, per the OCP
# microscaling spec. Weight quantization uses a *square* 32x32 tile --
# side equal to the block size is the only shape that is a valid MX
# group along both axes at once, which is what makes it transpose-
# invariant and lets FPROP and DGRAD share one qdata allocation.
_MXFP8_BLOCK_SIZE = 32
_MXFP8_ALL_GATHER_TAG = "mxfp8_32x32"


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


def _extract_32x32_block_scales(
    swizzled: torch.Tensor, rb: int, cb: int
) -> torch.Tensor:
    """Extract compact ``(RB, CB)`` 32x32 E8M0 scales from tcgen05 swizzled scales."""
    s = swizzled.view(torch.uint8)
    nrb, ncb = s.shape[0], s.shape[1]
    return (
        s[:, :, 0, :]
        .reshape(nrb, ncb, 4, 4)
        .permute(0, 2, 1, 3)
        .reshape(nrb * 4, ncb * 4)[:rb, :cb]
        .contiguous()
        .view(torch.float8_e8m0fnu)
    )


def _expand_32x32_scales_for_gemms(
    scales_NK: torch.Tensor, *, out: _MXFP8LinearOperands | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build FPROP and DGRAD tcgen05-swizzled scales from 32x32 block scales."""

    def _swizzle(scales: torch.Tensor, dst: torch.Tensor | None) -> torch.Tensor:
        rb, cb = scales.shape
        nrb, ncb = (rb + 3) // 4, (cb + 3) // 4
        u8 = scales.view(torch.uint8).contiguous()
        if rb != nrb * 4 or cb != ncb * 4:
            u8 = F.pad(u8, (0, ncb * 4 - cb, 0, nrb * 4 - rb))
        expanded = (
            u8.reshape(nrb, 4, ncb, 4)
            .permute(0, 2, 1, 3)
            .reshape(nrb, ncb, 1, 16)
            .expand(nrb, ncb, 32, 16)
        )
        if dst is not None:
            dst.view(torch.uint8).copy_(expanded)
            return dst
        return expanded.contiguous().view(torch.float8_e8m0fnu)

    dst_f = None if out is None else out.weight_scale_fprop_swizzled
    dst_d = None if out is None else out.weight_scale_dgrad_swizzled
    return _swizzle(scales_NK, dst_f), _swizzle(scales_NK.t(), dst_d)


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
    (
        weight_qdata_dgrad_NK,
        weight_scale_fprop_swizzled,
        weight_scale_dgrad_swizzled,
    ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(weight_NK)
    return _MXFP8LinearOperands(
        weight_qdata_dgrad_NK=weight_qdata_dgrad_NK,
        weight_scale_fprop_swizzled=weight_scale_fprop_swizzled,
        weight_scale_dgrad_swizzled=weight_scale_dgrad_swizzled,
    )


def _quantize_mxfp8_shard(shard: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a local BF16 shard into wire-compact FP8 qdata and 32x32 scales."""
    flat = shard.flatten(0, -2).contiguous()
    operands = _quantize_mxfp8_weight(flat)
    scales_2d = _extract_32x32_block_scales(
        operands.weight_scale_fprop_swizzled,
        flat.shape[0] // _MXFP8_BLOCK_SIZE,
        flat.shape[1] // _MXFP8_BLOCK_SIZE,
    )
    return operands.weight_qdata_dgrad_NK.view(shard.shape), scales_2d.view(
        *shard.shape[:-2],
        shard.shape[-2] // _MXFP8_BLOCK_SIZE,
        shard.shape[-1] // _MXFP8_BLOCK_SIZE,
    )


class _LinearShardedTensorWithMXFP8Compute(_ShardedFSDPTensor):
    """The persistent linear parameter; quantizes to MXFP8 on unshard.

    This is the sharded state only. FSDP shards, reduces gradients into, and
    checkpoints this high-precision parameter. For evenly sharded, 32-aligned
    shards (including stacked ``Shard(1)`` weights), ``fsdp_pre_all_gather``
    quantizes the local shard into MXFP8 qdata and compact 32x32 scales before
    communication and ``fsdp_post_all_gather`` aliases the gathered qdata
    zero-copy. Ineligible shards fall back to BF16 all-gather and post-gather
    quantization via ``_ShardedFSDPTensor``.
    """

    def _is_local_shard_mxfp8_aligned(self) -> bool:
        t = self._tensor
        return (
            t.ndim >= 2
            and t.numel() > 0
            and all(d % _MXFP8_BLOCK_SIZE == 0 for d in t.shape[-2:])
        )

    def _mxfp8_all_gather_shard_dim(
        self,
        outer_size: torch.Size,
        world_size: int,
        comm_dtype: torch.dtype,
    ) -> int | None:
        """Return the FSDP shard dim for MXFP8 all-gather, or None to fall back."""
        t = self._tensor
        if (
            world_size <= 1
            or comm_dtype != torch.bfloat16
            or not self._is_local_shard_mxfp8_aligned()
        ):
            return None
        sharded_dims = [
            dim
            for dim, (local, logical) in enumerate(
                zip(t.shape, outer_size, strict=True)
            )
            if local != logical
        ]
        if len(sharded_dims) != 1:
            return None
        shard_dim = sharded_dims[0]
        # Require even sharding so every rank reaches the same decision without
        # communication. For shard_dim < ndim - 1, scales.shape[:shard_dim]
        # matches qdata.shape[:shard_dim] (only the trailing matrix dims divide
        # by 32), so FSDP2's copy-out reassembles both along shard_dim.
        if (
            shard_dim >= t.ndim - 1
            or t.size(shard_dim) * world_size != outer_size[shard_dim]
        ):
            return None
        return shard_dim

    def fsdp_should_release_all_gather_outputs_after_post_all_gather(self) -> bool:
        """Keep gathered FP8 qdata for 32-aligned shards; release BF16 fallbacks."""
        # FSDP2 reads this once in FSDPParam._init_extensions() after slicing
        # the parameter, so self._tensor already has the local sharded shape.
        return not self._is_local_shard_mxfp8_aligned()

    # pyrefly: ignore [bad-override]
    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        comm_dtype = mp_policy.param_dtype or self._tensor.dtype
        shard_dim = self._mxfp8_all_gather_shard_dim(
            outer_size, mesh.size(), comm_dtype
        )
        if shard_dim is None:
            return super().fsdp_pre_all_gather(
                mesh, outer_size, outer_stride, module, mp_policy
            )
        del outer_stride, module
        with torch.no_grad():
            qdata, scales = _quantize_mxfp8_shard(
                self._tensor.to(comm_dtype).contiguous()
            )
        return (qdata, scales), (_MXFP8_ALL_GATHER_TAG, tuple(outer_size), comm_dtype)

    def fsdp_post_all_gather(
        self, all_gather_outputs, metadata, param_dtype, *, out=None
    ):
        if not isinstance(metadata, tuple) or metadata[:1] != (_MXFP8_ALL_GATHER_TAG,):
            result = super().fsdp_post_all_gather(
                all_gather_outputs, metadata, param_dtype, out=out
            )
            if not self.fsdp_should_release_all_gather_outputs_after_post_all_gather():
                # Release temporary BF16 buffers for 32-aligned shards that fell
                # back at runtime (e.g. world_size == 1, uneven sharding, Shard(-1)).
                # Safe under boolean reshard_after_forward (TorchTitan's only mode);
                # int reshard_after_forward requires keeping all_gather_outputs for
                # post-forward resharding and is unsupported by FSDP2's release hook.
                for tensor in all_gather_outputs:
                    if (storage := tensor.untyped_storage()).size() != 0:
                        storage.resize_(0)
            return result
        _, logical_size, comm_dtype = metadata
        qdata_gathered, scales_gathered = all_gather_outputs
        # FSDP2 hands Shard(i>0) outputs viewed as (-1, *input.shape[1:]) while
        # their storage holds the reassembled parameter layout.
        qdata_logical = qdata_gathered.view(logical_size)
        qdata_NK = qdata_logical.flatten(0, -2)
        scales_NK = scales_gathered.view(-1, logical_size[-1] // _MXFP8_BLOCK_SIZE)

        if out is None:
            with torch.no_grad():
                fprop_scale, dgrad_scale = _expand_32x32_scales_for_gemms(scales_NK)
            operands = _MXFP8LinearOperands(qdata_NK, fprop_scale, dgrad_scale)
            unsharded = _UnshardedFSDPTensor(
                qdata_logical, operands, _logical_dtype=comm_dtype
            )
            return unsharded, (fprop_scale, dgrad_scale)

        if not isinstance(out, _UnshardedFSDPTensor):
            raise RuntimeError("FSDP output does not own operands")
        existing = out.operands
        if (
            existing.weight_qdata_dgrad_NK.untyped_storage()._cdata
            != qdata_NK.untyped_storage()._cdata
        ):
            raise RuntimeError(
                "FSDP MXFP8 all-gather refill received different qdata storage"
            )
        scales = (
            existing.weight_scale_fprop_swizzled,
            existing.weight_scale_dgrad_swizzled,
        )
        with (
            torch.no_grad(),
            torch.autograd._unsafe_preserve_version_counter(
                tuple(t for t in scales if not t.is_inference())
            ),
        ):
            refilled = _expand_32x32_scales_for_gemms(scales_NK, out=existing)
        _validate_refilled_tensor_identity(scales, refilled)
        return None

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
