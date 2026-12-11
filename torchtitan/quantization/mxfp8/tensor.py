# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 specialization of the generic FSDP unsharded-tensor lifecycle."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor
from torch.utils import _pytree as pytree

from torchao.prototype.mx_formats.kernels import (
    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
)

from .._fsdp_tensor import (
    _ShardedFSDPTensor,
    _UnshardedFSDPTensor,
    _validate_refilled_tensor_identity,
)

__all__ = ["precompute_mxfp8_shards_for_fsdp"]

# One E8M0 scale per 32 elements along the scaled axis, per the OCP
# microscaling spec. Weight quantization uses a *square* 32x32 tile --
# side equal to the block size is the only shape that is a valid MX
# group along both axes at once, which is what makes it transpose-
# invariant and lets FPROP and DGRAD share one qdata allocation.
_MXFP8_BLOCK_SIZE = 32
_MXFP8_ALL_GATHER_TAG = "mxfp8_32x32"
_ShardCacheEntry = tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]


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
    """The persistent BF16 linear parameter; quantizes to MXFP8 on unshard.

    This is the sharded state only. FSDP shards, all-gathers, reduces
    gradients into, and checkpoints this BF16 parameter. The MXFP8 operands it
    produces live on a ``_UnshardedFSDPTensor`` for one unshard lifetime; that
    holder is generic, so quantization is the only thing a format supplies.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        enable_fsdp_mxfp8_all_gather: bool = False,
        _shard_cache: list[_ShardCacheEntry | None] | None = None,
        **logical_metadata: Any,
    ) -> None:
        super().__init__(tensor, **logical_metadata)
        self._enable_fsdp_mxfp8_all_gather = enable_fsdp_mxfp8_all_gather
        # 1-slot mutable cache box shared across identity aliases (e.g. nn.Parameter).
        self._shard_cache: list[_ShardCacheEntry | None] = (
            _shard_cache if _shard_cache is not None else [None]
        )
        self._fsdp_mxfp8_all_gather_unsupported = False

    def __tensor_flatten__(self) -> tuple[list[str], tuple[Any, ...]]:
        return ["_tensor"], (self.dtype, self._enable_fsdp_mxfp8_all_gather)

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, metadata, outer_size, outer_stride):
        del outer_size, outer_stride
        return cls(
            inner_tensors["_tensor"],
            enable_fsdp_mxfp8_all_gather=metadata[1] if len(metadata) > 1 else False,
        )

    def _rewrap(self, tensor: torch.Tensor) -> _LinearShardedTensorWithMXFP8Compute:
        t = self._tensor
        same_view = (
            tensor.untyped_storage()._cdata == t.untyped_storage()._cdata
            and tensor.shape == t.shape
            and tensor.stride() == t.stride()
            and tensor.storage_offset() == t.storage_offset()
        )
        return type(self)(
            tensor,
            enable_fsdp_mxfp8_all_gather=self._enable_fsdp_mxfp8_all_gather,
            _shard_cache=self._shard_cache if same_view else None,
        )

    @classmethod
    # pyrefly: ignore [bad-param-name-override]
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func._schema.is_mutable:
            # In-place ATen ops inside __torch_dispatch__ (e.g. DTensor optimizer
            # updates) do not bump self._tensor._version.
            pytree.tree_map_only(cls, cls._clear_cache, (args, kwargs))
        return super().__torch_dispatch__(func, types, args, kwargs)

    def _clear_cache(self) -> None:
        self._shard_cache[0] = None

    def fsdp_should_release_all_gather_outputs_after_post_all_gather(self) -> bool:
        return not self._enable_fsdp_mxfp8_all_gather

    def _cache_key(self, dtype: torch.dtype) -> tuple[Any, ...]:
        t = self._tensor
        return (dtype, t.device, t.shape, t._version, t.data_ptr())

    def _is_mxfp8_shard_eligible(self, dtype: torch.dtype) -> bool:
        t = self._tensor
        return (
            self._enable_fsdp_mxfp8_all_gather
            and not self._fsdp_mxfp8_all_gather_unsupported
            and dtype == torch.bfloat16
            and t.ndim >= 2
            and t.numel() > 0
            and all(d % _MXFP8_BLOCK_SIZE == 0 for d in t.shape[-2:])
        )

    @torch.no_grad()
    def precompute_mxfp8_shard(self, param_dtype: torch.dtype = torch.bfloat16) -> bool:
        """Pre-quantize the local shard so the next FSDP all-gather skips casting."""
        if not self._is_mxfp8_shard_eligible(param_dtype):
            return False
        qdata, scales = _quantize_mxfp8_shard(self._tensor.to(param_dtype).contiguous())
        self._shard_cache[0] = (qdata, scales, self._cache_key(param_dtype))
        return True

    # pyrefly: ignore [bad-override]
    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        comm_dtype = mp_policy.param_dtype or self._tensor.dtype
        t = self._tensor
        eligible = self._is_mxfp8_shard_eligible(comm_dtype) and mesh.size() > 1
        if (
            not eligible
            or t.shape[1:] != outer_size[1:]
            or t.size(0) * mesh.size() != outer_size[0]
        ):
            if eligible:
                self._fsdp_mxfp8_all_gather_unsupported = True
                self._clear_cache()
            return super().fsdp_pre_all_gather(
                mesh, outer_size, outer_stride, module, mp_policy
            )
        entry = self._shard_cache[0]
        if entry is not None and entry[2] == self._cache_key(comm_dtype):
            qdata, scales = entry[0], entry[1]
        else:
            self._clear_cache()
            with torch.no_grad():
                qdata, scales = _quantize_mxfp8_shard(t.to(comm_dtype).contiguous())
        return (qdata, scales), (_MXFP8_ALL_GATHER_TAG, comm_dtype)

    def fsdp_post_all_gather(
        self, all_gather_outputs, metadata, param_dtype, *, out=None
    ):
        if not isinstance(metadata, tuple) or metadata[:1] != (_MXFP8_ALL_GATHER_TAG,):
            return super().fsdp_post_all_gather(
                all_gather_outputs, metadata, param_dtype, out=out
            )
        _, comm_dtype = metadata
        qdata_gathered, scales_gathered = all_gather_outputs
        qdata_NK = qdata_gathered.flatten(0, -2)
        scales_NK = scales_gathered.flatten(0, -2)

        if out is None:
            with torch.no_grad():
                fprop_scale, dgrad_scale = _expand_32x32_scales_for_gemms(scales_NK)
            operands = _MXFP8LinearOperands(qdata_NK, fprop_scale, dgrad_scale)
            unsharded = _UnshardedFSDPTensor(
                qdata_gathered, operands, _logical_dtype=comm_dtype
            )
            return unsharded, (fprop_scale, dgrad_scale)

        if not isinstance(out, _UnshardedFSDPTensor):
            raise RuntimeError("FSDP output does not own operands")
        existing = out.operands
        scales = (
            existing.weight_scale_fprop_swizzled,
            existing.weight_scale_dgrad_swizzled,
        )
        copy_qdata = (
            existing.weight_qdata_dgrad_NK.untyped_storage()._cdata
            != qdata_NK.untyped_storage()._cdata
        )
        preserved = (existing.weight_qdata_dgrad_NK, *scales) if copy_qdata else scales
        with (
            torch.no_grad(),
            torch.autograd._unsafe_preserve_version_counter(
                tuple(t for t in preserved if not t.is_inference())
            ),
        ):
            if copy_qdata:
                existing.weight_qdata_dgrad_NK.copy_(qdata_NK)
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


@torch.no_grad()
def precompute_mxfp8_shards_for_fsdp(
    model: nn.Module | Iterable[nn.Module], *, param_dtype: torch.dtype = torch.bfloat16
) -> int:
    """Pre-quantize local MXFP8 shards for FSDP2 parameters with MXFP8 all-gather."""
    modules = (model,) if isinstance(model, nn.Module) else tuple(model)
    refreshed = 0
    seen: set[int] = set()
    for module in modules:
        for param in module.parameters():
            local = param._local_tensor if isinstance(param, DTensor) else param
            if (
                isinstance(local, _LinearShardedTensorWithMXFP8Compute)
                and id(local) not in seen
            ):
                seen.add(id(local))
                refreshed += int(local.precompute_mxfp8_shard(param_dtype=param_dtype))
    return refreshed
