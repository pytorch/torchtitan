# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Differentiable dequantized representations of V4.1's activation formats.

These operations model the published inference formats during training. They
retain floating point tensors; they do not allocate a packed serving KV cache.
"""

import torch


def _power_of_two_ceiling(x: torch.Tensor) -> torch.Tensor:
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - (mantissa == 0.5).int())


def fp8_activation(x: torch.Tensor, *, block_size: int = 32) -> torch.Tensor:
    """E4M3 values with power-of-two block scales and a straight-through gradient."""
    blocks = x.float().unflatten(-1, (-1, block_size))
    scale = _power_of_two_ceiling(
        blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448
    )
    values = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    dequantized = (values * scale).flatten(-2).to(x.dtype)
    return x + (dequantized - x).detach()


def fp4_values(x: torch.Tensor) -> torch.Tensor:
    """Round to E2M1, including round-to-nearest-even at each midpoint.

    E2M1 magnitudes step by 0.5 below 2, by 1 below 4, and by 2 up to 6. Each
    range starts at an even code, so ``torch.round`` (half to even) within a
    range rounds midpoints to the even code. Computed without lookup tables,
    which would copy from the host on every call. Expects fp32 input (the
    float steps promote lower-precision inputs to fp32).
    """
    magnitude = x.abs().clamp_max(6)
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    return torch.copysign(torch.round(magnitude / step) * step, x)


def fp4_activation(x: torch.Tensor, *, compressed_kv: bool = False) -> torch.Tensor:
    """NVFP4 (16 values, E4M3 scales) or MXFP4 (32 values, E8M0 scales)."""
    block_size = 16 if compressed_kv else 32
    blocks = x.float().unflatten(-1, (-1, block_size))
    minimum = 6 * (2**-9 if compressed_kv else 2**-126)
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(minimum) / 6
    scale = (
        scale.to(torch.float8_e4m3fn).float()
        if compressed_kv
        else _power_of_two_ceiling(scale)
    )
    dequantized = (fp4_values(blocks / scale) * scale).flatten(-2).to(x.dtype)
    return x + (dequantized - x).detach()
