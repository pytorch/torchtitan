# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 storage of retained activations (``ActivationRematConfig.storage_format``)."""

from dataclasses import dataclass
from fnmatch import fnmatch

import torch

from torchtitan.config.configurable import Configurable

__all__ = ["MXFP8ActivationStorage"]


class MXFP8ActivationStorage(Configurable):
    """Stores retained bf16 activations of selected save regions in MXFP8:
    float8_e4m3fn with one E8M0 scale per 32 consecutive elements, RCEIL
    rounding as ``MXFP8Linear`` pins it.

    ``ActivationStorageManager`` encodes a storage at its first save and
    decodes it at its first unpack; where the bytes live in between (GPU, or
    CPU via offload) is the manager's and the offloader's business. Encoding
    and decoding run on the current stream with torchao's row-wise Triton
    kernels, which need SM100+. This stores any retained tensor;
    ``MXFP8LinearTransform``'s ``linears_saving_inputs_for_backward_in_mxfp8``
    instead saves an MXFP8 linear's own quantized input for its backward GEMM.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        regions: list[str]
        """Glob patterns of save regions, relative to a transformer block,
        whose retained bf16 tensors are stored in MXFP8, e.g.
        ``["feed_forward.w13.*"]``. Block inputs are never stored in MXFP8."""

        def __post_init__(self) -> None:
            if not self.regions:
                raise ValueError(
                    "MXFP8ActivationStorage.Config.regions is empty; set "
                    "storage_format=None instead."
                )

    def __init__(self, config: Config) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (
            10,
            0,
        ):
            raise ValueError(
                "MXFP8 activation storage requires a CUDA GPU with SM100+: "
                "torchao's Triton MXFP8 cast kernels exist only there."
            )
        try:
            from torchao.prototype.mx_formats.kernels import (  # noqa: F401
                triton_mxfp8_dequant_dim0,
                triton_to_mxfp8_dim0,
            )

            from . import linear  # noqa: F401
        except ImportError as import_error:
            raise ValueError(
                "MXFP8 activation storage needs torchao's MXFP8 kernels; install "
                "the torchao version in requirements."
            ) from import_error
        self.regions = config.regions

    def selects(self, region: str) -> bool:
        """Whether a save from ``region`` asks for MXFP8."""
        return any(fnmatch(region, pattern) for pattern in self.regions)

    def decline_reason(self, tensor: torch.Tensor, nbytes: int) -> str | None:
        """Why the storage (``nbytes``) that ``tensor`` first saves can't be
        stored in MXFP8, or None if it can."""
        from .tensor import _MXFP8_BLOCK_SIZE

        if tensor.dtype != torch.bfloat16:
            return f"{tensor.dtype}, not bfloat16"
        # Encoding reads every byte of the storage, and bytes no save covers
        # may be uninitialized: a NaN there would make its whole 32-element
        # block decode to NaN.
        if not (
            tensor.is_contiguous()
            and tensor.storage_offset() == 0
            and tensor.numel() * tensor.element_size() == nbytes
        ):
            return "first save does not cover its whole storage"
        if (nbytes // 2) % _MXFP8_BLOCK_SIZE:
            return "not a multiple of 32 elements"
        return None

    def encode(self, data: torch.Tensor) -> torch.Tensor:
        """MXFP8 of a bf16 storage given as flat uint8: one flat uint8 tensor,
        the data, then the scales."""
        from torchao.prototype.mx_formats.kernels import triton_to_mxfp8_dim0

        from .linear import _MXFP8_SCALING_MODE
        from .tensor import _MXFP8_BLOCK_SIZE

        flat = data.view(torch.bfloat16)
        scaled, scale = triton_to_mxfp8_dim0(
            flat.view(-1, _columns(flat.numel())),
            inner_block_size=_MXFP8_BLOCK_SIZE,
            scaling_mode=_MXFP8_SCALING_MODE,
        )
        return torch.cat(
            [scaled.view(torch.uint8).view(-1), scale.view(torch.uint8).view(-1)]
        )

    def decode(self, encoded: torch.Tensor, nbytes: int) -> torch.Tensor:
        """Inverse of ``encode``: the original ``nbytes`` as flat uint8."""
        from torchao.prototype.mx_formats.kernels import triton_mxfp8_dequant_dim0

        from .tensor import _MXFP8_BLOCK_SIZE

        numel = nbytes // 2
        columns = _columns(numel)
        scaled = encoded[:numel].view(torch.float8_e4m3fn).view(-1, columns)
        # uint8, not float8_e8m0fnu: given e8m0 scales, this kernel returns
        # zeros. TODO: report to torchao and link the issue.
        scale = encoded[numel:].view(scaled.shape[0], columns // _MXFP8_BLOCK_SIZE)
        return (
            triton_mxfp8_dequant_dim0(scaled, scale, torch.bfloat16, _MXFP8_BLOCK_SIZE)
            .view(-1)
            .view(torch.uint8)
        )


def _columns(numel: int) -> int:
    """Row length for the row-wise kernels over a flat storage. Blocks are 32
    consecutive elements whatever the row length; longer rows only suit the
    kernels' tiling."""
    columns = 4096
    while numel % columns:
        columns //= 2
    return columns
