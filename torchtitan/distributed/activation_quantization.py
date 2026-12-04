# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Quantized storage of the activations remat retains for backward.

``ActivationRematConfig.quantization`` selects the format by config type. The
activation store (activation_store.py) quantizes a selected storage when it is
saved and dequantizes it when backward first reads it; it keeps the payload on
GPU or moves it to CPU without knowing the format. See ACTIVATION_STORE.md.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from torchtitan.config.configurable import Configurable
from torchtitan.distributed.local_compile import compile
from torchtitan.tools.utils import has_cuda_capability


@dataclass(frozen=True)
class QuantizedStorage:
    """How to rebuild one quantized storage from its payload."""

    dtype: torch.dtype

    def dequantize(self, parts: list[torch.Tensor]) -> torch.Tensor:
        """The storage as a flat tensor of ``dtype``, from ``parts``: the flat
        uint8 tensors ``ActivationQuantizer.quantize`` returned, or copies."""
        raise NotImplementedError


class ActivationQuantizer(Configurable):
    """Stores what selected save regions retain in a quantized format."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        regions: list[str]
        """
        Glob patterns of save regions, relative to a transformer block, whose
        retained tensors are stored quantized: on GPU, or on CPU if the region
        also matches ``offload_regions``. Block inputs are never quantized.
        """

    source_dtypes: tuple[torch.dtype, ...] = ()

    def __init__(self, config: Config) -> None:
        self.config = config

    def quantize(
        self, tensor: torch.Tensor
    ) -> tuple[QuantizedStorage, list[torch.Tensor]]:
        """Quantize the whole storage of ``tensor``, a save that covers it.

        Returns how to rebuild the storage and the payload: flat uint8 tensors
        on the storage's device.
        """
        raise NotImplementedError


_FLOAT8_BLOCK_SIZE = 128
_FLOAT8_DTYPE = torch.float8_e4m3fn
_FLOAT8_POS_INF_CODE = 0x7F
_FLOAT8_NEG_INF_CODE = 0xFF


def _quantize_float8(
    rows: torch.Tensor, data: torch.Tensor, scales: torch.Tensor
) -> None:
    """Block-wise FP8 of ``rows``, each padded to whole 128-element blocks:
    e4m3 values into ``data``, one float32 scale per block into ``scales``."""
    num_rows, row_len = rows.shape
    num_blocks = scales.shape[1]
    blocks = F.pad(rows.float(), (0, num_blocks * _FLOAT8_BLOCK_SIZE - row_len)).view(
        num_rows, num_blocks, _FLOAT8_BLOCK_SIZE
    )
    block_scales = (
        torch.where(blocks.isinf(), 0.0, blocks.abs()).amax(dim=-1, keepdim=True)
        / torch.finfo(_FLOAT8_DTYPE).max
    ).clamp_min(torch.finfo(torch.float32).tiny)
    block_scales = torch.where(
        blocks.isnan().any(dim=-1, keepdim=True), torch.nan, block_scales
    )
    codes = (blocks / block_scales).to(_FLOAT8_DTYPE).view(torch.uint8)
    codes = torch.where(
        blocks.isinf(),
        torch.where(blocks > 0, _FLOAT8_POS_INF_CODE, _FLOAT8_NEG_INF_CODE),
        codes,
    )
    data.view(torch.uint8).copy_(codes.view(num_rows, -1))
    scales.copy_(block_scales.view(num_rows, num_blocks))


def _dequantize_float8(
    data: torch.Tensor, scales: torch.Tensor, out: torch.Tensor
) -> None:
    """Inverse of _quantize_float8, into the rows of ``out``."""
    num_rows, num_blocks = scales.shape
    data = data.view(num_rows, num_blocks, _FLOAT8_BLOCK_SIZE)
    codes = data.view(torch.uint8)
    scales = scales.view(num_rows, num_blocks, 1)
    blocks = data.float() * scales
    keeps_inf = ~scales.isnan()
    blocks = torch.where(keeps_inf & (codes == _FLOAT8_POS_INF_CODE), torch.inf, blocks)
    blocks = torch.where(
        keeps_inf & (codes == _FLOAT8_NEG_INF_CODE), -torch.inf, blocks
    )
    out.copy_(blocks.view(num_rows, -1)[:, : out.shape[1]].to(out.dtype))


_compiled_quantize_float8 = compile(_quantize_float8, dynamic=True)
_compiled_dequantize_float8 = compile(_dequantize_float8, dynamic=True)


@dataclass(frozen=True)
class _Float8Blockwise1x128Storage(QuantizedStorage):
    num_rows: int
    row_len: int

    def dequantize(self, parts: list[torch.Tensor]) -> torch.Tensor:
        data, scales = parts
        out = torch.empty(
            self.num_rows, self.row_len, dtype=self.dtype, device=data.device
        )
        _compiled_dequantize_float8(
            data.view(_FLOAT8_DTYPE).view(self.num_rows, -1),
            scales.view(torch.float32).view(self.num_rows, -1),
            out,
        )
        return out.view(-1)


class Float8Blockwise1x128Quantizer(ActivationQuantizer):
    """``float8_e4m3fn`` with one float32 scale per 1x128 block, about half
    the bytes of bf16. Kimi K2 stores the inputs of its MoE up-projections and
    SwiGLU this way. Blocks run along the saved tensor's stride-1 dimension,
    and each row is padded to whole blocks. Infinities and NaNs round-trip."""

    @dataclass(kw_only=True, slots=True)
    class Config(ActivationQuantizer.Config):
        pass

    source_dtypes = (torch.bfloat16, torch.float16)

    def __init__(self, config: Config) -> None:
        accelerator = torch.accelerator.current_accelerator()
        if (
            accelerator is not None
            and accelerator.type == "cuda"
            and torch.version.hip is None
            and not has_cuda_capability(8, 9)
        ):
            raise ValueError(
                "Float8Blockwise1x128Quantizer needs SM89 or newer on NVIDIA "
                "GPUs: Triton has no float8_e4m3fn conversion before SM89."
            )
        super().__init__(config)

    def quantize(
        self, tensor: torch.Tensor
    ) -> tuple[QuantizedStorage, list[torch.Tensor]]:
        storage = tensor.untyped_storage()
        flat = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(storage)
        row_len = next(
            (
                size
                for size, stride in zip(tensor.shape, tensor.stride())
                if stride == 1 and size > 1
            ),
            flat.numel(),
        )
        num_rows = flat.numel() // row_len
        num_blocks = (row_len + _FLOAT8_BLOCK_SIZE - 1) // _FLOAT8_BLOCK_SIZE
        data = torch.empty(
            num_rows,
            num_blocks * _FLOAT8_BLOCK_SIZE,
            dtype=_FLOAT8_DTYPE,
            device=flat.device,
        )
        scales = torch.empty(
            num_rows, num_blocks, dtype=torch.float32, device=flat.device
        )
        _compiled_quantize_float8(flat.view(num_rows, row_len), data, scales)
        return (
            _Float8Blockwise1x128Storage(
                dtype=tensor.dtype, num_rows=num_rows, row_len=row_len
            ),
            [data.view(torch.uint8).view(-1), scales.view(torch.uint8).view(-1)],
        )
