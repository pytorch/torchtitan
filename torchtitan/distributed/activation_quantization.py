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

import spmd_types as spmd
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

    def validate_save(
        self, tensor: torch.Tensor, *, module_fqn: str, region: str
    ) -> None:
        """Raise a ValueError if the save ``tensor`` cannot be quantized."""
        raise NotImplementedError

    def quantize(
        self, tensor: torch.Tensor
    ) -> tuple[QuantizedStorage, list[torch.Tensor]]:
        """Quantize the whole storage of ``tensor``, a save that
        ``validate_save`` accepted.

        Returns how to rebuild the storage and the payload: flat uint8 tensors
        on the storage's device.
        """
        raise NotImplementedError


_FLOAT8_BLOCK_SIZE = 128
_FLOAT8_DTYPE = torch.float8_e4m3fn
_FLOAT8_POS_INF_CODE = 0x7F
_FLOAT8_NEG_INF_CODE = 0xFF


def _quantize_float8(
    flat: torch.Tensor, data: torch.Tensor, scales: torch.Tensor
) -> None:
    """Block-wise FP8 of ``flat``, padded to whole 128-element blocks: e4m3
    values into ``data``, one float32 scale per block into ``scales``."""
    num_blocks = scales.shape[0]
    blocks = F.pad(
        flat.float(), (0, num_blocks * _FLOAT8_BLOCK_SIZE - flat.numel())
    ).view(num_blocks, _FLOAT8_BLOCK_SIZE)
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
    data.view(torch.uint8).copy_(codes)
    scales.copy_(block_scales.view(num_blocks))


def _dequantize_float8(
    data: torch.Tensor, scales: torch.Tensor, out: torch.Tensor
) -> None:
    """Inverse of _quantize_float8, into ``out``."""
    codes = data.view(torch.uint8)
    scales = scales.view(-1, 1)
    blocks = data.float() * scales
    keeps_inf = ~scales.isnan()
    blocks = torch.where(keeps_inf & (codes == _FLOAT8_POS_INF_CODE), torch.inf, blocks)
    blocks = torch.where(
        keeps_inf & (codes == _FLOAT8_NEG_INF_CODE), -torch.inf, blocks
    )
    out.copy_(blocks.view(-1)[: out.numel()].to(out.dtype))


_compiled_quantize_float8 = compile(_quantize_float8, dynamic=True)
_compiled_dequantize_float8 = compile(_dequantize_float8, dynamic=True)


@dataclass(frozen=True)
class _Float8Blockwise128Storage(QuantizedStorage):
    numel: int

    def dequantize(self, parts: list[torch.Tensor]) -> torch.Tensor:
        data, scales = parts
        out = torch.empty(self.numel, dtype=self.dtype, device=data.device)
        _compiled_dequantize_float8(
            data.view(_FLOAT8_DTYPE).view(-1, _FLOAT8_BLOCK_SIZE),
            scales.view(torch.float32),
            out,
        )
        return out


class Float8Blockwise128Quantizer(ActivationQuantizer):
    """``float8_e4m3fn`` with one float32 scale per 128 consecutive elements
    of a storage, about half the bytes of bf16. Kimi K2 stores the inputs of
    its MoE up-projections and SwiGLU in FP8 with one scale per 1x128 tile,
    which is the same where rows are a multiple of 128 elements. Infinities
    and NaNs round-trip."""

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
                "Float8Blockwise128Quantizer needs SM89 or newer on NVIDIA "
                "GPUs: Triton has no float8_e4m3fn conversion before SM89."
            )
        super().__init__(config)

    def validate_save(
        self, tensor: torch.Tensor, *, module_fqn: str, region: str
    ) -> None:
        numel = tensor.untyped_storage().nbytes() // tensor.element_size()
        dims = sorted(
            (stride, size)
            for size, stride in zip(tensor.shape, tensor.stride())
            if size > 1 and stride != 0
        )
        run, outer_strides = 1, []
        for stride, size in dims:
            if stride == run and not outer_strides:
                run *= size
            else:
                outer_strides.append(stride)
        offset = tensor.storage_offset()
        if (offset == 0 and run == numel) or all(
            x % _FLOAT8_BLOCK_SIZE == 0 for x in (offset, run, *outer_strides)
        ):
            return
        raise ValueError(
            f"{module_fqn}: cannot quantize what {region} saves: a "
            f"{list(tensor.shape)} view of a {numel}-element buffer shares "
            f"{_FLOAT8_BLOCK_SIZE}-element blocks with the rest of the buffer, "
            "which may hold uninitialized bytes that would corrupt a block's "
            f"scale. Remove {region} from quantization.regions."
        )

    def quantize(
        self, tensor: torch.Tensor
    ) -> tuple[QuantizedStorage, list[torch.Tensor]]:
        storage = tensor.untyped_storage()
        flat = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(storage)
        num_blocks = (flat.numel() + _FLOAT8_BLOCK_SIZE - 1) // _FLOAT8_BLOCK_SIZE
        data = torch.empty(
            num_blocks, _FLOAT8_BLOCK_SIZE, dtype=_FLOAT8_DTYPE, device=flat.device
        )
        scales = torch.empty(num_blocks, dtype=torch.float32, device=flat.device)
        with spmd.no_typecheck():
            _compiled_quantize_float8(flat, data, scales)
        return (
            _Float8Blockwise128Storage(dtype=tensor.dtype, numel=flat.numel()),
            [data.view(torch.uint8).view(-1), scales.view(torch.uint8)],
        )
