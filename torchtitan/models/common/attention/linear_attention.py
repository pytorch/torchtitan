# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pieces shared by the linear-attention families (Gated DeltaNet and KDA).

Family modules (``gdn.py``, ``kda.py``) import from here and never from each
other; their context-parallel variants share ``cp_linear_attention.py``.
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch
from torch.export import register_dataclass

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.models.common.attn_gym import (
    _ConfiguredShortConv,
    _L2Norm,
    _ShortConv,
    is_missing_kernel,
    KernelOptions,
)

from .attention import Attention, VarlenAttentionMetadata

# The shared Attention Gym kernels run on rank-local heads inside each family's
# local SPMD region. Family modules register their family-specific kernels.
for _kernel_function in (_ShortConv, _ConfiguredShortConv, _L2Norm):
    if not is_missing_kernel(_kernel_function):
        spmd.register_local_autograd_function(_kernel_function)


class LinearAttention(Attention):
    """Base class for recurrent linear attention layers."""

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        pass


@dataclass(frozen=True, slots=True)
class LinearAttentionMetadata:
    """Sequence metadata shared by convolutional linear-attention backends."""

    varlen: VarlenAttentionMetadata | None
    num_conv_history_tokens: int

    def annotate_spmd_types(self) -> None:
        """Annotate sequence offsets."""
        if self.varlen is not None:
            self.varlen.annotate_spmd_types()


# Expose tensor fields to pytree so CUDA graph replay copies fresh offsets.
register_dataclass(LinearAttentionMetadata)


def chunk_kernel_options(q: torch.Tensor) -> KernelOptions:
    """Select Attention Gym's chunk backend: ``"auto"`` where warpdrive may run, else ``"fused"``.

    Attention Gym's default backend (``"auto"``) picks warpdrive on supported GPUs,
    where it is 2.3-3.9x faster than fused (Qwen3.5-27B GDN fwd+bwd on GB300).
    ``"auto"`` ignores deterministic mode, batch-invariant mode, batch size, and
    dtype, so pass these options to every chunk call.

    Example:
        packed (B=1) CUDA fp16/bf16 -> ``{"backend": "auto"}``
        deterministic mode          -> ``{"backend": "fused"}`` (warpdrive backward is not checked for determinism)
        batch-invariant mode        -> ``{"backend": "fused"}`` (matches fused decode; warpdrive plans vary with shape)
        CPU, batch > 1, or fp32     -> ``{"backend": "fused"}`` (warpdrive needs packed fp16/bf16 CUDA)
    """
    allow_warpdrive = (
        q.is_cuda
        and not torch.are_deterministic_algorithms_enabled()
        and not is_in_batch_invariant_mode()
        and q.shape[0] == 1
        and q.dtype in (torch.float16, torch.bfloat16)
    )
    return KernelOptions(backend="auto" if allow_warpdrive else "fused")
