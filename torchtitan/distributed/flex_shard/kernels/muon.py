# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reference PyTorch Muon local ops and the MuonKernels extension contract."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = [
    "MuonKernels",
    "PYTORCH_MUON_KERNELS",
    "decay_and_update_",
    "momentum_",
]


def momentum_(
    gradient: Tensor,
    momentum_buffer: Tensor,
    out: Tensor,
    *,
    weight: float,
    momentum: float,
    nesterov: bool,
) -> None:
    """Update momentum and write the tensor passed to Muon computation."""
    momentum_buffer.lerp_(gradient, weight)
    if nesterov:
        torch.lerp(gradient, momentum_buffer, momentum, out=out)
    else:
        out.copy_(momentum_buffer)


def decay_and_update_(
    parameter: Tensor,
    direction: Tensor,
    *,
    decay: float,
    alpha: float,
    row_scale: Tensor | None = None,
) -> None:
    """Apply optional row scaling, decoupled weight decay, and Muon update."""
    if row_scale is not None:
        direction.mul_(row_scale)
    parameter.mul_(decay)
    parameter.add_(direction, alpha=alpha)


def _no_validation(_params: Iterable[Tensor]) -> None:
    return None


@dataclass(frozen=True, kw_only=True, slots=True)
class MuonKernels:
    """Explicit, open-box kernel bundle for DistMuon's local tensor stages.

    Kernels must execute in-place on the current stream with no host sync and
    no retained references to input tensors, and must preserve eager parity for
    every tensor accepted by ``check_supported``.
    """

    name: str
    momentum_: Callable[..., None] = momentum_
    decay_and_update_: Callable[..., None] = decay_and_update_
    check_supported: Callable[[Iterable[Tensor]], None] = _no_validation


PYTORCH_MUON_KERNELS = MuonKernels(name="pytorch")
