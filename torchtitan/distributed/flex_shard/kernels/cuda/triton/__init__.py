# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CUDA Triton kernel loaders (import Triton lazily when called)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...muon import MuonKernels

__all__ = ["cuda_triton_muon_kernels"]


def cuda_triton_muon_kernels() -> MuonKernels:
    """Return the CUDA Triton MuonKernels bundle, importing Triton lazily."""
    from .muon import CUDA_TRITON_MUON_KERNELS

    return CUDA_TRITON_MUON_KERNELS
