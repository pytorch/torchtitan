# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Open-box kernel bundles for FlexShard optimizers."""

from .muon import decay_and_update_, momentum_, MuonKernels, PYTORCH_MUON_KERNELS

__all__ = [
    "MuonKernels",
    "PYTORCH_MUON_KERNELS",
    "decay_and_update_",
    "momentum_",
]
