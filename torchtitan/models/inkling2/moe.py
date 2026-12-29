# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 routes in FP32 around native BF16 expert computation."""

from dataclasses import dataclass

import torch

from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.tools.utils import set_default_dtype


class Inkling2RouterGate(HiMidLoLinear):
    """Keep the router weight in FP32 even with BF16 master weights."""

    @dataclass(kw_only=True, slots=True)
    class Config(HiMidLoLinear.Config):
        preserve_dtype_params: tuple[str, ...] = ("weight",)

    def __init__(self, config: Config):
        with set_default_dtype(torch.float32):
            super().__init__(config)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        with torch.autocast(input.device.type, enabled=False):
            return super().forward(input)
