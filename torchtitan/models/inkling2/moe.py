# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 routes and combines in FP32 around native BF16 expert computation."""

from dataclasses import dataclass

import torch

from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher
from torchtitan.ops.scatter_add import deterministic_scatter_add
from torchtitan.tools.utils import set_default_dtype

# T = tokens, D = model width, N = routed token-expert pairs.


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


# TODO: Delete this dispatcher once https://github.com/pytorch/torchtitan/pull/6326 lands.
class Inkling2TokenDispatcher(AllToAllTokenDispatcher):
    """Round to the residual dtype only after summing the weighted experts."""

    @dataclass(kw_only=True, slots=True)
    class Config(AllToAllTokenDispatcher.Config):
        pass

    def _score_and_scatter_add(
        self,
        routed_output_ND: torch.Tensor,
        topk_scores_N: torch.Tensor,
        token_indices_N: torch.Tensor,
        x_TD: torch.Tensor,
    ) -> torch.Tensor:
        weighted_ND = routed_output_ND * topk_scores_N.float().unsqueeze(-1)
        return deterministic_scatter_add(
            torch.zeros_like(x_TD, dtype=torch.float32),
            token_indices_N.unsqueeze(-1).expand_as(weighted_ND),
            weighted_ND,
        ).to(x_TD.dtype)
