# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyrefly: ignore-errors

"""Override for the Qwen3.8-Flash-Next gated residual read.

Replaces ``GatedResidual``'s compiled ``hc_norm`` with Triton kernels that
carry a hand-written backward (fusing the input gradient with the token-wise
weight-gradient sum). The fused ``[down | inject]`` projection, ``up``
projection, and stream read are unchanged on ``GatedResidual``.

Activate with::

    --override torchtitan_recipes.overrides.flash_next_gated_residual.fused_gated_residual
"""

from dataclasses import dataclass, replace

import torch

from torchtitan.config import derive, override
from torchtitan.models.qwen3_8_flash_next.model import GatedResidual
from torchtitan.models.qwen3_8_flash_next.norm import GroupedOffsetRMSNorm

from torchtitan_recipes.overrides.flash_next_grouped_rms_norm import (
    grouped_offset_rms_norm,
)

__all__ = ["TritonGroupedOffsetRMSNorm", "fused_gated_residual"]


class TritonGroupedOffsetRMSNorm(GroupedOffsetRMSNorm):
    """``GroupedOffsetRMSNorm`` that runs as Triton kernels with a hand-written backward."""

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedOffsetRMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return grouped_offset_rms_norm(
            input,
            self.weight,
            eps=self.eps,
            group_size=self.group_size,
        )


@override(
    target=GatedResidual.Config,
    exact=True,
    description="Run Flash-Next's gated residual read with a Triton hc_norm kernel.",
)
def fused_gated_residual(cfg: GatedResidual.Config) -> GatedResidual.Config:
    if type(cfg.hc_norm) is not GroupedOffsetRMSNorm.Config:
        raise ValueError(
            "fused_gated_residual requires a plain GroupedOffsetRMSNorm "
            f"hc_norm, got {type(cfg.hc_norm).__qualname__}"
        )
    return replace(cfg, hc_norm=derive(cfg.hc_norm, TritonGroupedOffsetRMSNorm.Config))
