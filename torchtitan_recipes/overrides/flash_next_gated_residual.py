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
projection, and stream read are inherited unchanged from ``GatedResidual``.

Activate with::

    --override torchtitan_recipes.overrides.flash_next_gated_residual.fused_gated_residual
"""

from dataclasses import dataclass

import torch

from torchtitan.config import derive, override
from torchtitan.models.qwen3_8_flash_next.model import GatedResidual
from torchtitan.models.qwen3_8_flash_next.norm import GroupedOffsetRMSNorm

from torchtitan_recipes.overrides.flash_next_grouped_rms_norm import (
    grouped_offset_rms_norm,
)

__all__ = ["FusedGatedResidual", "fused_gated_residual"]


class FusedGatedResidual(GatedResidual):
    """``GatedResidual`` with a Triton ``hc_norm`` kernel.

    Parameters and checkpoint keys are unchanged.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GatedResidual.Config):
        def __post_init__(self) -> None:
            GatedResidual.Config.__post_init__(self)
            # forward() reads hc_norm's weight, eps and group size directly.
            if type(self.hc_norm) is not GroupedOffsetRMSNorm.Config:
                raise ValueError(
                    "FusedGatedResidual requires a plain GroupedOffsetRMSNorm "
                    f"hc_norm, got {type(self.hc_norm).__qualname__}"
                )

    def forward(
        self, x_TC: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm_TC = grouped_offset_rms_norm(
            x_TC,
            self.hc_norm.weight,
            eps=self.hc_norm.eps,
            group_size=self.hc_norm.group_size,
        )
        return self._forward_from_norm(x_TC, x_norm_TC)


@override(
    target=GatedResidual.Config,
    exact=True,
    description=("Run Flash-Next's gated residual read with a Triton hc_norm kernel."),
)
def fused_gated_residual(cfg: GatedResidual.Config) -> FusedGatedResidual.Config:
    return derive(cfg, FusedGatedResidual.Config)
