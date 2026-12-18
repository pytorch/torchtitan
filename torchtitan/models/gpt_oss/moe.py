# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat
from torch import nn

from torchtitan.models.common.linear import GroupedLinear

# Shape suffix legend: R = routed rows, E = experts, I = input features,
# O = flattened output features, including stacked projections.


@spmd.register_local_autograd_function
class _RepeatExpertBias(torch.autograd.Function):
    """Repeat row ``e`` of ``bias_EO`` ``rows_E[e]`` times; the backward is a GEMM.

    Autograd's own backward adds each row's grad into the bias with ``index_add_``, on
    CUDA with atomics in the bias dtype. A bf16 bias then loses most rows once its
    running sum is large. ``one_hot_ER @ grad_RO`` accumulates in fp32 and rounds once.

    The caller appends a zero bias row for tail padding, so E is one more than the
    number of experts here.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx, bias_EO: torch.Tensor, rows_E: torch.Tensor, output_rows: int
    ) -> torch.Tensor:
        ctx.save_for_backward(rows_E)
        return bias_EO.repeat_interleave(rows_E, dim=0, output_size=output_rows)

    @staticmethod
    def backward(ctx, grad_RO: torch.Tensor):  # pyrefly: ignore[bad-override]
        (rows_E,) = ctx.saved_tensors
        expert_R = torch.repeat_interleave(rows_E, output_size=grad_RO.shape[0])
        experts_E = torch.arange(rows_E.shape[0], device=rows_E.device)
        one_hot_ER = (experts_E.unsqueeze(-1) == expert_R).to(grad_RO.dtype)
        return one_hot_ER @ grad_RO, None, None


class GptOssGroupedLinear(GroupedLinear):
    """Grouped linear with GPT-OSS per-expert bias."""

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedLinear.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        self.bias = nn.Parameter(torch.empty(self.weight.shape[:-1]))

    def forward(
        self,
        input_RI: torch.Tensor,
        offsets_E: torch.Tensor,
        *,
        scores_R: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_RO = super().forward(input_RI, offsets_E, scores_R=scores_R)
        bias_RO = self._expand_grouped_bias(
            self.bias.flatten(1), offsets_E, output_RO.shape[0]
        )
        if scores_R is not None:
            bias_RO = (bias_RO * scores_R.reshape(-1, 1).to(torch.float32)).to(
                output_RO.dtype
            )
        # Match the matmul's policy: replaying even this cheap add after a saved
        # matmul would force retention of its full routed output.
        return remat.region(
            self._add_grouped_bias,
            self.remat_region_name("bias_add"),
            recompute=self.remat_should_recompute("grouped_mm"),
        )(output_RO, bias_RO.reshape_as(output_RO))

    @staticmethod
    def _expand_grouped_bias(
        bias_EO: torch.Tensor,
        offsets_E: torch.Tensor,
        output_rows: int,
    ) -> torch.Tensor:
        """Expand expert bias across routed rows and zero-valued tail padding."""
        counts_E = torch.diff(torch.cat((offsets_E.new_zeros(1), offsets_E)))
        tail_count = (output_rows - offsets_E[-1]).unsqueeze(0).to(counts_E.dtype)
        padded_bias = torch.cat((bias_EO, bias_EO.new_zeros(1, bias_EO.shape[-1])))
        return _RepeatExpertBias.apply(
            padded_bias, torch.cat((counts_E, tail_count)).long(), output_rows
        )

    def _add_grouped_bias(
        self,
        output_RO: torch.Tensor,
        bias_RO: torch.Tensor,
    ) -> torch.Tensor:
        return output_RO + bias_RO.to(output_RO.dtype)
