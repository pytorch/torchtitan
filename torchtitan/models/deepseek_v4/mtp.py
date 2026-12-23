# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch_remat as remat

from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.mtp import shard_mtp_valid_mask_across_tp
from torchtitan.models.common.nn_modules import RMSNorm

from .model import DeepSeekV4TransformerBlock

if TYPE_CHECKING:
    from .attention import DeepSeekV4CompressedSparseAttentionMetadata
    from .mhc import HcHead


class DeepSeekV4MTPBlock(DeepSeekV4TransformerBlock):
    """One auxiliary multi-token prediction depth for DeepSeek V4."""

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV4TransformerBlock.Config):
        enorm: RMSNorm.Config
        hnorm: RMSNorm.Config
        e_proj: Linear.Config
        h_proj: Linear.Config
        mtp_norm: RMSNorm.Config
        hc_head: "HcHead.Config"

    def __init__(self, config: Config):
        super().__init__(config)
        self.enorm = config.enorm.build()
        self.hnorm = config.hnorm.build()
        self.e_proj = config.e_proj.build()
        self.h_proj = config.h_proj.build()
        self.mtp_norm = config.mtp_norm.build()
        self.hc_head = config.hc_head.build()

    def forward(  # pyrefly: ignore[bad-param-name-override, bad-override]
        self,
        mtp_input_embed: torch.Tensor,
        prev_hc_hidden: torch.Tensor,
        mtp_input_ids_T: torch.Tensor,
        mtp_input_valid_mask: torch.Tensor,
        attention_metadata: "DeepSeekV4CompressedSparseAttentionMetadata | None",
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prev_hc_hidden.ndim != 3:
            raise ValueError(
                "DeepSeek V4 MTP expects an HC hidden state with shape "
                "[tokens, hc_mult, hidden], got "
                f"{tuple(prev_hc_hidden.shape)}."
            )

        # Under SP, prev_hc_hidden arrives sharded on tokens across TP while the
        # mask arrives replicated. The MoE owns padding-mask sharding.
        local_mtp_input_valid_mask = shard_mtp_valid_mask_across_tp(
            mtp_input_valid_mask
        )
        prev_hc_hidden = prev_hc_hidden * local_mtp_input_valid_mask.view(-1, 1, 1).to(
            dtype=prev_hc_hidden.dtype
        )

        embed_hidden = self.e_proj(self.enorm(mtp_input_embed))
        prev_hidden = self.h_proj(self.hnorm(prev_hc_hidden))
        # The unsqueeze and the add read both projection outputs with bare ops.
        remat.recompute_needs_tensor(embed_hidden, prev_hidden)
        hidden = embed_hidden.unsqueeze(1) + prev_hidden
        next_hc_hidden = super().forward(
            hidden,
            mtp_input_ids_T,
            attention_metadata,
            positions,
            padding_mask=(
                ~mtp_input_valid_mask
                if padding_mask is None
                else ~mtp_input_valid_mask | padding_mask
            ),
            aux_loss_denominator=aux_loss_denominator,
        )
        prediction_hidden = self.hc_head(next_hc_hidden)
        prediction_hidden = maybe_gather_tp_input(
            self.mtp_norm, self.mtp_norm(prediction_hidden)
        )
        return next_hc_hidden, prediction_hidden


__all__ = ["DeepSeekV4MTPBlock"]
