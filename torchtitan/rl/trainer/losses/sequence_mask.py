# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RL-owned chunked loss wrapper with sequence-level IS ratio masking.

Computes each packed sequence's geometric-mean importance-sampling ratio
``exp(mean_seq(log p - log q))`` in a no-grad chunked pass over ``lm_head``,
builds a per-token ``sequence_keep_mask`` for sequences inside
``[sequence_ratio_mask_low, sequence_ratio_mask_high]``, and delegates the
backward chunked pass to ``ChunkedLossWrapper`` so inner-loss metrics stay
unscaled over all valid tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch

from torchtitan.components.loss import ChunkedLossWrapper, LossInput
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.rl.trainer.losses.policy_gradient import (
    compute_logprobs,
    PolicyGradientLoss,
)


class SequenceMaskedChunkedLossWrapper(ChunkedLossWrapper):
    """Chunked RL loss wrapper that drops packed sequences outside an IS ratio band.

    Example (bounds ``[0.999, 1.002]``):
        seq 1: mean(log p - log q) = 0.000 -> geo_mean = 1.000 -> kept
        seq 2: mean(log p - log q) = +0.05 -> geo_mean = 1.051 -> loss zeroed, metrics kept
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ChunkedLossWrapper.Config):
        sequence_ratio_mask_low: float
        """Lower bound on each sequence's geometric-mean IS ratio ``exp(mean(log p - log q))``."""

        sequence_ratio_mask_high: float
        """Upper bound on each sequence's geometric-mean IS ratio ``exp(mean(log p - log q))``."""

        def __post_init__(self) -> None:
            # Explicit base call: zero-arg super() fails on slots=True dataclasses.
            ChunkedLossWrapper.Config.__post_init__(self)
            if not (0.0 < self.sequence_ratio_mask_low < self.sequence_ratio_mask_high):
                raise ValueError(
                    "sequence_ratio_mask_low and sequence_ratio_mask_high must satisfy "
                    "0 < low < high, got "
                    f"({self.sequence_ratio_mask_low}, {self.sequence_ratio_mask_high})"
                )
            if not isinstance(self.loss_fn, PolicyGradientLoss.Config):
                raise ValueError(
                    "SequenceMaskedChunkedLossWrapper requires a PolicyGradientLoss.Config "
                    f"inner loss, got {type(self.loss_fn).__qualname__}"
                )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.sequence_ratio_mask_low = config.sequence_ratio_mask_low
        self.sequence_ratio_mask_high = config.sequence_ratio_mask_high

    def __call__(
        self,
        pred: LossInput,
        labels: LossInput,
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the no-grad sequence-ratio pre-pass and pass ``sequence_keep_mask`` into
        ``ChunkedLossWrapper.__call__``."""
        assert isinstance(pred, torch.Tensor) and isinstance(
            labels, torch.Tensor
        ), "SequenceMaskedChunkedLossWrapper requires single-output (non-MTP) pred/labels"
        lm_head = self.lm_head
        assert lm_head is not None, "Set lm_head before calling loss wrapper"

        sequence_ids = loss_inputs.pop("sequence_ids")
        generator_logprobs = loss_inputs["generator_logprobs"]
        loss_mask = loss_inputs["loss_mask"]
        temperature = loss_inputs.get("temperature")

        # Note: assumes pred arrives TP-replicated at [T, D] (coordinate with #6776 if TP
        # gather moves inside ChunkedLossWrapper, and #5707 for loss-token-only lm_head).
        num_chunks = self.num_chunks
        vocab_parallel_group = spmd_mesh_group("tp")
        assert isinstance(self.loss_fn, PolicyGradientLoss)
        global_vocab_size = self.loss_fn.global_vocab_size

        with torch.no_grad(), spmd.no_typecheck():
            hidden_chunks = pred.tensor_split(num_chunks, dim=0)
            label_chunks = labels.tensor_split(num_chunks, dim=0)
            seq_id_chunks = sequence_ids.tensor_split(num_chunks, dim=0)
            gen_lp_chunks = generator_logprobs.tensor_split(num_chunks, dim=0)
            mask_chunks = loss_mask.tensor_split(num_chunks, dim=0)
            temp_chunks = (
                temperature.tensor_split(num_chunks, dim=0)
                if isinstance(temperature, torch.Tensor)
                else None
            )

            # sequence_ids is cumsum(positions == 0) over local tokens, so max id <= T.
            # Static bin count T + 1 avoids any device-to-host .item() sync.
            num_bins = pred.shape[0] + 1
            device = pred.device
            seq_log_ratio_sum = torch.zeros(
                num_bins, dtype=torch.float32, device=device
            )
            seq_token_count = torch.zeros(num_bins, dtype=torch.float32, device=device)

            for chunk_index in range(num_chunks):
                logits = lm_head(hidden_chunks[chunk_index])
                trainer_logprobs = compute_logprobs(
                    logits,
                    label_chunks[chunk_index],
                    vocab_parallel_group=vocab_parallel_group,
                    return_entropy=False,
                    global_vocab_size=global_vocab_size,
                    temperature=(
                        temp_chunks[chunk_index] if temp_chunks is not None else None
                    ),
                )
                del logits

                gen_lp = gen_lp_chunks[chunk_index]
                valid = mask_chunks[chunk_index] & torch.isfinite(gen_lp)
                delta = (trainer_logprobs - gen_lp).float()
                log_is = torch.where(valid, delta, 0.0)

                sids = seq_id_chunks[chunk_index].long()
                seq_log_ratio_sum.scatter_add_(0, sids, log_is)
                seq_token_count.scatter_add_(0, sids, valid.float())

            seq_geo_mean = torch.exp(seq_log_ratio_sum / seq_token_count.clamp_min(1.0))
            # NaN/inf automatically fails both comparisons and drops the sequence.
            seq_keep = (seq_geo_mean >= self.sequence_ratio_mask_low) & (
                seq_geo_mean <= self.sequence_ratio_mask_high
            )
            token_keep = seq_keep[sequence_ids.long()]

        if spmd.is_type_checking():
            spmd.assert_local_type_like(token_keep, loss_mask)

        loss_inputs["sequence_keep_mask"] = token_keep
        return super().__call__(
            pred,
            labels,
            global_loss_token_counts=global_loss_token_counts,
            **loss_inputs,
        )
