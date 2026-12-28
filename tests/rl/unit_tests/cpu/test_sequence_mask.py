# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn as nn

from torchtitan.components.loss import compute_logprobs
from torchtitan.rl.trainer.losses.cispo import CISPOLoss
from torchtitan.rl.trainer.losses.sequence_mask import SequenceMaskedChunkedLossWrapper


def test_sequence_masked_wrapper_zeroes_out_of_band_sequence_gradient() -> None:
    torch.manual_seed(0)
    hidden_dim, vocab_size = 8, 16
    lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    # Two packed sequences of length 4 each; split across 2 chunks.
    hidden = torch.randn(8, hidden_dim, requires_grad=True)
    labels = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    sequence_ids = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.int32)
    loss_mask = torch.ones(8, dtype=torch.bool)
    advantages = torch.ones(8, dtype=torch.float32)

    with torch.no_grad():
        trainer_lp = compute_logprobs(
            lm_head(hidden),
            labels,
            vocab_parallel_group=None,
            return_entropy=False,
            global_vocab_size=vocab_size,
        )
    # Seq 1: delta = 0 -> geo_mean = 1.000 (in [0.999, 1.002], kept).
    # Seq 2: delta = +0.05 -> geo_mean = 1.051 (outside [0.999, 1.002], masked).
    gen_lp = trainer_lp.clone()
    gen_lp[4:] = trainer_lp[4:] - 0.05

    wrapper = SequenceMaskedChunkedLossWrapper.Config(
        num_chunks=2,
        sequence_ratio_mask_low=0.999,
        sequence_ratio_mask_high=1.002,
        loss_fn=CISPOLoss.Config(global_vocab_size=vocab_size),
    ).build()
    wrapper.set_lm_head(lm_head)

    loss, metrics = wrapper(
        hidden,
        labels,
        global_loss_token_counts=torch.tensor([8], dtype=torch.int64),
        sequence_ids=sequence_ids,
        generator_logprobs=gen_lp,
        temperature=torch.ones(8),
        loss_mask=loss_mask,
        advantages=advantages,
    )
    loss.backward()

    assert hidden.grad is not None
    assert hidden.grad[:4].abs().sum().item() > 0.0
    assert torch.equal(hidden.grad[4:], torch.zeros_like(hidden.grad[4:]))
    assert metrics["loss/sequence_ratio_masked_token_frac"].item() == pytest.approx(0.5)


def test_sequence_masked_wrapper_spans_chunks_and_skips_nonfinite_logprobs() -> None:
    torch.manual_seed(1)
    hidden_dim, vocab_size = 8, 16
    lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
    hidden = torch.randn(6, hidden_dim, requires_grad=True)
    labels = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    sequence_ids = torch.tensor([1, 1, 2, 2, 3, 3], dtype=torch.int32)
    loss_mask = torch.ones(6, dtype=torch.bool)
    advantages = torch.ones(6, dtype=torch.float32)

    with torch.no_grad():
        trainer_lp = compute_logprobs(
            lm_head(hidden),
            labels,
            vocab_parallel_group=None,
            return_entropy=False,
            global_vocab_size=vocab_size,
        )
    # Chunks are tokens [0, 3) and [3, 6), so seq 2 crosses the chunk boundary.
    # Seq 1: delta = -0.005 -> geo_mean = 0.995 (< 0.999, masked).
    # Seq 2: delta = [+0.01 | -0.008] -> each chunk alone is out of band, but the
    #   sequence mean +0.001 -> geo_mean = 1.001 (in [0.999, 1.002], kept).
    # Seq 3: delta = +0.001 on token 4; token 5 has a NaN gen_lp, so it is left out of
    #   the mean and the loss -> kept on token 4.
    gen_lp = trainer_lp.clone()
    gen_lp[:2] = trainer_lp[:2] + 0.005
    gen_lp[2] = trainer_lp[2] - 0.01
    gen_lp[3] = trainer_lp[3] + 0.008
    gen_lp[4] = trainer_lp[4] - 0.001
    gen_lp[5] = float("nan")

    wrapper = SequenceMaskedChunkedLossWrapper.Config(
        num_chunks=2,
        sequence_ratio_mask_low=0.999,
        sequence_ratio_mask_high=1.002,
        loss_fn=CISPOLoss.Config(global_vocab_size=vocab_size),
    ).build()
    wrapper.set_lm_head(lm_head)

    loss, metrics = wrapper(
        hidden,
        labels,
        global_loss_token_counts=torch.tensor([5], dtype=torch.int64),
        sequence_ids=sequence_ids,
        generator_logprobs=gen_lp,
        temperature=torch.ones(6),
        loss_mask=loss_mask,
        advantages=advantages,
    )
    loss.backward()

    assert hidden.grad is not None
    assert torch.equal(hidden.grad[:2], torch.zeros_like(hidden.grad[:2]))
    assert (hidden.grad[2:5].abs().sum(dim=-1) > 0.0).all()
    assert torch.equal(hidden.grad[5:], torch.zeros_like(hidden.grad[5:]))
    assert metrics["loss/sequence_ratio_masked_token_frac"].item() == pytest.approx(
        2.0 / 5.0
    )
