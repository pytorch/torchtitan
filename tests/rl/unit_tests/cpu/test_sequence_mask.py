# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn as nn

from torchtitan.rl.trainer.losses.cispo import CISPOLoss
from torchtitan.rl.trainer.losses.policy_gradient import compute_logprobs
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
    assert metrics["loss/seq_ratio_masked_token_frac"].item() == pytest.approx(0.5)


def test_sequence_masked_wrapper_respects_boundary_and_nonfinite_logprobs() -> None:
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
    # Seq 1: delta = -0.005 -> geo_mean = 0.995 (< 0.999, masked).
    # Seq 2: delta = +0.001 -> geo_mean = 1.001 (in [0.999, 1.002], kept).
    # Seq 3: delta = +0.001 with non-finite label token excluded via NaN gen_lp -> kept on valid token.
    gen_lp = trainer_lp.clone()
    gen_lp[:2] = trainer_lp[:2] + 0.005
    gen_lp[2:4] = trainer_lp[2:4] - 0.001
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
    assert hidden.grad[2:5].abs().sum().item() > 0.0
    assert torch.equal(hidden.grad[5:], torch.zeros_like(hidden.grad[5:]))
    assert metrics["loss/seq_ratio_masked_token_frac"].item() == pytest.approx(
        2.0 / 5.0
    )


def test_microbatch_sequence_ids_separate_shared_prefix_siblings() -> None:
    """Shared-prefix siblings restart at p_base > 0 and must get distinct sequence IDs."""
    from torchtitan.rl.trainer.training_batch_builder import TrainingMicrobatch

    positions = torch.tensor([0, 1, 2, 3, 2, 3, 0, 1], dtype=torch.int64)
    n = positions.numel()
    mb = TrainingMicrobatch(
        input=torch.zeros(n, dtype=torch.int64),
        labels=torch.zeros(n, dtype=torch.int64),
        positions=positions,
        padding_mask=torch.zeros(n, dtype=torch.bool),
        loss_token_counts=torch.tensor([n], dtype=torch.int64),
        routing_token_counts=torch.tensor([n], dtype=torch.int64),
        generator_logprobs=torch.zeros(n, dtype=torch.float32),
        temperature=torch.ones(n, dtype=torch.float32),
        loss_mask=torch.ones(n, dtype=torch.bool),
        advantages=torch.ones(n, dtype=torch.float32),
        include_sequence_ids=True,
    )
    seq_ids = mb.as_input_dict()["loss_kwargs"]["sequence_ids"]
    assert seq_ids.tolist() == [1, 1, 1, 1, 2, 2, 3, 3]
