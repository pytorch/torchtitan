# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace

import pytest
import torch

from torchtitan.components.loss import compute_logprobs, compute_topk_logprobs
from torchtitan.rl.trainer.losses import (
    CISPOLoss,
    DAPOLoss,
    DPPOLoss,
    GRPOLoss,
    IcePopLoss,
    ScoreCentering,
)
from torchtitan.rl.trainer.losses.policy_gradient import MAX_LOG_RATIO, ScoredTokens

_LOSS_CONFIGS = {
    "dapo": DAPOLoss.Config(ratio_clip_low=0.2, ratio_clip_high=0.28),
    "grpo": GRPOLoss.Config(clip_eps=0.1),
    "cispo": CISPOLoss.Config(max_ratio=1.2),
    "icepop": IcePopLoss.Config(ratio_mask_low=0.8, ratio_mask_high=1.25),
    # A tight trust region, so the drift tests see dropped tokens.
    "dppo": DPPOLoss.Config(divergence_threshold=0.15, max_ratio=1.5),
}


def _with_score_centering(config, num_topk_logprobs):
    return replace(
        config,
        score_centering=ScoreCentering.Config(num_topk_logprobs=num_topk_logprobs),
    )


@pytest.mark.parametrize("name", list(_LOSS_CONFIGS))
def test_log_token_weight_matches_token_loss_gradient(name) -> None:
    """The weight score centering centers is the one the surrogate's gradient puts on the
    token's score: d token_loss / d log p = -A * w, including the clip bounds and the
    clamp of |log p / q| to MAX_LOG_RATIO."""
    loss = _LOSS_CONFIGS[name].build()
    torch.manual_seed(0)
    extremes = torch.tensor([-12.0, -MAX_LOG_RATIO, MAX_LOG_RATIO, 12.0])
    base_log_ratio = torch.cat([torch.linspace(-0.6, 0.6, 997), extremes])
    base_generator = torch.full_like(base_log_ratio, -3.0)
    base_trainer = base_generator + base_log_ratio
    # FP32 pair whose log_ratio rounds below log(0.8) while exp(log_ratio) == 0.8.
    bound_trainer = torch.tensor([0.6336, 0.6336]).log()
    bound_generator = torch.tensor([0.792, 0.792]).log()
    generator_logprobs = torch.cat([base_generator, bound_generator])
    trainer_logprobs = torch.cat([base_trainer, bound_trainer]).requires_grad_(True)
    log_ratio = (trainer_logprobs - generator_logprobs).detach()
    advantages = torch.cat(
        [
            torch.randn(base_log_ratio.shape[0] - 4),
            # Keep the PPO clip inactive so only the log-ratio clamp stops the gradient.
            -extremes.sign(),
            torch.tensor([1.0, -1.0]),
        ]
    )
    tokens = ScoredTokens(
        trainer_logprobs=trainer_logprobs,
        generator_logprobs=generator_logprobs,
        ratio=torch.exp(
            (trainer_logprobs - generator_logprobs).clamp(-MAX_LOG_RATIO, MAX_LOG_RATIO)
        ),
        advantages=advantages,
    )

    loss.token_loss(tokens).sum().backward()

    weight = torch.exp(loss.log_token_weight(log_ratio, advantages, trainer_logprobs))
    torch.testing.assert_close(trainer_logprobs.grad, -advantages * weight)
    # The clip, cap or band binds on some tokens and not on others.
    ratio = torch.exp(log_ratio)
    assert (weight != ratio).any() and (weight == ratio).any()


def _expected_logit_gradient(
    loss, logits_row, generator_logprobs, advantage, topk_ids, num_padding_entries=0
):
    """``sum_y q_y * d loss(y) / d logits`` at one position: the expected update. The head rows
    get ``num_padding_entries`` padding entries (id 0, logprob -inf) after the top-k."""
    vocab_size = logits_row.shape[0]
    logits = logits_row.expand(vocab_size, vocab_size).clone().requires_grad_(True)
    labels = torch.arange(vocab_size)
    topk_logprobs = torch.cat(
        [generator_logprobs[topk_ids], torch.full((num_padding_entries,), -torch.inf)]
    )
    topk_ids = torch.cat(
        [topk_ids, torch.zeros(num_padding_entries, dtype=topk_ids.dtype)]
    )
    num_topk = topk_ids.shape[0]
    total, _ = loss(
        logits,
        labels,
        None,
        generator_logprobs=generator_logprobs,
        temperature=torch.full((vocab_size,), 0.7),
        advantages=torch.full((vocab_size,), advantage),
        loss_mask=torch.ones(vocab_size, dtype=torch.bool),
        generator_topk_token_ids=topk_ids.expand(vocab_size, num_topk),
        generator_topk_logprobs=topk_logprobs.expand(vocab_size, num_topk),
    )
    total.backward()
    return (generator_logprobs.exp()[:, None] * logits.grad).sum(0)


@pytest.mark.parametrize("name", list(_LOSS_CONFIGS))
@pytest.mark.parametrize("advantage", [1.0, -1.0])
def test_score_centering_cancels_drift_with_the_full_vocab(name, advantage) -> None:
    """At a constant advantage the reward carries no signal, so the expected update must be
    zero; the generator's mismatch makes it nonzero without score centering."""
    torch.manual_seed(0)
    vocab_size = 16
    logits_row = torch.randn(vocab_size)
    # A large mismatch, so both clip bounds bind somewhere.
    generator_logprobs = torch.log_softmax(
        (logits_row + torch.randn(vocab_size)) / 0.7, dim=-1
    )
    topk_ids = torch.arange(vocab_size)
    base = _LOSS_CONFIGS[name]

    drift = _expected_logit_gradient(
        base.build(), logits_row, generator_logprobs, advantage, topk_ids
    )
    centered = _expected_logit_gradient(
        _with_score_centering(base, vocab_size).build(),
        logits_row,
        generator_logprobs,
        advantage,
        topk_ids,
    )

    assert drift.abs().max() > 1e-2
    torch.testing.assert_close(centered, torch.zeros_like(centered), atol=1e-6, rtol=0)


def _expected_kept_set_gradient(
    loss, logits_row, kept_ids, generator_kept_logprobs, advantage
):
    """``sum_{y in S} q_S(y) * d loss(y) / d logits`` at one position whose kept set is S,
    padded with two columns as the generator pads it."""
    num_kept = kept_ids.shape[0]
    logits = logits_row.expand(num_kept, -1).clone().requires_grad_(True)

    def padded_rows(values, fill_value):
        row = torch.cat([values, values.new_full((2,), fill_value)])
        return row.expand(num_kept, -1)

    total, _ = loss(
        logits,
        kept_ids,
        None,
        generator_logprobs=generator_kept_logprobs,
        temperature=torch.full((num_kept,), 0.7),
        advantages=torch.full((num_kept,), advantage),
        loss_mask=torch.ones(num_kept, dtype=torch.bool),
        generator_kept_token_ids=padded_rows(kept_ids, 0),
        generator_kept_logprobs=padded_rows(generator_kept_logprobs, -torch.inf),
    )
    total.backward()
    return (generator_kept_logprobs.exp()[:, None] * logits.grad).sum(0)


@pytest.mark.parametrize(
    "config",
    [
        DAPOLoss.Config(),
        GRPOLoss.Config(),
        IcePopLoss.Config(ratio_mask_low=0.8, ratio_mask_high=1.2),
    ],
    ids=["dapo", "grpo", "icepop"],
)
@pytest.mark.parametrize("advantage", [1.0, -1.0])
def test_score_centering_cancels_drift_at_ratio_bounds(config, advantage) -> None:
    # Both helpers use temperature 0.7. The resulting FP32 ratios are 1.2 and 0.8.
    logits = 0.7 * torch.tensor([0.6, 0.4]).log()
    generator = torch.tensor([0.5, 0.5]).log()
    ids = torch.arange(2)
    full = _expected_logit_gradient(
        _with_score_centering(config, 2).build(), logits, generator, advantage, ids
    )
    kept = _expected_kept_set_gradient(
        _with_score_centering(config, None).build(), logits, ids, generator, advantage
    )
    for gradient in (full, kept):
        torch.testing.assert_close(
            gradient, torch.zeros_like(gradient), atol=1e-6, rtol=0
        )


@pytest.mark.parametrize("name", list(_LOSS_CONFIGS))
@pytest.mark.parametrize("advantage", [1.0, -1.0])
def test_score_centering_cancels_drift_over_the_kept_set(name, advantage) -> None:
    """With top-k/top-p sampling the loss replays the kept set S: the trainer renormalizes over
    S, and S is score centering's head with no tail. At a constant advantage the expected
    update over y ~ q_S must then be zero; the mismatch makes it nonzero without centering."""
    torch.manual_seed(3)
    vocab_size, num_kept = 16, 6
    logits_row = torch.randn(vocab_size)
    kept_ids = torch.randperm(vocab_size)[:num_kept]
    # Small and large mismatches over the kept set, so some ratios stay inside each loss's
    # band and both bounds bind somewhere (IcePop masks every token outside its band).
    mismatch = torch.randn(num_kept) * torch.tensor([0.05, 0.1, 0.15, 1.0, 2.0, 3.0])
    generator_kept_logprobs = torch.log_softmax(
        (logits_row[kept_ids] + mismatch) / 0.7, dim=-1
    )
    base = _LOSS_CONFIGS[name]

    drift = _expected_kept_set_gradient(
        base.build(), logits_row, kept_ids, generator_kept_logprobs, advantage
    )
    centered = _expected_kept_set_gradient(
        _with_score_centering(base, num_kept).build(),
        logits_row,
        kept_ids,
        generator_kept_logprobs,
        advantage,
    )

    assert drift.abs().max() > 1e-2
    # Replay trains only the kept tokens' logits.
    outside = torch.ones(vocab_size, dtype=torch.bool)
    outside[kept_ids] = False
    assert (drift[outside] == 0).all()
    torch.testing.assert_close(centered, torch.zeros_like(centered), atol=1e-6, rtol=0)


@pytest.mark.parametrize("name", list(_LOSS_CONFIGS))
@pytest.mark.parametrize("tail_scale", [0.5, 0.95, 1.6])
@pytest.mark.parametrize("num_padding_entries", [0, 3])
def test_score_centering_tail_model_is_exact_for_a_proportional_tail(
    name, tail_scale, num_padding_entries
) -> None:
    """With only the top-k, cancellation is exact when the generator's tail is the trainer's
    scaled by rho, whether the tail's ratio 1 / rho is inside the clip band (0.95) or not.
    For DPPO the tail masses differ by more than its threshold at tail scale 0.5, but no
    single tail token moves that far. Padding entries (logprob -inf, as in a Verifiers head a
    tie shortened) are outside the head: token 0, which they name, stays a tail token."""
    torch.manual_seed(1)
    vocab_size, num_topk = 64, 16
    logits_row = torch.randn(vocab_size) * 0.5
    trainer_probs = torch.softmax(logits_row / 0.7, dim=-1)
    head = torch.argsort(trainer_probs, descending=True)[:num_topk]
    tail = torch.ones(vocab_size, dtype=torch.bool)
    tail[head] = False
    generator_probs = torch.empty(vocab_size)
    generator_probs[tail] = tail_scale * trainer_probs[tail]
    head_mass = 1 - generator_probs[tail].sum()
    head_weights = torch.rand(num_topk) + 0.5
    generator_probs[head] = head_mass * head_weights / head_weights.sum()
    base = _LOSS_CONFIGS[name]

    centered = _expected_logit_gradient(
        _with_score_centering(base, num_topk + num_padding_entries).build(),
        logits_row,
        generator_probs.log(),
        1.0,
        head,
        num_padding_entries,
    )

    torch.testing.assert_close(centered, torch.zeros_like(centered), atol=1e-6, rtol=0)


@pytest.mark.parametrize("name", list(_LOSS_CONFIGS))
def test_score_centering_is_a_bitwise_noop_when_the_generator_matches(name) -> None:
    """A generator whose top-k logprobs equal the trainer's bitwise gives coefficients of 0,
    so the loss and gradient are bitwise those without score centering (batch-invariant
    mode relies on this)."""
    torch.manual_seed(2)
    num_tokens, vocab_size, num_topk = 32, 64, 8
    logits = (torch.randn(num_tokens, vocab_size) * 2).to(torch.bfloat16)
    labels = torch.randint(0, vocab_size, (num_tokens,))
    temperature = torch.full((num_tokens,), 0.7)
    trainer_logprobs = torch.log_softmax(logits.float() / 0.7, dim=-1)
    topk_ids = trainer_logprobs.topk(num_topk, dim=-1).indices.to(torch.int32)
    kwargs = dict(
        generator_logprobs=trainer_logprobs.gather(-1, labels[:, None])[:, 0],
        temperature=temperature,
        advantages=torch.randn(num_tokens),
        loss_mask=torch.rand(num_tokens) > 0.2,
    )
    topk_kwargs = dict(
        generator_topk_token_ids=topk_ids,
        generator_topk_logprobs=compute_topk_logprobs(
            logits,
            topk_ids,
            labels=labels,
            label_logprobs=compute_logprobs(
                logits, labels, vocab_parallel_group=None, temperature=temperature
            ),
            vocab_parallel_group=None,
            global_vocab_size=None,
            temperature=temperature,
        ),
    )
    base = _LOSS_CONFIGS[name]

    results = []
    for loss, extra in (
        (base.build(), {}),
        (_with_score_centering(base, num_topk).build(), topk_kwargs),
    ):
        x = logits.clone().requires_grad_(True)
        value, metrics = loss(x, labels, torch.tensor(num_tokens), **kwargs, **extra)
        value.backward()
        results.append((value.detach(), x.grad, metrics))

    (loss_off, grad_off, _), (loss_on, grad_on, metrics_on) = results
    assert torch.equal(loss_off, loss_on)
    assert torch.equal(grad_off, grad_on)
    assert metrics_on["score_centering/coefficient_l1/mean"] == 0
