# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Score centering (https://arxiv.org/abs/2609.20807) for per-token policy-gradient losses."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from torchtitan.config import Configurable

# Floor of each tail mass (the probability outside the top-k): it can round to <= 0 in fp32.
_MIN_TAIL_MASS = 1e-6


class ScoreCentering(Configurable):
    """Cancels the drift that a trainer/generator mismatch adds to the policy gradient.

    The trainer scores tokens under its distribution ``p``; the generator sampled them from a
    slightly different ``q`` (kernels, quantization, MoE routing, stale weights). A loss whose
    gradient at a token is ``-A * w(p_y / q_y) * grad(log p_y)`` then has, at every prefix, the
    expected update ``V * sum_v q_v w_v grad(log p_v) + signal``: the first term carries no
    reward information (it distills ``p`` toward ``q``, scaled by the prefix's expected
    advantage ``V``) and compounds as weight syncs copy ``p`` into the generator. Score
    centering subtracts that term at every position by adding
    ``A * sum_v sg(c_v) * log p_v`` to the token's loss. With an importance weight ``w = r``,
    ``q_v w_v = p_v`` and the term is 0; it comes from the tokens whose weight a loss clips,
    truncates or masks.

    The generator sends only its top-k (the head ``H``). On the tail the generator is assumed
    to be the trainer scaled to the right mass, ``q_v = rho * p_v``, so every tail token has the
    ratio ``1 / rho`` and the weight ``w(1 / rho)``; ``sum_v p_v grad(log p_v) = 0`` then folds
    the tail into the head:

        c_v = q_v * w(p_v / q_v) - alpha * p_v   for v in H,
        rho = (1 - sum_H q) / (1 - sum_H p),    alpha = rho * w(1 / rho)

    A weight that also reads ``p`` (DPPO drops a token once ``sign(A) * (p - q)`` passes a
    threshold) differs across tail tokens. Under the tail model a tail token moves by
    ``(1 - rho) * p_v``, and ``w`` is evaluated at ``p = 0``: no tail token is dropped. That
    is exact while no tail token moves past the threshold. A tail token is outside the
    generator's top-k, so ``p_v <= min_H q / rho``: with k = 32 and the default threshold 0.2,
    a tail token can cross only when ``rho < 0.14`` with ``A > 0``.

    Example (k = 2, w = 1): p = [0.40, 0.30, 0.15, 0.10, 0.05],
    q = [0.50, 0.22, 0.14, 0.09, 0.05] -> rho = 0.28 / 0.30, c = [0.127, -0.060]. Averaged over
    the sampled token, the logit gradient at a constant advantage goes from q - p =
    [0.10, -0.08, -0.01, -0.01, 0] to [0, 0, 0, -0.003, 0.003], the error of the tail model.
    A generator that matches the trainer bitwise gives c = 0.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        num_topk_logprobs: int | None = 32
        """Generator logprobs per generated token when it samples from the full vocabulary: its
        top-k tokens. Costs 8 * k bytes per generated token in transport. k = 32 and k = 128
        matched full-vocabulary centering in every setting of arXiv 2609.20807 (App. A.4).
        None with top-k/top-p sampling, where the head is each token's kept set
        (``SamplingConfig.top_k`` logprobs); the controller checks it against the sampling."""

        def __post_init__(self) -> None:
            if self.num_topk_logprobs is not None and self.num_topk_logprobs < 1:
                raise ValueError(
                    "ScoreCentering.num_topk_logprobs must be None or >= 1, got "
                    f"{self.num_topk_logprobs}"
                )

    def __init__(self, config: Config) -> None:
        del config  # num_topk_logprobs configures the generator, via the controller.

    def __call__(
        self,
        *,
        trainer_head_logprobs: torch.Tensor,
        generator_head_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        loss_mask: torch.Tensor,
        log_token_weight: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
        ],
        has_tail: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Per-token correction with the gradient of ``sum_H sg(c_v) * log p_v`` (its value is
        0) and per-token metric values.

        With top-k/top-p sampling the head is each token's kept set and the tail is empty
        (``has_tail=False``): ``alpha`` = 1, and ``alpha * p`` only adds a multiple of
        ``sum_H p_v * grad(log p_v) = 0``.

        Args:
            trainer_head_logprobs: [T, k] the trainer's logprobs of the head tokens (with
                autograd); over the kept set with top-k/top-p sampling.
            generator_head_logprobs: [T, k] the generator's logprobs of the head tokens; -inf
                pads a head shorter than k (e.g. a kept set), and the padding is outside it.
            advantages: [T] per-token advantages.
            loss_mask: [T] loss tokens with a finite generator logprob.
            log_token_weight: the loss's ``log w(log_ratio, advantages,
                trainer_logprobs, generator_logprobs)``; -inf where w = 0.
            has_tail: False when the head is the whole kept set, so there is no tail to model.

        Returns:
            ([T] correction, the caller adds ``advantages * correction`` to the token loss;
            metrics, each a [T] value the caller averages over loss tokens).
        """
        # Off the loss mask the generator's heads are zero placeholders or NaN, and NaN * 0
        # is NaN, so mask the inputs, not only the coefficients.
        head_mask = loss_mask.unsqueeze(-1) & (generator_head_logprobs != -torch.inf)
        # Off the head the trainer's logprobs may be -inf (kept-set padding).
        trainer_logprobs = torch.where(head_mask, trainer_head_logprobs, 0.0)
        with torch.no_grad():
            generator_logprobs = torch.where(head_mask, generator_head_logprobs, 0.0)
            trainer_probs = torch.where(head_mask, torch.exp(trainer_logprobs), 0.0)
            generator_probs = torch.where(head_mask, torch.exp(generator_logprobs), 0.0)
            trainer_topk_mass = trainer_probs.sum(-1)
            generator_topk_mass = generator_probs.sum(-1)
            # q * w(p / q) in log space: inside a ratio band q * (p / q) is p, exactly and
            # without overflow when q underflows.
            weighted_generator_probs = torch.exp(
                generator_logprobs
                + log_token_weight(
                    trainer_logprobs - generator_logprobs,
                    advantages.unsqueeze(-1),
                    trainer_logprobs,
                    generator_logprobs,
                )
            )
            if has_tail:
                log_rho = torch.log(
                    (1 - generator_topk_mass).clamp_min(_MIN_TAIL_MASS)
                ) - torch.log((1 - trainer_topk_mass).clamp_min(_MIN_TAIL_MASS))
                # A weight that reads p (DPPO) is evaluated at p = 0, where no tail token
                # passes its trust region (see the docstring for when that is exact).
                alpha = torch.exp(
                    log_rho
                    + log_token_weight(
                        -log_rho,
                        advantages,
                        torch.full_like(log_rho, -torch.inf),
                        torch.full_like(log_rho, -torch.inf),
                    )
                )
            else:
                # rho would divide two tail masses that are 0 up to rounding (0 / 0).
                alpha = torch.ones_like(generator_topk_mass)
            coefficients = torch.where(
                head_mask,
                weighted_generator_probs - alpha.unsqueeze(-1) * trainer_probs,
                0.0,
            )
            metrics = {
                # The paper sees > 99.9% generator mass in the top-128 (App. A.4).
                "score_centering/generator_topk_mass/mean": generator_topk_mass,
                "score_centering/trainer_topk_mass/mean": trainer_topk_mass,
                # 0 when the generator matches the trainer, or no weight caps or masks a ratio.
                "score_centering/coefficient_l1/mean": coefficients.abs().sum(-1),
            }
        # log p - sg(log p): the gradient of sum_H c_v * log p_v with a forward value of 0, so
        # loss/mean stays comparable with runs without score centering.
        correction = (
            coefficients * (trainer_logprobs - trainer_logprobs.detach())
        ).sum(-1)
        return correction, metrics
