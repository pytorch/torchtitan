# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-update trainer-proximal policy-gradient surrogates."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from torchtitan.rl.trainer.losses.dapo import DAPOLoss
from torchtitan.rl.trainer.losses.policy_gradient import ScoredTokens


class SingleUpdateProximalLoss(DAPOLoss):
    """Use the current forward's detached scores as the proximal policy.

    Requires one optimizer update per freshly consumed batch. No cached old
    policy, extra scoring forward, or rollout importance correction is used.
    The proximal ratio has value one but retains the numerator's gradient.
    Existing scoring, finite-generator-logprob masks and global token reduction
    are inherited unchanged. Rollout disagreement remains diagnostic only.

    This is not a multi-update PPO loss or an on-policy guarantee: asynchronous
    rollout data can still come from a different policy and execution path.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(DAPOLoss.Config):
        """Opt-in single-update proximal loss; existing DAPO is unchanged."""

    def _proximal_tokens(self, tokens: ScoredTokens) -> ScoredTokens:
        logprob = tokens.trainer_logprobs
        return replace(tokens, ratio=(logprob - logprob.detach()).exp())

    def token_loss(self, tokens: ScoredTokens) -> torch.Tensor:
        return super().token_loss(self._proximal_tokens(tokens))

    def token_metrics(self, tokens: ScoredTokens) -> dict[str, torch.Tensor]:
        proximal = self._proximal_tokens(tokens)
        return {
            "loss/proximal_ratio_mean": proximal.ratio,
            "loss/proximal_ratio_clipped_frac": (
                proximal.ratio - self._clip(proximal.ratio)
            )
            .abs()
            .gt(1e-6)
            .float(),
            "loss/rollout_ratio_outside_bounds_frac": (
                tokens.ratio - self._clip(tokens.ratio)
            )
            .abs()
            .gt(1e-6)
            .float(),
        }


class SingleUpdateProximalTISLoss(SingleUpdateProximalLoss):
    """Single-update proximal surrogate with detached token rollout correction.

    Cap the trainer-old / rollout ratio separately from PPO clipping. The
    current forward supplies trainer-old scores only under the inherited
    one-update-per-batch contract. No extra scoring forward or weighted-loss
    denominator is introduced.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(SingleUpdateProximalLoss.Config):
        """Configure the positive upper cap on detached TIS weights."""

        tis_clip: float = 2.0

        def __post_init__(self) -> None:
            finfo = torch.finfo(torch.float32)
            if not math.isfinite(self.tis_clip) or not (
                finfo.tiny * finfo.eps <= self.tis_clip <= finfo.max
            ):
                raise ValueError("tis_clip must be positive and representable in FP32")

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.tis_clip = config.tis_clip

    def _tis(self, tokens: ScoredTokens) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the detached raw ratio and its capped FP32 weight."""
        log_ratio = (
            tokens.trainer_logprobs.detach().float()
            - tokens.generator_logprobs.detach().float()
        )
        # Use raw scores, not the inherited diagnostic ratio's [-10, 10] floor.
        ratio = log_ratio.exp()
        return ratio, ratio.clamp(max=self.tis_clip)

    def token_loss(self, tokens: ScoredTokens) -> torch.Tensor:
        """Weight the proximal token loss without differentiating the correction."""
        _, weight = self._tis(tokens)
        return super().token_loss(tokens) * weight

    def token_metrics(self, tokens: ScoredTokens) -> dict[str, torch.Tensor]:
        """Report applied weights and clipping alongside proximal diagnostics."""
        ratio, weight = self._tis(tokens)
        return {
            **super().token_metrics(tokens),
            "loss/tis_weight_mean": weight,
            "loss/tis_weight_abs_diff_mean": (weight - 1).abs(),
            "loss/tis_clipped_frac": (ratio > self.tis_clip).float(),
        }
