# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""On-policy distillation (https://thinkingmachines.ai/blog/on-policy-distillation/) for
per-token policy-gradient losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchtitan.config import Configurable

# Shape suffixes: T = tokens of the microbatch.


class OnPolicyDistillation(Configurable):
    """Per-token advantages from a frozen teacher p_T:

    A_t <- reward_advantage_coef * A_t + kl_coef * (log p_T(y_t) - sg(log p(y_t)))
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        kl_coef: float
        """Weight of the teacher term."""

        reward_advantage_coef: float
        """Weight of the reward advantage; 0 for pure distillation."""

    def __init__(self, config: Config) -> None:
        self.kl_coef = config.kl_coef
        self.reward_advantage_coef = config.reward_advantage_coef

    def __call__(
        self,
        *,
        advantages: torch.Tensor,
        trainer_logprobs: torch.Tensor,
        teacher_logprobs: torch.Tensor,
        ratio: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Returns [T] advantages and [T] metric values, both 0 off ``loss_mask``.
        ``ratio`` is the loss's p/q for tokens sampled from the generator q, with
        ``|log(p/q)|`` clamped to 10, so the reverse-KL metric is a capped
        importance-weighted estimate."""
        with torch.no_grad():
            # where, not multiply: off-mask tokens may be non-finite.
            log_ratio_T = torch.where(
                loss_mask, trainer_logprobs - teacher_logprobs, 0.0
            )
            advantages_T = torch.where(
                loss_mask,
                self.reward_advantage_coef * advantages - self.kl_coef * log_ratio_T,
                0.0,
            )
        return advantages_T, {
            # Importance-weighted k1 estimate of KL(p || p_T).
            "distillation/reverse_kl/mean": ratio.detach() * log_ratio_T,
            "distillation/advantage/mean": advantages_T,
        }
