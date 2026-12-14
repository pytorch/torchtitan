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
    """Adds a frozen teacher's per-token reverse KL to the reward advantage:

        A_t = reward_advantage_coef * A_reward_t
              + kl_coef * (log p_T(y_t) - sg(log p_S(y_t)))

    with no discounting across tokens. ``kl_coef=1, reward_advantage_coef=0`` is pure
    on-policy distillation.

    Example (kl_coef=1, reward_advantage_coef=0):

        log p_S:      [-0.1, -2.0]
        log p_T:      [-0.1, -0.5]
        advantages:   [ 0.0,  1.5]   # raise the token the teacher prefers
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        kl_coef: float
        """Weight of the per-token teacher advantage ``log p_T - log p_S``."""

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
        loss_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """[T] advantages (0 off ``loss_mask``) and [T] metric values the caller
        averages over loss tokens."""
        with torch.no_grad():
            # where, not multiply: off-mask tokens may be non-finite.
            reverse_kl_T = torch.where(
                loss_mask, trainer_logprobs - teacher_logprobs, 0.0
            )
            advantages_T = torch.where(
                loss_mask,
                self.reward_advantage_coef * advantages - self.kl_coef * reverse_kl_T,
                0.0,
            )
        return advantages_T, {
            # k1 Monte-Carlo estimate of the per-token KL(p_S || p_T).
            "distill/reverse_kl_mean": reverse_kl_T,
            "distill/advantage_mean": advantages_T,
        }
