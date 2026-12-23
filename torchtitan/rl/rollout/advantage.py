# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Advantage estimator: a post-scoring step run by the ``Rollouter``.

After a group is scored, this turns the group's rewards into per-rollout advantages
(in group order) that the trainer/loss consumes directly.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from torchtitan.config import Configurable
from torchtitan.rl.rollout.types import RolloutGroup


class AdvantageEstimator(Configurable):
    """Group-relative advantage estimator: ``A_i = (r_i - mean(r)) / denom``.

    ``denom = std(r) + eps`` when ``should_std_normalize`` (standard GRPO), else
    ``1.0`` (Dr.GRPO mean-baseline).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        should_std_normalize: bool = False
        """Divide the centered advantage by the group reward std (+eps) — standard GRPO.
        False (default) = mean-baseline only (Dr.GRPO)."""

    def __init__(self, config: Config) -> None:
        self.should_std_normalize: bool = config.should_std_normalize

    def __call__(self, group: RolloutGroup) -> list[float]:
        """Return per-rollout advantages, in group order."""
        rewards = [rollout.reward for rollout in group.rollouts]
        group_mean = sum(rewards) / len(rewards)
        denom = (
            (statistics.pstdev(rewards) + 1e-6) if self.should_std_normalize else 1.0
        )
        return [(reward - group_mean) / denom for reward in rewards]


class LeaveOneOutAdvantageEstimator(Configurable):
    """Leave-one-out advantage estimator (RLOO / MLPerf v6.1 GRPO).

    Matches NeMo-RL ``calculate_baseline_and_std_per_prompt`` +
    ``GRPOAdvantageEstimator`` with ``use_leave_one_out_baseline=True``:
    - ``G < 2``: returns ``[0.0]`` (no sibling baseline).
    - ``should_std_normalize=False``: ``A_i = r_i - mean_{j != i}(r_j)``.
    - ``should_std_normalize=True``: also divides by ``stdev_{j != i}(r_j) + 1e-6``
      (sample std, Bessel ``correction=1``) except when all ``G - 1`` siblings are
      equal (trivial distribution, including ``G == 2``).

    Example, rewards ``[1, 0, 0, 0]``:
        should_std_normalize=False -> [1.0, -1/3, -1/3, -1/3]
        should_std_normalize=True  -> [1.0, -0.577, -0.577, -0.577]
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        should_std_normalize: bool = False
        """Divide by the sample std (+1e-6) of the other ``G - 1`` siblings when non-trivial."""

    def __init__(self, config: Config) -> None:
        self.should_std_normalize: bool = config.should_std_normalize

    def __call__(self, group: RolloutGroup) -> list[float]:
        """Return per-rollout leave-one-out advantages, in group order."""
        rewards = [rollout.reward for rollout in group.rollouts]
        if len(rewards) < 2:
            return [0.0] * len(rewards)
        advantages: list[float] = []
        for index, reward in enumerate(rewards):
            other_rewards = rewards[:index] + rewards[index + 1 :]
            advantage = reward - statistics.fmean(other_rewards)
            # Skip division on trivial sibling distributions (all equal, incl. G == 2),
            # matching NeMo-RL `is_trivial_distribution = (comparison_min == comparison_max)`.
            if self.should_std_normalize and min(other_rewards) != max(other_rewards):
                advantage /= statistics.stdev(other_rewards) + 1e-6
            advantages.append(advantage)
        return advantages
