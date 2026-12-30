# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from torchtitan.rl.rollout.advantage import LeaveOneOutAdvantageEstimator
from torchtitan.rl.rollout.types import Rollout, RolloutGroup, RolloutStatus


def _make_group(rewards: list[float]) -> RolloutGroup:
    return RolloutGroup(
        group_id=0,
        rollouts=[
            Rollout(
                group_id=0,
                rollout_id=index,
                turns=[],
                status=RolloutStatus.COMPLETED,
                reward=reward,
            )
            for index, reward in enumerate(rewards)
        ],
    )


def test_leave_one_out_advantage_estimator() -> None:
    raw = LeaveOneOutAdvantageEstimator.Config().build()
    assert raw(_make_group([1.0, 0.0, 0.0, 0.0])) == pytest.approx(
        [1.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0]
    )
    assert raw(_make_group([1.0])) == [0.0]

    # With should_std_normalize=True: divides by sample std (+1e-6) of the other G - 1 siblings,
    # skipping trivial distributions (all equal siblings, including G == 2).
    norm = LeaveOneOutAdvantageEstimator.Config(should_std_normalize=True).build()
    norm_adv = norm(_make_group([1.0, 0.0, 0.0, 0.0]))
    assert norm_adv[0] == pytest.approx(1.0)
    expected_zero = (-1.0 / 3.0) / ((1.0 / 3.0) ** 0.5 + 1e-6)
    assert norm_adv[1:] == pytest.approx([expected_zero] * 3, rel=1e-6)
    assert norm(_make_group([1.0, 0.0])) == pytest.approx([1.0, -1.0])
