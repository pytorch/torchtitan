# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from torchtitan.rl.rollout.data import IterableRolloutDataLoader, RLDataset
from torchtitan.rl.rollout.rollouter import Rollouter
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)


class _ValidationConfig:
    def __init__(self, values: tuple[int, ...]) -> None:
        self.values = values
        self.num_builds = 0

    def build(self):
        self.num_builds += 1
        return iter(self.values)


def _rollouter(validation_dataset: _ValidationConfig) -> Rollouter:
    rollouter = Rollouter.__new__(Rollouter)
    rollouter._config = SimpleNamespace(validation_dataset=validation_dataset)
    return rollouter


def test_validation_steps_bound_iterable_source() -> None:
    config = _ValidationConfig((1, 2, 3))
    rollouter = _rollouter(config)

    assert rollouter.get_validation_samples(2) == [1, 2]
    assert rollouter.get_validation_samples(5) == [1, 2, 3]
    assert config.num_builds == 2


def test_validation_minus_one_consumes_one_finite_pass() -> None:
    rollouter = _rollouter(_ValidationConfig((1, 2, 3)))

    assert rollouter.get_validation_samples(-1) == [1, 2, 3]


class _CountingDataset(RLDataset):
    """Stateful iterable dataset yielding 0, 1, 2, ..."""

    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        pass

    def __init__(self, config: Config) -> None:
        del config
        self.position = 0

    def __iter__(self):
        return self

    def __next__(self):
        value = self.position
        self.position += 1
        return value

    def state_dict(self):
        return {"position": self.position}

    def load_state_dict(self, state_dict):
        self.position = state_dict["position"]


def _training_rollouter() -> Rollouter:
    rollouter = Rollouter.__new__(Rollouter)
    rollouter._training_dataloader = IterableRolloutDataLoader.Config(
        dataset=_CountingDataset.Config()
    ).build()
    rollouter._finalized_groups = {}
    rollouter._restored_group_ids = set()
    return rollouter


def _group(group_id: int) -> RolloutGroup:
    """A one-turn group whose token ids, logprobs, reward and policy versions all depend on
    `group_id`, so groups are distinguishable by content."""
    turn = RolloutTurn(
        rollout_id=RolloutTurnID(group_id=group_id, rollout_id=0, turn_id=0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=np.array([group_id, 7], dtype=np.int32),
        completion_token_ids=np.array([group_id + 100, 8], dtype=np.int32),
        completion_logprobs=np.array([-0.5 * group_id, -0.25], dtype=np.float32),
        min_policy_version=group_id,
        max_policy_version=group_id + 1,
    )
    rollout = Rollout(
        group_id=group_id,
        rollout_id=0,
        status=RolloutStatus.COMPLETED,
        reward=float(group_id),
        turns=[turn],
    )
    return RolloutGroup(group_id=group_id, rollouts=[rollout])


def _trajectory(group: RolloutGroup | None) -> tuple:
    """The trained-on contents of a group, as comparable values."""
    assert group is not None
    return group.group_id, [
        (
            rollout.rollout_id,
            rollout.status,
            rollout.reward,
            [
                (
                    turn.rollout_id,
                    turn.prompt_delta_token_ids.tolist(),
                    turn.completion_token_ids.tolist(),
                    turn.completion_logprobs.tolist(),
                    turn.min_policy_version,
                    turn.max_policy_version,
                )
                for turn in rollout.turns
            ],
        )
        for rollout in group.rollouts
    ]


def test_scored_groups_survive_restarts_until_committed() -> None:
    """Ids 0..3 yielded; 0..2 scored; 0 trained; checkpoint 1. After restart 1, id 1 is replayed
    and its group returned, then checkpoint 2 is taken before 2 and 3 are replayed. After
    restart 2, groups 1 and 2 come back with their original trajectories, 3 comes back as a
    prompt to generate, and no group is returned twice."""
    rollouter = _training_rollouter()
    assert [rollouter.get_training_sample()[0] for _ in range(4)] == [0, 1, 2, 3]
    for group_id in (0, 1, 2):
        rollouter.record_finalized_group(_group(group_id))
    rollouter.commit_training_sample_ids([0])
    first_checkpoint = rollouter.state_dict()
    assert sorted(first_checkpoint["finalized_groups"]) == [1, 2]

    # Restart 1: only id 1 is replayed before checkpoint 2.
    restarted = _training_rollouter()
    restarted.load_state_dict(first_checkpoint)
    assert restarted.get_training_sample()[0] == 1
    assert _trajectory(restarted.pop_restored_group(1)) == _trajectory(_group(1))
    assert restarted.pop_restored_group(1) is None  # returned at most once
    # Group 1 is in the pipeline and group 2 not yet returned; both are uncommitted.
    second_checkpoint = restarted.state_dict()
    assert sorted(second_checkpoint["finalized_groups"]) == [1, 2]

    # Restart 2: every uncommitted id is replayed again, in order.
    restarted = _training_rollouter()
    restarted.load_state_dict(second_checkpoint)
    assert [restarted.get_training_sample()[0] for _ in range(4)] == [1, 2, 3, 4]
    for group_id in (1, 2):
        assert _trajectory(restarted.pop_restored_group(group_id)) == _trajectory(
            _group(group_id)
        )
        assert restarted.pop_restored_group(group_id) is None
    assert restarted.pop_restored_group(3) is None

    restarted.commit_training_sample_ids([1])
    assert sorted(restarted.state_dict()["finalized_groups"]) == [2]
    restarted.commit_training_sample_ids([2])
    assert restarted.state_dict()["finalized_groups"] == {}


def test_load_rejects_dataloader_only_state() -> None:
    dataloader_only_state = _training_rollouter()._training_dataloader.state_dict()

    with pytest.raises(ValueError, match="unsupported rollouter state"):
        _training_rollouter().load_state_dict(dataloader_only_state)
