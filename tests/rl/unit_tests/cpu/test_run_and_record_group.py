# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `BaseRolloutWorker.run_and_record_group`."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import Rollout, RolloutGroup, RolloutStatus, RolloutTurn
from torchtitan.rl.rollout.metrics import compute_rollout_metrics
from torchtitan.rl.rollout.recorder import RolloutSampleRecorder
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.rollout.training_sample_builder import TrainingSampleBuilder
from torchtitan.rl.rollout.types import RolloutTurnID


def _group(
    group_id: int = 3, *, num_completion_tokens: tuple[int, ...] = (2,) * 4
) -> RolloutGroup:
    """A scored group with messages and a reward breakdown, which the metrics and records read."""
    rollouts = []
    for rollout_id, num_tokens in enumerate(num_completion_tokens):
        turn = RolloutTurn(
            rollout_id=RolloutTurnID(
                group_id=group_id, rollout_id=rollout_id, turn_id=0
            ),
            prompt_prefix_len=0,
            prompt_delta_token_ids=np.arange(4, dtype=np.int32),
            completion_token_ids=np.arange(num_tokens, dtype=np.int32),
            completion_logprobs=np.full(num_tokens, -0.5, dtype=np.float32),
            min_policy_version=1,
            max_policy_version=1,
            prompt_messages=[{"role": "user", "content": "sort: b a"}],
            completion_message={"role": "assistant", "content": "a b"},
            metrics=[m.Metric("generator/queue_time_ms", m.Mean(2.0))],
        )
        rollouts.append(
            Rollout(
                group_id=group_id,
                rollout_id=rollout_id,
                status=RolloutStatus.COMPLETED,
                turns=[turn],
                reward=float(rollout_id),
                reward_breakdown={"correct": float(rollout_id)},
                advantage=float(rollout_id) - 1.5,
            )
        )
    return RolloutGroup(
        group_id=group_id,
        rollouts=rollouts,
        metrics=[m.Metric("worker/x", m.Mean(1.0))],
    )


class _FixedGroupWorker(BaseRolloutWorker):
    """Returns the groups it was given, in order, as if it had run them."""

    def __init__(self, groups: list[RolloutGroup]) -> None:
        super().__init__(
            SimpleNamespace(
                rubric=SimpleNamespace(build=lambda: None),
                advantage=SimpleNamespace(build=lambda: None),
                recorder=RolloutSampleRecorder.Config(),
                training_sample_builder=TrainingSampleBuilder.Config(),
                rdma_min_tensor_bytes=None,
            )
        )
        self._groups = iter(groups)

    async def run_group(self, **kwargs) -> RolloutGroup:
        return next(self._groups)


def _run_and_record(worker: _FixedGroupWorker, *, is_validation: bool) -> RolloutGroup:
    return asyncio.run(
        worker.run_and_record_group(
            generate_fn=None,
            release_session_fn=None,
            sample=None,
            group_id=3,
            group_size=4,
            sampling=None,
            is_validation=is_validation,
        )
    )


@pytest.mark.parametrize("is_validation", [False, True])
def test_worker_adds_the_rollout_metrics_and_records_the_group(
    tmp_path, is_validation: bool
) -> None:
    group = _group()
    prefix = "validation" if is_validation else "rollout"
    expected_metrics = m.MetricsProcessor._aggregate_metrics(
        group.metrics + compute_rollout_metrics(prefix=prefix, rollouts=group.rollouts)
    )
    worker = _FixedGroupWorker([group])
    worker.start_recorder(dump_dir=str(tmp_path), worker_rank=5)

    returned = _run_and_record(worker, is_validation=is_validation)
    asyncio.run(worker.close())

    assert returned is group
    assert m.MetricsProcessor._aggregate_metrics(group.metrics) == expected_metrics
    assert f"{prefix}_reward/component/correct/mean" in expected_metrics
    # The default filter keeps the highest and lowest reward of the group.
    records = [
        json.loads(line)
        for line in (tmp_path / "rollout_samples.rank_5.jsonl").read_text().splitlines()
    ]
    assert sorted(record["rollout_id"] for record in records) == [0, 3]
    assert all(record["is_validation"] is is_validation for record in records)
    assert records[0]["turns"][0]["prompt_messages"][0]["content"] == "sort: b a"


def test_validation_metrics_merged_over_groups_equal_the_whole_batch(tmp_path) -> None:
    """Validation used to compute its metrics over every rollout at once; the workers now
    compute them per group, and logging merges them."""
    groups = [
        _group(-1, num_completion_tokens=(1, 3, 5, 7)),
        _group(-2, num_completion_tokens=(2, 2, 9, 4)),
    ]
    whole_batch = m.MetricsProcessor._aggregate_metrics(
        compute_rollout_metrics(
            prefix="validation",
            rollouts=[rollout for group in groups for rollout in group.rollouts],
        )
    )
    for group in groups:
        group.metrics.clear()
    worker = _FixedGroupWorker(groups)
    worker.start_recorder(dump_dir=str(tmp_path), worker_rank=0)
    for _ in groups:
        _run_and_record(worker, is_validation=True)
    asyncio.run(worker.close())

    per_group = m.MetricsProcessor._aggregate_metrics(
        [metric for group in groups for metric in group.metrics]
    )

    assert per_group.keys() == whole_batch.keys()
    for key, value in whole_batch.items():
        assert per_group[key] == pytest.approx(value, rel=1e-12), key
