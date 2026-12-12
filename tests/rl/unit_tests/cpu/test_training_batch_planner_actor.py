# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TrainingBatchPlannerActor, in its own process, returns the same plans as an in-process
TrainingBatchPlanner."""

import asyncio
import dataclasses

import numpy as np
import torch
from monarch.actor import this_host
from torchtitan.rl.actors.monarch.training_batch_planner import (
    TrainingBatchPlannerActor,
)
from torchtitan.rl.rollout.training_sample_builder import (
    TrainingSampleGroup,
    TrainingSampleSpec,
)
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)

from torchtitan.rl.trainer.training_batch_planner import TrainingBatchPlanner

from tests.rl.unit_tests.cpu.test_rollout_worker_training_samples import (
    LocalRolloutWorker,
)

_TRAINING_BATCH_PLANNER_KWARGS = dict(
    num_tokens_per_microbatch_per_dp_rank=256,
    max_context_length=16,
    num_prompts_per_train_step=2,
    dp_degree=2,
    per_sample_pad_multiple=1,
    num_mtp_layers=0,
)


def _group(group_id: int, rewards: list[float]) -> RolloutGroup:
    rollouts = [
        Rollout(
            group_id=group_id,
            rollout_id=rollout_id,
            turns=[
                RolloutTurn(
                    rollout_id=RolloutTurnID(
                        group_id=group_id, rollout_id=rollout_id, turn_id=0
                    ),
                    prompt_prefix_len=0,
                    prompt_delta_token_ids=np.array([1, 2, 3], dtype=np.int32),
                    completion_token_ids=np.array([4 + rollout_id, 5], dtype=np.int32),
                    completion_logprobs=np.array([-0.5, -0.25], dtype=np.float32),
                    min_policy_version=0,
                    max_policy_version=0,
                )
            ],
            status=RolloutStatus.COMPLETED,
            reward=reward,
            advantage=reward - sum(rewards) / len(rewards),
        )
        for rollout_id, reward in enumerate(rewards)
    ]
    return RolloutGroup(group_id=group_id, rollouts=rollouts)


def _specs(groups: list[RolloutGroup]) -> list[TrainingSampleGroup[TrainingSampleSpec]]:
    """The specs of `groups`' training samples, which a rollout worker keeps."""
    worker = LocalRolloutWorker()
    return [worker.store_training_samples(group) for group in groups]


def test_training_batch_planner_actor_returns_the_in_process_plan(tmp_path) -> None:
    # Plan A after group 2, plan B after group 4. Group 1 has zero reward spread, so the
    # rollout worker builds no sample of it: it rides along but isn't trainable.
    groups = _specs(
        [
            _group(0, [0.0, 1.0]),
            _group(1, [1.0, 1.0]),
            _group(2, [1.0, 0.0]),
            _group(3, [0.0, 1.0]),
            _group(4, [1.0, 0.0]),
        ]
    )

    training_batch_planner = TrainingBatchPlanner.Config().build(
        **_TRAINING_BATCH_PLANNER_KWARGS
    )
    expected = [
        training_batch_planner.add_group(training_sample_group=group)
        for group in groups
    ]

    async def run() -> list:
        mesh = this_host().spawn_procs(per_host={"cpus": 1})
        try:
            actor = mesh.spawn(
                "training_batch_planner",
                TrainingBatchPlannerActor,
                TrainingBatchPlanner.Config(),
                **_TRAINING_BATCH_PLANNER_KWARGS,
                output_dir=str(tmp_path),
                enable_structured_logging=False,
            )
            return [
                await actor.add_group.call_one(training_sample_group=group)
                for group in groups
            ]
        finally:
            await mesh.stop()

    results = asyncio.run(run())

    assert [(batch is None, trainable) for batch, trainable in results] == [
        (True, True),
        (True, False),
        (False, True),
        (True, True),
        (False, True),
    ]
    assert [results[2][0].group_ids, results[4][0].group_ids] == [[0, 1, 2], [3, 4]]

    def comparable(batch) -> dict:
        # assert_close can't compare metric objects; every other field must match exactly.
        return dataclasses.asdict(dataclasses.replace(batch, metrics=[]))

    for (batch, _), (expected_batch, _) in zip(results, expected, strict=True):
        if expected_batch is not None:
            torch.testing.assert_close(
                comparable(batch), comparable(expected_batch), rtol=0, atol=0
            )
