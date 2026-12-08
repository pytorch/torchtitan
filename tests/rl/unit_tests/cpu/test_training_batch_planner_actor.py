# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TrainingBatchPlannerActor, in its own process, returns the same plans as an in-process
TrainingBatchPlanner, and serves the training samples it keeps to a trainer DP replica leader
until the controller releases them."""

import asyncio
import dataclasses

import numpy as np
import pytest
import torch
from monarch.actor import ActorError, this_host
from torchtitan.rl.actors.monarch.training_batch_planner import (
    TrainingBatchPlannerActor,
)
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)

from torchtitan.rl.trainer.training_batch_planner import TrainingBatchPlanner
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import RDMAObject

from tests.rl.unit_tests.cpu.test_training_batch_planner import _assert_samples_equal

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


def test_training_batch_planner_actor_returns_the_in_process_plan(tmp_path) -> None:
    # Plan A after group 2, plan B after group 4. Group 1 has zero reward spread, so the
    # planner builds no sample of it: it rides along but isn't trainable.
    groups = [
        _group(0, [0.0, 1.0]),
        _group(1, [1.0, 1.0]),
        _group(2, [1.0, 0.0]),
        _group(3, [0.0, 1.0]),
        _group(4, [1.0, 0.0]),
    ]

    training_batch_planner = TrainingBatchPlanner.Config(
        rdma_min_tensor_bytes=None
    ).build(**_TRAINING_BATCH_PLANNER_KWARGS)
    expected = [
        training_batch_planner.add_group(rollout_group=group) for group in groups
    ]

    async def run() -> list:
        mesh = this_host().spawn_procs(per_host={"cpus": 1})
        try:
            actor = mesh.spawn(
                "training_batch_planner",
                TrainingBatchPlannerActor,
                TrainingBatchPlanner.Config(rdma_min_tensor_bytes=None),
                **_TRAINING_BATCH_PLANNER_KWARGS,
                output_dir=str(tmp_path),
                enable_structured_logging=False,
            )
            return [
                await actor.add_group.call_one(rollout_group=group) for group in groups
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


# 16 bytes: a sample's int64 token ids (40 B) and float32 logprobs (20 B) go out of band.
@pytest.mark.parametrize(
    "rdma_min_tensor_bytes",
    [None, 16],
    ids=["by_value", "rdma"],
)
def test_a_leader_thread_reads_the_samples_the_planner_actor_keeps(
    tmp_path, monkeypatch, rdma_min_tensor_bytes: int | None
) -> None:
    """The planner actor keeps each trainable group's training samples. A leader's background
    thread takes the plan's samples from its own event loop, in the order asked, with RDMA in
    one read from the planner's process over real NIXL; once served, they are gone."""
    # This process reads with fresh transports, closed afterwards.
    monkeypatch.setattr(rdma_object, "_owner", None)
    monkeypatch.setattr(rdma_object, "_reader", None)
    groups = [_group(0, [0.0, 1.0]), _group(1, [1.0, 0.0])]
    builder = TrainingSampleBuilder.Config().build(num_mtp_layers=0)
    samples_by_id = {
        sample.rollout_id: sample
        for group in groups
        for sample in builder.build_from_group(rollout_group=group).training_samples
    }

    async def run() -> None:
        mesh = this_host().spawn_procs(per_host={"cpus": 1})
        try:
            actor = mesh.spawn(
                "training_batch_planner",
                TrainingBatchPlannerActor,
                TrainingBatchPlanner.Config(
                    rdma_min_tensor_bytes=rdma_min_tensor_bytes
                ),
                **_TRAINING_BATCH_PLANNER_KWARGS,
                output_dir=str(tmp_path),
                enable_structured_logging=False,
            )
            for group in groups:
                plan, _ = await actor.add_group.call_one(rollout_group=group)
            sample_ids = [
                spec.rollout_id
                for microbatch_group in plan.microbatch_groups
                for row in microbatch_group
                for specs in row
                for spec in specs
            ][::-1]

            async def read() -> list:
                reply = await actor.get_training_samples.call_one(sample_ids=sample_ids)
                assert isinstance(reply, RDMAObject) == (
                    rdma_min_tensor_bytes is not None
                )
                if isinstance(reply, RDMAObject):
                    return await reply.read()
                return reply

            # As a leader's background thread does: its own event loop.
            samples = await asyncio.to_thread(asyncio.run, read())

            assert sorted(sample_ids, key=RolloutTurnID.to_string) == sorted(
                samples_by_id, key=RolloutTurnID.to_string
            )
            _assert_samples_equal(
                samples, [samples_by_id[sample_id] for sample_id in sample_ids]
            )
            await actor.release_groups.call_one(plan.trainable_group_ids)
            with pytest.raises(ActorError, match="KeyError"):
                await actor.get_training_samples.call_one(sample_ids=sample_ids[:1])
        finally:
            await mesh.stop()

    try:
        asyncio.run(run())
    finally:
        if rdma_object._reader is not None:
            rdma_object._reader[0].close()
