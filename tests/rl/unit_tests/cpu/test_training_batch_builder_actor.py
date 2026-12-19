# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TrainingBatchBuilderActor, in its own process, returns the same batches as an in-process TrainingBatchBuilder."""

import asyncio
import dataclasses
import os

import numpy as np
import pytest
import torch
from monarch.actor import Actor, ActorError, endpoint, this_host
from torchtitan.rl.actors.monarch.provisioning import spawn_cpu_procs
from torchtitan.rl.actors.monarch.training_batch_builder import (
    TrainingBatchBuilderActor,
)
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)

from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder
from torchtitan.rl.transport.rdma_microbatch import _TensorRef

_TRAINING_BATCH_BUILDER_KWARGS = dict(
    num_tokens_per_microbatch_per_dp_rank=256,
    max_context_length=16,
    num_prompts_per_train_step=2,
    dp_degree=2,
    pad_id=0,
    temperature=1.0,
    num_topk_logprobs=0,
    replays_kept_sets=False,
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


def test_training_batch_builder_actor_returns_the_in_process_batch(tmp_path) -> None:
    # Batch A after group 2, batch B after group 4. Group 1 has zero reward spread, so the
    # builder drops it: it rides along but isn't trainable.
    groups = [
        _group(0, [0.0, 1.0]),
        _group(1, [1.0, 1.0]),
        _group(2, [1.0, 0.0]),
        _group(3, [0.0, 1.0]),
        _group(4, [1.0, 0.0]),
    ]

    training_batch_builder = TrainingBatchBuilder.Config(
        rdma_min_tensor_bytes=None
    ).build(**_TRAINING_BATCH_BUILDER_KWARGS)
    expected = [
        training_batch_builder.add_group(rollout_group=group) for group in groups
    ]

    async def run() -> tuple[list, list, list]:
        mesh = this_host().spawn_procs(per_host={"cpus": 1})
        try:
            spawn_kwargs = dict(
                **_TRAINING_BATCH_BUILDER_KWARGS,
                output_dir=str(tmp_path),
                enable_structured_logging=False,
            )
            actor = mesh.spawn(
                "training_batch_builder",
                TrainingBatchBuilderActor,
                TrainingBatchBuilder.Config(),
                **spawn_kwargs,
            )
            by_value = mesh.spawn(
                "training_batch_builder_by_value",
                TrainingBatchBuilderActor,
                TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None),
                **spawn_kwargs,
            )
            results = [
                await actor.add_group.call_one(rollout_group=group) for group in groups
            ]
            by_value_results = [
                await by_value.add_group.call_one(rollout_group=group)
                for group in groups
            ]
            # Release A once: B, still held, must read back exactly, as a trainer rank reads it.
            await actor.maybe_release_oldest_batch.call_one()
            microbatch_groups_b = [
                [
                    [await rdma_microbatch.read() for rdma_microbatch in row]
                    for row in group
                ]
                for group in results[4][0].microbatch_groups
            ]
            # A builder error surfaces at call_one.
            bad_prefix = _group(5, [0.0, 1.0])
            bad_prefix.rollouts[0].turns[0].prompt_prefix_len = 99
            with pytest.raises(ActorError, match="reuses 99 tokens"):
                await actor.add_group.call_one(rollout_group=bad_prefix)
            return results, by_value_results, microbatch_groups_b
        finally:
            await mesh.stop()

    results, by_value_results, microbatch_groups_b = asyncio.run(run())

    assert [(batch is None, trainable) for batch, trainable in results] == [
        (True, True),
        (True, False),
        (False, True),
        (True, True),
        (False, True),
    ]
    batch_b = results[4][0]
    assert [results[2][0].group_ids, batch_b.group_ids] == [[0, 1, 2], [3, 4]]
    # int64 fields (2 KiB) cross processes by ref; the token counts go by value.
    assert isinstance(batch_b.microbatch_groups[0][0][0].fields["input"], _TensorRef)
    assert isinstance(
        batch_b.microbatch_groups[0][0][0].fields["loss_token_counts"], torch.Tensor
    )

    def comparable(batch) -> dict:
        # assert_close can't compare metric objects; every other field must match exactly.
        return dataclasses.asdict(dataclasses.replace(batch, metrics=[]))

    torch.testing.assert_close(
        comparable(dataclasses.replace(batch_b, microbatch_groups=microbatch_groups_b)),
        comparable(expected[4][0]),
        rtol=0,
        atol=0,
    )
    # With rdma_min_tensor_bytes=None, the batches come back by value and match the in-process ones.
    assert [batch is None for batch, _ in by_value_results] == [
        batch is None for batch, _ in expected
    ]
    for (batch, _), (expected_batch, _) in zip(by_value_results, expected, strict=True):
        if expected_batch is not None:
            torch.testing.assert_close(
                comparable(batch), comparable(expected_batch), rtol=0, atol=0
            )


class _TorchThreadsProbeActor(Actor):
    @endpoint
    async def get_num_threads(self) -> tuple[str | None, int]:
        return os.environ.get("OMP_NUM_THREADS"), torch.get_num_threads()


def test_spawn_cpu_procs_caps_torch_num_threads(monkeypatch) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    async def probe(mesh) -> tuple[str | None, int]:
        try:
            actor = mesh.spawn("threads_probe", _TorchThreadsProbeActor)
            return await actor.get_num_threads.call_one()
        finally:
            await mesh.stop()

    _, default_threads = asyncio.run(
        probe(this_host().spawn_procs(per_host={"cpus": 1}))
    )
    if default_threads == 1:
        pytest.skip("host defaults to 1 torch thread; cap is unobservable")

    assert asyncio.run(probe(spawn_cpu_procs(1))) == ("1", 1)
