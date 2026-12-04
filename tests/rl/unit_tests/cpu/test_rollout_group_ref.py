# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A rollout worker keeps each training group it ran (`BaseRolloutWorker.store_group`) and sends
the training batch builder only its metadata (`RolloutGroupMetadata.from_group`); a trainer DP replica leader reads the
rollouts it trains on from that worker by ref (`read_rollout_groups`)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
from monarch.actor import ActorError, this_host
from renderers import PlaceholderRange

from torchtitan.rl.actors.monarch.rollout_worker import RolloutWorkerActor
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import Rollout, RolloutGroup, RolloutStatus, RolloutTurn
from torchtitan.rl.rollout.recorder import RolloutSampleRecorder
from torchtitan.rl.rollout.rollout_group_ref import read_rollout_groups, RolloutGroupRef
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.rollout.types import (
    PromptImage,
    rollout_turn_lengths,
    RolloutGroupMetadata,
    RolloutTurnID,
)


_IMAGE_BYTES = 1 << 20


@dataclass(kw_only=True, slots=True)
class _TurnWithTopkLogprobs(RolloutTurn):
    """A turn with one more per-token array, as score centering adds top-k logprobs."""

    completion_topk_logprobs: np.ndarray


def _group(
    *,
    group_id: int = 3,
    group_size: int = 8,
    with_image: bool = True,
    image_per_rollout: bool = False,
) -> RolloutGroup:
    """A scored group whose rollouts each read the same image file (or with
    `image_per_rollout`, their own file) into their own bytes."""
    rollouts = []
    for rollout_id in range(group_size):
        images = (
            (
                PromptImage(
                    hash_value=f"h{rollout_id}" if image_per_rollout else "h",
                    source_path="a.png",
                    grid_thw=(1, 2, 2),
                    # A copy per rollout, as each env reads the file.
                    data=bytes(bytearray(_IMAGE_BYTES)),
                ),
            )
            if with_image
            else ()
        )
        turn = _TurnWithTopkLogprobs(
            rollout_id=RolloutTurnID(
                group_id=group_id, rollout_id=rollout_id, turn_id=0
            ),
            prompt_prefix_len=0,
            prompt_delta_token_ids=np.arange(4, dtype=np.int32),
            prompt_delta_images=images,
            prompt_delta_image_placeholders=(
                (PlaceholderRange(offset=1, length=1),) if with_image else ()
            ),
            completion_token_ids=np.array([5, 6], dtype=np.int32),
            completion_logprobs=np.array([-0.5, -1.5], dtype=np.float32),
            completion_topk_logprobs=np.zeros((2, 4), dtype=np.float32),
            min_policy_version=1,
            max_policy_version=1,
            prompt_messages=[{"role": "user", "content": "sort: b a"}],
            completion_message={"role": "assistant", "content": "a b"},
            env_messages=[{"role": "tool", "content": "ok"}],
            env_rewards={"format": 1.0},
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
                advantage=float(rollout_id) - 3.5,
                logs={"finish": "stop"},
            )
        )
    return RolloutGroup(
        group_id=group_id,
        rollouts=rollouts,
        metrics=[m.Metric("worker/x", m.Mean(1.0))],
    )


@dataclass(kw_only=True, slots=True)
class _TurnWithTopkAndExperts(RolloutTurn):
    completion_topk_logprobs: np.ndarray
    routed_expert_ids: np.ndarray


def _multiturn_group(*, empty_completion: bool = True) -> RolloutGroup:
    """3 rollouts: one with an image and two turns, one with an empty completion (unless
    `empty_completion` is False: the training batch builder drops such a group), and turns that carry `[N, k]`
    top-k rows (a non-contiguous `[:, 1:]` view, as vLLM returns them) and a
    `uint8 [rows, 48, 8]` field, as router replay would."""
    rollouts = []
    for rollout_id in range(3):
        turns = []
        for turn_id in range(2 if rollout_id == 0 else 1):
            num_completion = 0 if rollout_id == 1 and empty_completion else 3 + turn_id
            topk = np.arange(num_completion * 5, dtype=np.float32).reshape(-1, 5)[:, 1:]
            with_image = rollout_id == 0 and turn_id == 0
            turns.append(
                _TurnWithTopkAndExperts(
                    rollout_id=RolloutTurnID(
                        group_id=9, rollout_id=rollout_id, turn_id=turn_id
                    ),
                    # Turn 1 continues turn 0's 4 prompt and 3 completion tokens.
                    prompt_prefix_len=7 * turn_id,
                    prompt_delta_token_ids=np.arange(4 + turn_id, dtype=np.int32),
                    prompt_delta_images=(
                        (
                            PromptImage(
                                hash_value="img",
                                source_path="a.png",
                                grid_thw=(1, 2, 2),
                                data=bytes(range(256)) * 3,
                            ),
                        )
                        if with_image
                        else ()
                    ),
                    prompt_delta_image_placeholders=(
                        (PlaceholderRange(offset=1, length=1),) if with_image else ()
                    ),
                    completion_token_ids=np.arange(num_completion, dtype=np.int32) + 10,
                    completion_logprobs=np.full(num_completion, -0.5, dtype=np.float32),
                    completion_topk_logprobs=topk,
                    routed_expert_ids=np.full(
                        (num_completion + 3, 48, 8), rollout_id, dtype=np.uint8
                    ),
                    min_policy_version=1,
                    max_policy_version=1,
                )
            )
        rollouts.append(
            Rollout(
                group_id=9,
                rollout_id=rollout_id,
                status=RolloutStatus.COMPLETED,
                turns=turns,
                reward=float(rollout_id),
                advantage=float(rollout_id) - 1.0,
            )
        )
    return RolloutGroup(group_id=9, rollouts=rollouts)


def _assert_rollouts_equal(actual: list[Rollout], expected: list[Rollout]) -> None:
    """Every field of every rollout and turn equal, arrays and image file bytes included."""
    assert len(actual) == len(expected)
    for rollout, expected_rollout in zip(actual, expected, strict=True):
        assert replace(rollout, turns=[]) == replace(expected_rollout, turns=[])
        for turn, expected_turn in zip(
            rollout.turns, expected_rollout.turns, strict=True
        ):
            assert type(turn) is type(expected_turn)
            for turn_field in fields(turn):
                value = getattr(turn, turn_field.name)
                expected_value = getattr(expected_turn, turn_field.name)
                if isinstance(value, np.ndarray):
                    assert value.dtype == expected_value.dtype
                    np.testing.assert_array_equal(value, expected_value)
                else:
                    # By repr: `m.Metric` compares by identity, and deserialized turns hold copies.
                    assert repr(value) == repr(expected_value)
            # `PromptImage.data` is in neither its equality nor its repr.
            assert [image.data for image in turn.prompt_delta_images] == [
                image.data for image in expected_turn.prompt_delta_images
            ]


class _StoringWorker(BaseRolloutWorker):
    """A `BaseRolloutWorker` that only stores groups: no rubric, renderer or recorder."""

    def __init__(self, *, rank: int) -> None:
        self.start_storing_groups(rank)

    async def run_group(self, **kwargs) -> RolloutGroup:
        raise NotImplementedError


class LocalRolloutWorker:
    """A rollout worker in this process (`worker`), standing in for the worker's actor handle
    at `rank` in the `rollout_workers` a leader reads from: it answers `get_rollouts.call_one`
    as the actor does."""

    def __init__(self, *, rank: int = 0) -> None:
        self.worker = _StoringWorker(rank=rank)
        self.get_rollouts = SimpleNamespace(call_one=self._get_rollouts)
        # The `groups` of each `get_rollouts` call.
        self.get_calls: list[list[tuple[int, tuple[int, ...]]]] = []

    async def _get_rollouts(
        self, *, groups: list[tuple[int, tuple[int, ...]]]
    ) -> list[RolloutGroup]:
        self.get_calls.append(groups)
        return self.worker.get_rollouts(groups)

    def store_group(self, group: RolloutGroup) -> RolloutGroupRef:
        """Store training group `group` in the worker; returns its ref."""
        _, ref = self.worker.store_group(group, is_validation=False)
        return ref


def test_metadata_keeps_each_turns_class_with_every_array_cut_to_zero_rows() -> None:
    group = _multiturn_group()

    rollout_group_metadata = RolloutGroupMetadata.from_group(group)

    assert rollout_group_metadata.turn_lengths == tuple(
        rollout_turn_lengths(rollout) for rollout in group.rollouts
    )
    metadata_turn = rollout_group_metadata.group.rollouts[0].turns[0]
    assert isinstance(metadata_turn, _TurnWithTopkAndExperts)
    assert metadata_turn.completion_topk_logprobs.shape == (0, 4)
    assert metadata_turn.routed_expert_ids.shape == (0, 48, 8)
    assert metadata_turn.prompt_delta_images[0].data == b""
    # The group itself keeps its arrays and image files.
    assert group.rollouts[0].turns[0].completion_topk_logprobs.shape == (3, 4)
    assert group.rollouts[0].turns[0].prompt_delta_images[0].data != b""


def test_a_leader_reads_only_its_rollouts_from_the_worker_that_keeps_them() -> None:
    worker = LocalRolloutWorker()
    group = _group(group_size=3)

    ref = worker.store_group(group)
    [read] = asyncio.run(
        read_rollout_groups([ref.select({0, 2})], rollout_workers=[worker])
    )

    assert ref == RolloutGroupRef(worker_rank=0, group_id=3, rollout_ids=(0, 1, 2))
    assert worker.get_calls == [[(3, (0, 2))]]
    assert read.group_id == 3 and read.metrics == []
    _assert_rollouts_equal(read.rollouts, [group.rollouts[0], group.rollouts[2]])
    worker.worker.release_groups([3, 77])  # 77 is on another worker
    with pytest.raises(KeyError):
        worker.worker.get_rollouts([(3, (0,))])


def test_a_leader_makes_one_call_per_worker_and_gets_the_groups_in_ref_order() -> None:
    workers = [LocalRolloutWorker(rank=0), LocalRolloutWorker(rank=1)]
    groups = [
        _group(group_id=group_id, group_size=2, with_image=False)
        for group_id in range(4)
    ]
    # Groups 0 and 2 on worker 1, groups 1 and 3 on worker 0.
    refs = [
        workers[1 - group_id % 2].store_group(group)
        for group_id, group in enumerate(groups)
    ]

    read = asyncio.run(read_rollout_groups(refs, rollout_workers=workers))

    assert [group.group_id for group in read] == [0, 1, 2, 3]
    assert workers[0].get_calls == [[(1, (0, 1)), (3, (0, 1))]]
    assert workers[1].get_calls == [[(0, (0, 1)), (2, (0, 1))]]


@dataclass(frozen=True)
class _FixedGroupWorkerConfig:
    """Stands in for a `BaseRolloutWorker.Config`: its worker's group `group_id` is
    `_group(group_id=group_id, group_size=group_size)`."""

    rdma_min_image_bytes: int | None = None

    def build(self) -> _FixedGroupWorker:
        return _FixedGroupWorker()


class _FixedGroupWorker(BaseRolloutWorker):
    def __init__(self) -> None:
        # No rubric or advantage estimator: this worker never scores.
        self._recorder_config = RolloutSampleRecorder.Config()

    async def setup_async(self, *, dump_dir: str, worker_rank: int, **kwargs) -> None:
        self.start_storing_groups(worker_rank)
        self.start_recorder(dump_dir=dump_dir, worker_rank=worker_rank)

    async def run_group(
        self, *, group_id: int, group_size: int, **kwargs
    ) -> RolloutGroup:
        return _group(group_id=group_id, group_size=group_size)


def test_a_leader_thread_reads_a_training_groups_rollouts_from_its_worker_actor(
    tmp_path,
) -> None:
    """The rollout worker actors keep each training group they ran and return a ref carrying the
    worker's rank; a leader's prefetch thread fetches the rollouts it names from its own event
    loop, after which the controller releases the groups."""

    async def run() -> None:
        mesh = this_host().spawn_procs(per_host={"cpus": 2})
        try:
            workers = mesh.spawn(
                "rollout_worker",
                RolloutWorkerActor,
                worker_config=_FixedGroupWorkerConfig(),
                num_threads=1,
                structured_logger_init_fn=None,
            )
            by_rank = [workers.slice(cpus=rank) for rank in range(2)]
            await asyncio.gather(
                *(
                    worker.setup_async.call_one(
                        tokenizer_config=None,
                        renderer_config=None,
                        hf_assets_path="",
                        dump_dir=str(tmp_path),
                        worker_rank=worker_rank,
                    )
                    for worker_rank, worker in enumerate(by_rank)
                )
            )
            kwargs = dict(
                generate_fn=None, release_session_fn=None, sample=None, sampling=None
            )
            results = [
                await worker.run_group.call_one(
                    group_id=group_id, group_size=3, is_validation=False, **kwargs
                )
                for worker, group_id in zip(by_rank, (3, 4), strict=True)
            ]
            _, validation_ref = await by_rank[0].run_group.call_one(
                group_id=5, group_size=3, is_validation=True, **kwargs
            )
            refs = [ref.select({0, 2}) for _, ref in results]

            # As a leader's prefetch thread does: its own event loop.
            groups = await asyncio.to_thread(
                asyncio.run,
                read_rollout_groups(refs, rollout_workers=by_rank),
            )

            for (rollout_group_metadata, _), group_id in zip(results, (3, 4)):
                assert rollout_group_metadata.group.group_id == group_id
                assert rollout_group_metadata.group.metrics  # the rollout metrics
            assert validation_ref is None
            for group, group_id in zip(groups, (3, 4), strict=True):
                expected = _group(group_id=group_id, group_size=3)
                _assert_rollouts_equal(
                    group.rollouts, [expected.rollouts[0], expected.rollouts[2]]
                )
            await workers.release_groups.call([3, 4])
            with pytest.raises(ActorError, match="KeyError"):
                await by_rank[0].get_rollouts.call_one(groups=[(3, (0,))])
        finally:
            await mesh.stop()

    asyncio.run(run())
