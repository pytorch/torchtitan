# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A rollout worker keeps each training group it ran (`RolloutGroupStore`) and sends the batcher
only its metadata (`RolloutGroupMetadata.from_group`); a trainer DP replica leader reads the
rollouts it trains on from that worker by ref (`read_rollout_groups`)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from monarch.actor import ActorError, this_host

from torchtitan.rl.actors.monarch.rollout_worker import RolloutWorkerActor
from torchtitan.rl.rollout.recorder import RolloutSampleRecorder
from torchtitan.rl.rollout.rollout_group_store import (
    read_rollout_groups,
    RolloutGroupStore,
    WorkerRolloutGroupRef,
)
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.rollout.types import (
    rollout_turn_lengths,
    RolloutGroup,
    RolloutGroupMetadata,
)
from torchtitan.rl.transport.rdma_rollout_group import RDMARolloutGroupRef
from torchtitan.rl.transport.torch_transport_rdma import RDMAByteBuffers

from tests.rl.unit_tests.cpu.transport.test_rdma_rollout_group import (
    _assert_rollouts_equal,
    _group,
    _multiturn_group,
    _TurnWithTopkAndExperts,
)
from tests.rl.unit_tests.cpu.transport.test_torch_transport_rdma import loopback_buffers


class LocalRolloutWorker:
    """A rollout worker's `RolloutGroupStore` in this process, standing in for the worker's actor
    handle at `rank` in the `rollout_workers` a leader reads from: it answers
    `get_rollouts.call_one` as the actor does."""

    def __init__(
        self,
        *,
        rank: int = 0,
        rdma_byte_buffers: RDMAByteBuffers | None = None,
        rdma_min_group_bytes: int | None = None,
    ) -> None:
        self.store = RolloutGroupStore(
            worker_rank=rank,
            rdma_byte_buffers=rdma_byte_buffers,
            rdma_min_group_bytes=rdma_min_group_bytes,
        )
        self.get_rollouts = SimpleNamespace(call_one=self._get_rollouts)
        # The `groups` of each `get_rollouts` call.
        self.get_calls: list[list[tuple[int, tuple[int, ...]]]] = []

    async def _get_rollouts(
        self, *, groups: list[tuple[int, tuple[int, ...]]]
    ) -> list[RolloutGroup]:
        self.get_calls.append(groups)
        return [
            self.store.get(group_id, rollout_ids) for group_id, rollout_ids in groups
        ]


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

    _, ref = worker.store.keep(group)
    [read] = asyncio.run(
        read_rollout_groups(
            [ref.select({0, 2})], rollout_workers=[worker], rdma_byte_buffers=None
        )
    )

    assert ref == WorkerRolloutGroupRef(
        worker_rank=0, group_id=3, rollout_ids=(0, 1, 2)
    )
    assert worker.get_calls == [[(3, (0, 2))]]
    assert read.group_id == 3 and read.metrics == []
    _assert_rollouts_equal(read.rollouts, [group.rollouts[0], group.rollouts[2]])
    worker.store.release([3, 77])  # 77 is on another worker
    with pytest.raises(KeyError):
        worker.store.get(3, (0,))


def test_large_groups_stay_in_registered_memory_and_small_ones_as_objects() -> None:
    """With `rdma_min_group_bytes`, a group at least that large is serialized into a registered
    buffer (an `RDMARolloutGroupRef`) and the others stay as they are; one call reads both
    kinds, in ref order."""
    owner, reader = loopback_buffers()
    worker = LocalRolloutWorker(rdma_byte_buffers=owner, rdma_min_group_bytes=1 << 20)
    # 2 rollouts with a 1 MiB image file, and 1 rollout without.
    large = _group(group_id=3, group_size=2)
    small = _group(group_id=4, group_size=1, with_image=False)

    _, large_ref = worker.store.keep(large)
    _, small_ref = worker.store.keep(small)
    groups = asyncio.run(
        read_rollout_groups(
            [small_ref, large_ref], rollout_workers=[worker], rdma_byte_buffers=reader
        )
    )

    assert isinstance(large_ref, RDMARolloutGroupRef)
    assert isinstance(small_ref, WorkerRolloutGroupRef)
    assert [group.group_id for group in groups] == [4, 3]
    _assert_rollouts_equal(groups[0].rollouts, small.rollouts)
    _assert_rollouts_equal(groups[1].rollouts, large.rollouts)
    assert worker.get_calls == [[(4, (0,))]]

    worker.store.release([3, 4])
    assert owner.pool.free_bytes == owner.pool.registered_bytes
    with pytest.raises(KeyError):
        worker.store.get(4, (0,))


def test_a_leader_makes_one_call_per_worker_and_gets_the_groups_in_ref_order() -> None:
    workers = [LocalRolloutWorker(rank=0), LocalRolloutWorker(rank=1)]
    groups = [
        _group(group_id=group_id, group_size=2, with_image=False)
        for group_id in range(4)
    ]
    # Groups 0 and 2 on worker 1, groups 1 and 3 on worker 0.
    refs = [
        workers[1 - group_id % 2].store.keep(group)[1]
        for group_id, group in enumerate(groups)
    ]

    read = asyncio.run(
        read_rollout_groups(refs, rollout_workers=workers, rdma_byte_buffers=None)
    )

    assert [group.group_id for group in read] == [0, 1, 2, 3]
    assert workers[0].get_calls == [[(1, (0, 1)), (3, (0, 1))]]
    assert workers[1].get_calls == [[(0, (0, 1)), (2, (0, 1))]]


@dataclass(frozen=True)
class _FixedGroupWorkerConfig:
    """Stands in for a `BaseRolloutWorker.Config`: its worker's group `group_id` is
    `_group(group_id=group_id, group_size=group_size)`."""

    rdma_min_image_bytes: int | None = None
    rdma_min_group_bytes: int | None = None

    def build(self) -> _FixedGroupWorker:
        return _FixedGroupWorker()


class _FixedGroupWorker(BaseRolloutWorker):
    def __init__(self) -> None:
        # No rubric or advantage estimator: this worker never scores.
        self._recorder_config = RolloutSampleRecorder.Config()
        self._rdma_min_group_bytes = None
        self._rdma_byte_buffers = None

    async def setup_async(self, *, dump_dir: str, worker_rank: int, **kwargs) -> None:
        self.start_group_store(worker_rank)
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
                worker_kwargs={},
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
                read_rollout_groups(
                    refs, rollout_workers=by_rank, rdma_byte_buffers=None
                ),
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
