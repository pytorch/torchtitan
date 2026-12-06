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
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from monarch.actor import ActorError, this_host

from torchtitan.rl.actors.monarch.rollout_worker import RolloutWorkerActor
from torchtitan.rl.rollout.recorder import RolloutSampleRecorder
from torchtitan.rl.rollout.rollout_group_ref import (
    read_rollout_groups,
    WorkerRolloutGroupRef,
)
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.rollout.types import (
    rollout_turn_lengths,
    RolloutGroup,
    RolloutGroupMetadata,
)
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import RDMAError
from torchtitan.rl.transport.rdma_rollout_group import RDMARolloutGroupRef

from tests.rl.unit_tests.cpu.transport.rdma_loopback import (
    requires_nixl,
    use_loopback_rdma,
)

from tests.rl.unit_tests.cpu.transport.test_rdma_rollout_group import (
    assert_rollouts_equal,
    make_group,
    make_multiturn_group,
    TurnWithTopkAndExperts,
)


class _StoringWorker(BaseRolloutWorker):
    """A `BaseRolloutWorker` that only stores groups: no rubric, renderer or recorder."""

    def __init__(self, *, rank: int, rdma_min_group_bytes: int | None) -> None:
        self._rdma_min_group_bytes = rdma_min_group_bytes
        self.start_storing_groups(rank)

    async def run_group(self, **kwargs) -> RolloutGroup:
        raise NotImplementedError


class LocalRolloutWorker:
    """A rollout worker in this process (`worker`), standing in for the worker's actor handle
    at `rank` in the `rollout_workers` a leader reads from: it answers `get_rollouts.call_one`
    as the actor does."""

    def __init__(
        self,
        *,
        rank: int = 0,
        rdma_min_group_bytes: int | None = None,
    ) -> None:
        self.worker = _StoringWorker(
            rank=rank, rdma_min_group_bytes=rdma_min_group_bytes
        )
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
    group = make_multiturn_group()

    rollout_group_metadata = RolloutGroupMetadata.from_group(group)

    assert rollout_group_metadata.turn_lengths == tuple(
        rollout_turn_lengths(rollout) for rollout in group.rollouts
    )
    metadata_turn = rollout_group_metadata.group.rollouts[0].turns[0]
    assert isinstance(metadata_turn, TurnWithTopkAndExperts)
    assert metadata_turn.completion_topk_logprobs.shape == (0, 4)
    assert metadata_turn.routed_expert_ids.shape == (0, 48, 8)
    assert metadata_turn.prompt_delta_images[0].data == b""
    # The group itself keeps its arrays and image files.
    assert group.rollouts[0].turns[0].completion_topk_logprobs.shape == (3, 4)
    assert group.rollouts[0].turns[0].prompt_delta_images[0].data != b""


def test_a_leader_reads_only_its_rollouts_from_the_worker_that_keeps_them() -> None:
    worker = LocalRolloutWorker()
    group = make_group(group_size=3)

    ref = worker.store_group(group)
    [read] = asyncio.run(
        read_rollout_groups([ref.select({0, 2})], rollout_workers=[worker])
    )

    assert ref == WorkerRolloutGroupRef(
        worker_rank=0, group_id=3, rollout_ids=(0, 1, 2)
    )
    assert worker.get_calls == [[(3, (0, 2))]]
    assert read.group_id == 3 and read.metrics == []
    assert_rollouts_equal(read.rollouts, [group.rollouts[0], group.rollouts[2]])
    asyncio.run(worker.worker.release_groups([3, 77]))  # 77 is on another worker
    with pytest.raises(KeyError):
        worker.worker.get_rollouts([(3, (0,))])


def test_large_groups_stay_as_rdma_objects_and_small_ones_as_python_objects(
    monkeypatch,
) -> None:
    """With `rdma_min_group_bytes`, a group at least that large is kept as RDMA objects (an
    `RDMARolloutGroupRef`) and the others stay as they are; one call reads both kinds, in ref
    order, and the release returns the objects' registrations to the pool."""
    transport = use_loopback_rdma(monkeypatch)
    worker = LocalRolloutWorker(rdma_min_group_bytes=1 << 20)
    # 2 rollouts with a 1 MiB image file, and 1 rollout without.
    large = make_group(group_id=3, group_size=2)
    small = make_group(group_id=4, group_size=1, with_image=False)

    large_metadata, large_ref = worker.worker.store_group(large, is_validation=False)
    small_metadata, small_ref = worker.worker.store_group(small, is_validation=False)
    groups = asyncio.run(
        read_rollout_groups([small_ref, large_ref], rollout_workers=[worker])
    )

    assert isinstance(large_ref, RDMARolloutGroupRef)
    assert isinstance(small_ref, WorkerRolloutGroupRef)
    # 2 rollouts and 1 image file registered, nothing for the small group.
    assert len(large_ref.rdma_objects()) == 3
    # The metadata for the training batch builder carries the time registering the group as objects took.
    assert [metric.key for metric in large_metadata.group.metrics] == [
        "worker/x",
        "timing/rollout_worker/register_group",
    ]
    assert [metric.key for metric in small_metadata.group.metrics] == ["worker/x"]
    assert [group.group_id for group in groups] == [4, 3]
    assert_rollouts_equal(groups[0].rollouts, small.rollouts)
    assert_rollouts_equal(groups[1].rollouts, large.rollouts)
    assert worker.get_calls == [[(4, (0,))]]

    num_registrations = len(transport.registered)
    asyncio.run(worker.worker.release_groups([3, 4]))
    with pytest.raises(KeyError):
        worker.worker.get_rollouts([(4, (0,))])
    # The same group again reuses the released registrations.
    worker.store_group(large)
    assert len(transport.registered) == num_registrations


def test_a_leader_makes_one_call_per_worker_and_gets_the_groups_in_ref_order() -> None:
    workers = [LocalRolloutWorker(rank=0), LocalRolloutWorker(rank=1)]
    groups = [
        make_group(group_id=group_id, group_size=2, with_image=False)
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
    `make_group(group_id=group_id, group_size=group_size)`."""

    rdma_min_group_bytes: int | None = None

    def build(self) -> _FixedGroupWorker:
        return _FixedGroupWorker(self)


class _FixedGroupWorker(BaseRolloutWorker):
    def __init__(self, config: _FixedGroupWorkerConfig) -> None:
        # No rubric or advantage estimator: this worker never scores.
        self._recorder_config = RolloutSampleRecorder.Config()
        self._rdma_min_group_bytes = config.rdma_min_group_bytes

    async def setup_async(self, *, dump_dir: str, worker_rank: int, **kwargs) -> None:
        self.start_storing_groups(worker_rank)
        self.start_recorder(dump_dir=dump_dir, worker_rank=worker_rank)

    async def run_group(
        self, *, group_id: int, group_size: int, **kwargs
    ) -> RolloutGroup:
        return make_group(group_id=group_id, group_size=group_size)


def test_a_worker_that_cannot_own_rdma_objects_fails_at_setup(monkeypatch) -> None:
    """With `rdma_min_group_bytes` set, `start_storing_groups` registers this process's first
    pool chunk, so a host without the backend fails at setup instead of dropping its large
    groups (`store_group`) while the run trains on the small ones."""

    def unavailable(backend: str, **kwargs):
        raise RuntimeError(f"{backend} is not installed")

    monkeypatch.setattr(rdma_object, "_owner", None)
    monkeypatch.setattr(rdma_object, "new_transport", unavailable)

    _FixedGroupWorker(_FixedGroupWorkerConfig()).start_storing_groups(worker_rank=0)
    assert rdma_object._owner is None
    with pytest.raises(RDMAError, match="nixl is not installed"):
        _FixedGroupWorker(
            _FixedGroupWorkerConfig(rdma_min_group_bytes=1)
        ).start_storing_groups(worker_rank=0)


@pytest.mark.parametrize(
    "rdma_min_group_bytes", [None, pytest.param(1, marks=requires_nixl)]
)
def test_a_leader_thread_reads_a_training_groups_rollouts_from_its_worker_actor(
    tmp_path, monkeypatch, rdma_min_group_bytes
) -> None:
    """The rollout worker actors keep each training group they ran and return a ref; a leader's
    prefetch thread fetches the rollouts it names from its own event loop (with
    `rdma_min_group_bytes`, reads them by RDMA over the real "nixl" torch transport backend),
    after which the controller releases the groups."""

    async def run() -> None:
        mesh = this_host().spawn_procs(per_host={"cpus": 2})
        try:
            workers = mesh.spawn(
                "rollout_worker",
                RolloutWorkerActor,
                worker_config=_FixedGroupWorkerConfig(
                    rdma_min_group_bytes=rdma_min_group_bytes
                ),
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
                asyncio.run, read_rollout_groups(refs, rollout_workers=by_rank)
            )

            for (rollout_group_metadata, _), group_id in zip(results, (3, 4)):
                assert rollout_group_metadata.group.group_id == group_id
                assert rollout_group_metadata.group.metrics  # the rollout metrics
            assert validation_ref is None
            ref_class = (
                WorkerRolloutGroupRef
                if rdma_min_group_bytes is None
                else RDMARolloutGroupRef
            )
            assert all(isinstance(ref, ref_class) for ref in refs)
            for group, group_id in zip(groups, (3, 4), strict=True):
                expected = make_group(group_id=group_id, group_size=3)
                assert_rollouts_equal(
                    group.rollouts, [expected.rollouts[0], expected.rollouts[2]]
                )
            await workers.release_groups.call([3, 4])
            if rdma_min_group_bytes is None:
                with pytest.raises(ActorError, match="KeyError"):
                    await by_rank[0].get_rollouts.call_one(groups=[(3, (0,))])
        finally:
            await mesh.stop()

    asyncio.run(run())
