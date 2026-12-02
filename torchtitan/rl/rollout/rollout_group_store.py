# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Where a scored training group stays until the trainer reads it: in the rollout worker that ran
it. The batcher plans from the group's metadata alone (`RolloutGroupMetadata`), so the group's
arrays go from that worker straight to the trainer DP replica leaders that train on them.

    rollout worker:  RolloutGroupStore.keep(group) -> (metadata, ref); the group stays here
    controller:      keeps the ref until the group's step, then sends each DP replica leader
                     ref.select(the rollout ids its column names)
    leader:          read_rollout_groups(refs) -> the rollouts it trains on
    after the step's weight pull: controller -> every worker: RolloutGroupStore.release(group ids)

A group stays as Python objects and a leader fetches its rollouts with one endpoint call per
worker per step (`WorkerRolloutGroupRef`), or, at least `BaseRolloutWorker.Config.rdma_min_group_bytes` large, it
stays serialized in RDMA-registered memory that a leader reads directly
(`rl/transport/rdma_rollout_group.py`, `RDMARolloutGroupRef`).
"""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, TYPE_CHECKING

from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import RolloutGroup, RolloutGroupMetadata
from torchtitan.rl.transport.rdma_rollout_group import (
    keep_in_registered_buffer,
    RDMARolloutGroupRef,
    read_rdma_rollout_groups,
)
from torchtitan.rl.transport.torch_transport_rdma import make_rdma_probe

if TYPE_CHECKING:
    from torchtitan.rl.transport.torch_transport_rdma import RDMAByteBuffers, RDMAProbe


@dataclass(frozen=True, slots=True)
class WorkerRolloutGroupRef:
    """A `RolloutGroupRef` to a group kept as Python objects in its rollout worker: a leader
    fetches the rollouts it names with the worker's `get_rollouts` endpoint.

    Example:
        ref = WorkerRolloutGroupRef(worker_rank=3, group_id=7, rollout_ids=(0, 1, 2, 3))
        ref.select({0, 2})  # rollouts 0 and 2 of group 7, from worker 3
    """

    worker_rank: int
    """The rollout worker keeping the group: `RolloutWorkerPoolHandle.by_rank[worker_rank]`. A
    rank, not the actor handle: pickling a handle costs ~1.7 ms, and a step sends one ref per
    group."""

    group_id: int

    rollout_ids: tuple[int, ...]

    def select(self, rollout_ids: set[int]) -> WorkerRolloutGroupRef:
        """The same group, reading only the rollouts in `rollout_ids`."""
        return replace(
            self,
            rollout_ids=tuple(
                rollout_id
                for rollout_id in self.rollout_ids
                if rollout_id in rollout_ids
            ),
        )


RolloutGroupRef = WorkerRolloutGroupRef | RDMARolloutGroupRef
"""Where a training group's rollouts are, kept by the rollout worker that ran it (`keep`): small,
whatever the group's size, so the controller holds and forwards it instead of the group. Each
has `group_id`, `rollout_ids` (what a read returns) and `select`."""


class RolloutGroupStore:
    """A rollout worker's training groups, from `keep` until the controller releases them: as
    they are, or with `rdma_min_group_bytes` set, serialized into one registered buffer from
    `rdma_byte_buffers` when at least that large.

    Example:
        store = RolloutGroupStore(
            worker_rank=3, rdma_byte_buffers=None, rdma_min_group_bytes=None
        )
        metadata, ref = store.keep(group)      # for the batcher, and a WorkerRolloutGroupRef
        store.get(7, (0, 2))                   # from the worker's `get_rollouts` endpoint
        store.release([7])                     # after the pull of the step that trains it
    """

    def __init__(
        self,
        *,
        worker_rank: int,
        rdma_byte_buffers: RDMAByteBuffers | None,
        rdma_min_group_bytes: int | None,
    ) -> None:
        assert (rdma_byte_buffers is None) == (rdma_min_group_bytes is None)
        # This worker's rank in its pool, which each `WorkerRolloutGroupRef` carries.
        self._worker_rank = worker_rank
        self._groups_by_id: dict[int, RolloutGroup] = {}
        self._rdma_byte_buffers = rdma_byte_buffers
        self._rdma_min_group_bytes = rdma_min_group_bytes
        self._rdma_refs_by_group_id: dict[int, RDMARolloutGroupRef] = {}
        self._rdma_generations = itertools.count(1)
        self._num_pool_registrations_logged = 0

    def keep(self, group: RolloutGroup) -> tuple[RolloutGroupMetadata, RolloutGroupRef]:
        """Keep training group `group` here. Returns its metadata for the batcher, made after
        keeping so it carries the buffer metrics a group kept in registered memory adds, and its
        ref."""
        ref = self._keep(group)
        return RolloutGroupMetadata.from_group(group), ref

    def _keep(self, group: RolloutGroup) -> RolloutGroupRef:
        if self._rdma_byte_buffers is not None:
            assert self._rdma_min_group_bytes is not None
            start = time.perf_counter()
            ref = keep_in_registered_buffer(
                group,
                buffers=self._rdma_byte_buffers,
                min_bytes=self._rdma_min_group_bytes,
                generation=next(self._rdma_generations),
            )
            if ref is not None:
                group.metrics.append(
                    m.Metric(
                        "timing/rollout_worker/serialize_group",
                        m.Mean(time.perf_counter() - start),
                    )
                )
                self._rdma_refs_by_group_id[group.group_id] = ref
                group.metrics.extend(self._pool_metrics())
                return ref
        self._groups_by_id[group.group_id] = group
        return WorkerRolloutGroupRef(
            worker_rank=self._worker_rank,
            group_id=group.group_id,
            rollout_ids=tuple(rollout.rollout_id for rollout in group.rollouts),
        )

    def get(self, group_id: int, rollout_ids: tuple[int, ...]) -> RolloutGroup:
        """The rollouts in `rollout_ids` of a group kept here as it is."""
        group = self._groups_by_id[group_id]
        wanted = set(rollout_ids)
        return RolloutGroup(
            group_id=group_id,
            rollouts=[
                rollout for rollout in group.rollouts if rollout.rollout_id in wanted
            ],
        )

    def release(self, group_ids: Iterable[int]) -> None:
        """Drop the groups in `group_ids` that are here, returning their registered buffers to
        the pool (the controller sends every worker the same ids, so the others are ignored)."""
        for group_id in group_ids:
            self._groups_by_id.pop(group_id, None)
            ref = self._rdma_refs_by_group_id.pop(group_id, None)
            if ref is not None:
                assert self._rdma_byte_buffers is not None
                self._rdma_byte_buffers.release(ref.buffer)

    def make_rdma_probe(self) -> RDMAProbe:
        """A small buffer for every trainer DP replica leader to read at setup, which fails
        setup if this worker's buffers can't be read (`check_rdma_probes`). It stays allocated
        for the run (one 64 KiB pool buffer)."""
        assert self._rdma_byte_buffers is not None
        return make_rdma_probe(self._rdma_byte_buffers)

    def _pool_metrics(self) -> list[m.Metric]:
        assert self._rdma_byte_buffers is not None
        pool = self._rdma_byte_buffers.pool
        new_registrations = pool.num_registrations - self._num_pool_registrations_logged
        self._num_pool_registrations_logged = pool.num_registrations
        return [
            # 0 once the pool has a free buffer for every group size it sees.
            m.Metric("rollout_worker/pool_registrations", m.Sum(new_registrations)),
            m.Metric("rollout_worker/pool_bytes", m.Max(pool.registered_bytes)),
            # The pool's buffers handed out to live groups, size-class rounded.
            m.Metric("rollout_worker/pool_bytes_in_use", m.Max(pool.bytes_in_use)),
        ]


async def read_rollout_groups(
    refs: list[RolloutGroupRef],
    *,
    rollout_workers: Sequence[Any],
    rdma_byte_buffers: RDMAByteBuffers | None,
) -> list[RolloutGroup]:
    """The rollouts each of `refs` names, in `refs` order: one `get_rollouts` call per rollout
    worker (`rollout_workers`: `RolloutWorkerPoolHandle.by_rank`) and the RDMA reads, all in
    flight together. `rdma_byte_buffers` (the reader's registered buffers) is needed only when
    `refs` holds an `RDMARolloutGroupRef`.

    Example:
        # refs: group 7 on worker 3, group 9 on worker 0, group 12 on worker 3
        await read_rollout_groups(refs, rollout_workers=by_rank, rdma_byte_buffers=None)
        # two calls: worker 3 returns groups 7 and 12, worker 0 group 9
    """
    worker_indices_by_rank: dict[int, list[int]] = {}
    rdma_indices = []
    for index, ref in enumerate(refs):
        if isinstance(ref, WorkerRolloutGroupRef):
            worker_indices_by_rank.setdefault(ref.worker_rank, []).append(index)
        else:
            assert isinstance(ref, RDMARolloutGroupRef)
            rdma_indices.append(index)
    # Each call is sent here; the replies are awaited after the RDMA reads.
    fetches = asyncio.gather(
        *(
            rollout_workers[rank].get_rollouts.call_one(
                groups=[
                    (refs[index].group_id, refs[index].rollout_ids) for index in indices
                ]
            )
            for rank, indices in worker_indices_by_rank.items()
        )
    )
    groups: dict[int, RolloutGroup] = {}
    if rdma_indices:
        assert rdma_byte_buffers is not None
        read = read_rdma_rollout_groups(
            [refs[index] for index in rdma_indices], rdma_byte_buffers
        )
        for index, group in zip(rdma_indices, read, strict=True):
            groups[index] = group
    for indices, fetched in zip(
        worker_indices_by_rank.values(), await fetches, strict=True
    ):
        for index, group in zip(indices, fetched, strict=True):
            groups[index] = group
    return [groups[index] for index in range(len(refs))]
