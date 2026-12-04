# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Where a scored training group is until the trainer reads it: in the rollout worker that ran
it (`BaseRolloutWorker.store_group`). The training batch builder plans from the group's metadata alone
(`RolloutGroupMetadata`), so the group's arrays go from that worker straight to the trainer DP
replica leaders that train on them.

    rollout worker:  store_group(group) -> (metadata, ref); the group stays in the worker
    controller:      keeps the ref until the group's step, then sends each DP replica leader
                     ref.select(the rollout ids its column names)
    leader:          read_rollout_groups(refs) -> the rollouts it trains on
    after the step's weight pull: controller -> every worker: release_groups(group ids)

A group stays as Python objects and a leader fetches its rollouts with one endpoint call per
worker per step (`WorkerRolloutGroupRef`), or, at least `BaseRolloutWorker.Config.rdma_min_group_bytes` large, its
rollouts and image files stay as RDMA objects that a leader reads directly
(`rl/transport/rdma_rollout_group.py`, `RDMARolloutGroupRef`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from torchtitan.rl.rollout.types import RolloutGroup
from torchtitan.rl.transport.rdma_rollout_group import (
    RDMARolloutGroupRef,
    read_rdma_rollout_groups,
)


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
"""Where a training group's rollouts are, stored by the rollout worker that ran it
(`BaseRolloutWorker.store_group`): small,
whatever the group's size, so the controller holds and forwards it instead of the group. Each
has `group_id`, `rollout_ids` (what a read returns) and `select`."""


async def read_rollout_groups(
    refs: list[RolloutGroupRef], *, rollout_workers: Sequence[Any]
) -> list[RolloutGroup]:
    """The rollouts each of `refs` names, in `refs` order: one `get_rollouts` call per rollout
    worker (`rollout_workers`: `RolloutWorkerPoolHandle.by_rank`) and the RDMA reads, all in
    flight together.

    Example:
        # refs: group 7 on worker 3, group 9 on worker 0, group 12 on worker 3
        await read_rollout_groups(refs, rollout_workers=by_rank)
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
    fetched_by_worker, read = await asyncio.gather(
        asyncio.gather(
            *(
                rollout_workers[rank].get_rollouts.call_one(
                    groups=[
                        (refs[index].group_id, refs[index].rollout_ids)
                        for index in indices
                    ]
                )
                for rank, indices in worker_indices_by_rank.items()
            )
        ),
        read_rdma_rollout_groups([refs[index] for index in rdma_indices]),
    )
    groups: dict[int, RolloutGroup] = dict(zip(rdma_indices, read, strict=True))
    for indices, fetched in zip(
        worker_indices_by_rank.values(), fetched_by_worker, strict=True
    ):
        for index, group in zip(indices, fetched, strict=True):
            groups[index] = group
    return [groups[index] for index in range(len(refs))]
