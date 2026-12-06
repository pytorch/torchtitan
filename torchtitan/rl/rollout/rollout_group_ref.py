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
    leader:          read_rollout_groups(refs) -> the rollouts it trains on, with one
                     `get_rollouts` call per worker
    after the step's weight pull: controller -> every worker: release_groups(group ids)
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from torchtitan.rl.rollout.types import RolloutGroup


@dataclass(frozen=True, slots=True)
class RolloutGroupRef:
    """Where a training group's rollouts are: the rollout worker that ran it and keeps it
    (`BaseRolloutWorker.store_group`). Small, whatever the group's size, so the controller holds and
    forwards it instead of the group; a leader fetches the rollouts it names with the worker's
    `get_rollouts` endpoint.

    Example:
        ref = RolloutGroupRef(worker_rank=3, group_id=7, rollout_ids=(0, 1, 2, 3))
        ref.select({0, 2})  # rollouts 0 and 2 of group 7, from worker 3
    """

    worker_rank: int
    """The rollout worker keeping the group: `RolloutWorkerPoolHandle.by_rank[worker_rank]`. A
    rank, not the actor handle: pickling a handle costs ~1.7 ms, and a step sends one ref per
    group."""

    group_id: int

    rollout_ids: tuple[int, ...]

    def select(self, rollout_ids: set[int]) -> RolloutGroupRef:
        """The same group, reading only the rollouts in `rollout_ids`."""
        return replace(
            self,
            rollout_ids=tuple(
                rollout_id
                for rollout_id in self.rollout_ids
                if rollout_id in rollout_ids
            ),
        )


async def read_rollout_groups(
    refs: list[RolloutGroupRef], *, rollout_workers: Sequence[Any]
) -> list[RolloutGroup]:
    """The rollouts each of `refs` names, in `refs` order: one `get_rollouts` call per rollout
    worker (`rollout_workers`: `RolloutWorkerPoolHandle.by_rank`), all in flight together.

    Example:
        # refs: group 7 on worker 3, group 9 on worker 0, group 12 on worker 3
        await read_rollout_groups(refs, rollout_workers=by_rank)
        # two calls: worker 3 returns groups 7 and 12, worker 0 group 9
    """
    indices_by_rank: dict[int, list[int]] = {}
    for index, ref in enumerate(refs):
        indices_by_rank.setdefault(ref.worker_rank, []).append(index)
    fetched = await asyncio.gather(
        *(
            rollout_workers[rank].get_rollouts.call_one(
                groups=[
                    (refs[index].group_id, refs[index].rollout_ids) for index in indices
                ]
            )
            for rank, indices in indices_by_rank.items()
        )
    )
    groups: dict[int, RolloutGroup] = {}
    for indices, worker_groups in zip(indices_by_rank.values(), fetched, strict=True):
        for index, group in zip(indices, worker_groups, strict=True):
            groups[index] = group
    return [groups[index] for index in range(len(refs))]
