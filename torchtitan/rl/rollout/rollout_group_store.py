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
    leader:          read_rollout_groups(refs) -> the rollouts it trains on, with one
                     `get_rollouts` call per worker
    after the step's weight pull: controller -> every worker: RolloutGroupStore.release(group ids)
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from torchtitan.rl.rollout.types import RolloutGroup, RolloutGroupMetadata


@dataclass(frozen=True, slots=True)
class RolloutGroupRef:
    """Where a training group's rollouts are: the rollout worker that ran it and keeps it
    (`RolloutGroupStore.keep`). Small, whatever the group's size, so the controller holds and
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


class RolloutGroupStore:
    """A rollout worker's training groups, from `keep` until the controller releases them.

    Example:
        store = RolloutGroupStore(worker_rank=3)
        metadata, ref = store.keep(group)      # for the batcher, and a RolloutGroupRef
        store.get(7, (0, 2))                   # from the worker's `get_rollouts` endpoint
        store.release([7])                     # after the pull of the step that trains it
    """

    def __init__(self, *, worker_rank: int) -> None:
        # This worker's rank in its pool, which each `RolloutGroupRef` carries.
        self._worker_rank = worker_rank
        self._groups_by_id: dict[int, RolloutGroup] = {}

    def keep(self, group: RolloutGroup) -> tuple[RolloutGroupMetadata, RolloutGroupRef]:
        """Keep training group `group` here. Returns its metadata for the batcher and its
        ref."""
        self._groups_by_id[group.group_id] = group
        ref = RolloutGroupRef(
            worker_rank=self._worker_rank,
            group_id=group.group_id,
            rollout_ids=tuple(rollout.rollout_id for rollout in group.rollouts),
        )
        return RolloutGroupMetadata.from_group(group), ref

    def get(self, group_id: int, rollout_ids: tuple[int, ...]) -> RolloutGroup:
        """The rollouts in `rollout_ids` of a group kept here."""
        group = self._groups_by_id[group_id]
        wanted = set(rollout_ids)
        return RolloutGroup(
            group_id=group_id,
            rollouts=[
                rollout for rollout in group.rollouts if rollout.rollout_id in wanted
            ],
        )

    def release(self, group_ids: Iterable[int]) -> None:
        """Drop the groups in `group_ids` that are here (the controller sends every worker the
        same ids, so the others are ignored)."""
        for group_id in group_ids:
            self._groups_by_id.pop(group_id, None)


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
