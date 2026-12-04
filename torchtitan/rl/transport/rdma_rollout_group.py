# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Large training groups that stay in their rollout worker as RDMA objects
(`BaseRolloutWorker.Config.rdma_min_group_bytes`). The worker (`BaseRolloutWorker.store_group`) serializes
each rollout of such a group into one `RDMAObject` (`rl/transport/rdma_object.py`), and registers
each distinct image file the group shows as one more. The group's `RolloutGroupRef` is an
`RDMARolloutGroupRef` holding those objects; a trainer DP replica leader reads only the rollouts it
trains on and the image files they show, all reads in flight together, and rebuilds them
(`read_rdma_rollout_groups`).

    one object per rollout: [pickle length | pickled (rollout without arrays, array layout) |
                             padding | each turn's arrays, in turn order, each 64-byte aligned]
    one object per distinct image file the group shows: the file's bytes

A leader reads whole objects, so per-rollout objects give it the same selectivity as byte ranges
of one buffer would, without reads at an offset.
"""

from __future__ import annotations

import asyncio
import math
import pickle
import struct
from dataclasses import dataclass, replace

import numpy as np

from torchtitan.rl.rollout.types import Rollout, RolloutGroup, turn_arrays
from torchtitan.rl.transport.rdma_object import RDMAError, RDMAObject

# Every array in a rollout's value starts at a multiple of this many bytes.
_ALIGNMENT = 64
# What a rollout's value starts with: the byte length of the pickled rollout and array layout
# after it.
_PICKLE_LENGTH = struct.Struct("<q")

# Where one turn array sits in its rollout's value: (the `RolloutTurn` field, `np.dtype.str`,
# shape, bytes from the start of the value's arrays), e.g.
# ("completion_token_ids", "<i4", (221,), 256). A tuple, not a dataclass: a leader unpickles one
# per array, and a dataclass unpickles through a Python-level `__setstate__`.
_ArrayLayout = tuple[str, str, tuple[int, ...], int]


def _align(offset: int) -> int:
    return -(-offset // _ALIGNMENT) * _ALIGNMENT


def _num_array_and_image_bytes(group: RolloutGroup) -> int:
    """The bytes of `group`'s turn arrays and of each distinct image file it shows: nearly all of
    its serialized size, known without pickling."""
    image_bytes = {
        image.hash_value: len(image.file_bytes())
        for rollout in group.rollouts
        for turn in rollout.turns
        for image in turn.prompt_delta_images
    }
    return sum(image_bytes.values()) + sum(
        array.nbytes
        for rollout in group.rollouts
        for turn in rollout.turns
        for array in turn_arrays(turn).values()
    )


@dataclass(frozen=True, slots=True)
class _PickledRollout:
    """A rollout pickled without its arrays, with where each array goes in its value."""

    pickled: bytes

    layout: tuple[tuple[_ArrayLayout, ...], ...]
    """Per turn: each array's layout."""

    arrays: list[dict[str, np.ndarray]]
    """Per turn: its arrays, by field."""

    arrays_start: int

    num_bytes: int
    """The value's size: header, padding and arrays."""


def _pickle_rollout(rollout: Rollout) -> _PickledRollout:
    """`rollout` pickled with `None` for every array and empty image files, and where its arrays
    go in its value (the module docstring's layout). An empty array costs more to pickle and
    unpickle, and deserializing replaces it anyway; every `np.ndarray` field of a turn counts as
    an array, so per-token fields a feature adds (e.g. top-k logprobs) need no code here."""
    pickled_turns = []
    layout: list[tuple[_ArrayLayout, ...]] = []
    rollout_arrays = []
    num_array_bytes = 0
    for turn in rollout.turns:
        arrays = turn_arrays(turn)
        turn_layout = []
        for name, array in arrays.items():
            num_array_bytes = _align(num_array_bytes)
            turn_layout.append((name, array.dtype.str, array.shape, num_array_bytes))
            num_array_bytes += array.nbytes
        pickled_turns.append(
            replace(
                turn,
                **dict.fromkeys(arrays),
                prompt_delta_images=tuple(
                    replace(image, data=b"") for image in turn.prompt_delta_images
                ),
            )
        )
        layout.append(tuple(turn_layout))
        rollout_arrays.append(arrays)
    pickled = pickle.dumps(
        (replace(rollout, turns=pickled_turns), tuple(layout)),
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    arrays_start = _align(_PICKLE_LENGTH.size + len(pickled))
    return _PickledRollout(
        pickled=pickled,
        layout=tuple(layout),
        arrays=rollout_arrays,
        arrays_start=arrays_start,
        num_bytes=arrays_start + num_array_bytes,
    )


def _write_rollout(pickled_rollout: _PickledRollout, destination: np.ndarray) -> None:
    """Write `pickled_rollout`'s value into `destination` (uint8, `num_bytes` long). Padding bytes
    are left as they are: nothing reads them."""
    pickled = pickled_rollout.pickled
    header = _PICKLE_LENGTH.pack(len(pickled)) + pickled
    destination[: len(header)] = np.frombuffer(header, dtype=np.uint8)
    for turn_layout, arrays in zip(
        pickled_rollout.layout, pickled_rollout.arrays, strict=True
    ):
        for name, _, _, offset in turn_layout:
            array = arrays[name]
            start = pickled_rollout.arrays_start + offset
            # Writes a non-contiguous array (e.g. a column slice) contiguous.
            np.copyto(
                destination[start : start + array.nbytes]
                .view(array.dtype)
                .reshape(array.shape),
                array,
            )


def _deserialize_rollout(value: memoryview, image_data: dict[str, bytes]) -> Rollout:
    """The rollout `value` holds, whole: its arrays are views into `value`, and its image files'
    bytes come from `image_data` (by `PromptImage.hash_value`)."""
    (num_pickled_bytes,) = _PICKLE_LENGTH.unpack_from(value)
    pickled_end = _PICKLE_LENGTH.size + num_pickled_bytes
    rollout, rollout_layout = pickle.loads(value[_PICKLE_LENGTH.size : pickled_end])
    arrays_start = _align(pickled_end)
    data = np.frombuffer(value, dtype=np.uint8)
    turns = []
    for turn, turn_layout in zip(rollout.turns, rollout_layout, strict=True):
        arrays = {}
        for name, dtype, shape, offset in turn_layout:
            start = arrays_start + offset
            arrays[name] = (
                data[start : start + _num_bytes(dtype, shape)]
                .view(np.dtype(dtype))
                .reshape(shape)
            )
        turns.append(
            replace(
                turn,
                **arrays,
                prompt_delta_images=tuple(
                    replace(image, data=image_data[image.hash_value])
                    for image in turn.prompt_delta_images
                ),
            )
        )
    return replace(rollout, turns=turns)


def _num_bytes(dtype: str, shape: tuple[int, ...]) -> int:
    # math.prod, not np.prod: ~1 us instead of ~10 us, and a leader calls this per array.
    return math.prod(shape) * np.dtype(dtype).itemsize


@dataclass(frozen=True, slots=True)
class RDMARolloutGroupRef:
    """A `RolloutGroupRef` to a group whose rollouts and image files stay in its rollout worker
    as RDMA objects, so a DP replica leader reads exactly the rollouts it trains on and the image
    files they show. Its size does not grow with the arrays: one handle per rollout and per
    distinct image file."""

    group_id: int

    rollout_ids: tuple[int, ...]
    """Each rollout's `Rollout.rollout_id`, in `rollouts` order."""

    rollouts: tuple[RDMAObject, ...]
    """Per rollout: its value (`_pickle_rollout`)."""

    rollout_image_hashes: tuple[tuple[str, ...], ...]
    """Per rollout: the `PromptImage.hash_value` of each image its turns show."""

    image_files: dict[str, RDMAObject]
    """By `PromptImage.hash_value`, once per distinct file."""

    def rdma_objects(self) -> list[RDMAObject]:
        return [*self.rollouts, *self.image_files.values()]

    @property
    def num_bytes(self) -> int:
        """The bytes a reader of these rollouts and image files reads."""
        return sum(rdma_object.num_bytes for rdma_object in self.rdma_objects())

    def select(self, rollout_ids: set[int]) -> RDMARolloutGroupRef:
        """Only the rollouts in `rollout_ids` (by `Rollout.rollout_id`) and the image files they
        show: a group's rollouts can train on several DP replicas, and each leader reads its own."""
        kept = [
            index
            for index, rollout_id in enumerate(self.rollout_ids)
            if rollout_id in rollout_ids
        ]
        if len(kept) == len(self.rollout_ids):
            return self
        image_hashes = {
            hash_value
            for index in kept
            for hash_value in self.rollout_image_hashes[index]
        }
        return replace(
            self,
            rollout_ids=tuple(self.rollout_ids[index] for index in kept),
            rollouts=tuple(self.rollouts[index] for index in kept),
            rollout_image_hashes=tuple(
                self.rollout_image_hashes[index] for index in kept
            ),
            image_files={
                hash_value: value
                for hash_value, value in self.image_files.items()
                if hash_value in image_hashes
            },
        )

    async def drop(self) -> None:
        """Free every object; on the owner (the ref `register_rdma_rollout_group` returned), after
        every leader has read its rollouts."""
        await asyncio.gather(
            *(rdma_object.drop() for rdma_object in self.rdma_objects())
        )


def register_rdma_rollout_group(
    group: RolloutGroup, *, min_bytes: int
) -> RDMARolloutGroupRef | None:
    """Register each rollout of `group` and each distinct image file it shows as an `RDMAObject`,
    or return None (nothing pickled or allocated) when its
    arrays and distinct image files hold fewer than `min_bytes`. The objects stay until the
    caller drops them (`RDMARolloutGroupRef.drop`).

    Each rollout is written in place into registered memory (`RDMAObject.allocate`). The envs
    read each image file once per rollout, so a group of G rollouts holds G equal copies; one
    object per `hash_value` holds them.

    Example:
        ref = register_rdma_rollout_group(group, min_bytes=1 << 20)
        # an RDMARolloutGroupRef, or None under 1 MiB
    """
    if _num_array_and_image_bytes(group) < min_bytes:
        return None
    image_data = {
        image.hash_value: image.file_bytes()
        for rollout in group.rollouts
        for turn in rollout.turns
        for image in turn.prompt_delta_images
    }
    # Every rollout pickled before anything is allocated: a rollout that fails to pickle leaves
    # nothing for the caller to drop.
    pickled_rollouts = [_pickle_rollout(rollout) for rollout in group.rollouts]
    rollouts = []
    for pickled_rollout in pickled_rollouts:
        destination, rdma_object = RDMAObject.allocate(pickled_rollout.num_bytes)
        _write_rollout(pickled_rollout, destination)
        rollouts.append(rdma_object)
    return RDMARolloutGroupRef(
        group_id=group.group_id,
        rollout_ids=tuple(rollout.rollout_id for rollout in group.rollouts),
        rollouts=tuple(rollouts),
        rollout_image_hashes=tuple(
            tuple(
                dict.fromkeys(
                    image.hash_value
                    for turn in rollout.turns
                    for image in turn.prompt_delta_images
                )
            )
            for rollout in group.rollouts
        ),
        image_files={
            hash_value: RDMAObject.register(data)
            for hash_value, data in image_data.items()
        },
    )


async def read_rdma_rollout_groups(
    refs: list[RDMARolloutGroupRef],
) -> list[RolloutGroup]:
    """The rollouts `refs` name, read from their rollout workers: every object of every group in
    flight together. Each rollout's arrays are views into what was read; the groups carry no
    `metrics`."""
    try:
        values = await asyncio.gather(
            *(rdma_object.read() for ref in refs for rdma_object in ref.rdma_objects())
        )
    except RDMAError as error:
        raise RDMAError(
            f"{error}. Set BaseRolloutWorker.Config.rdma_min_group_bytes=None to fetch rollout "
            "groups with endpoint calls instead."
        ) from error
    read = iter(values)
    groups = []
    for ref in refs:
        rollout_values = [next(read) for _ in ref.rollouts]
        # `PromptImage.data` is bytes.
        image_data = {hash_value: bytes(next(read)) for hash_value in ref.image_files}
        rollouts = [_deserialize_rollout(value, image_data) for value in rollout_values]
        # An object dropped and reused too early would hold another group's rollout.
        assert all(
            rollout.group_id == ref.group_id and rollout.rollout_id == rollout_id
            for rollout, rollout_id in zip(rollouts, ref.rollout_ids, strict=True)
        ), f"group {ref.group_id}: read a rollout of another group (dropped too early)"
        groups.append(RolloutGroup(group_id=ref.group_id, rollouts=rollouts))
    return groups
