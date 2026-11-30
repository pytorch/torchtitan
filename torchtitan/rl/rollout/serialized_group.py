# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A finished training group serialized into one byte buffer in its rollout worker, so the controller
keeps and forwards the group's bytes without unpickling them into Python objects.

    worker:      serialize_rollout_group(group) -> (RolloutGroupMetadata, SerializedRolloutGroup)
    controller:  keeps the SerializedRolloutGroup until the group's step, then sends each trainer DP
                 replica leader only the rollouts its column names (`SerializedRolloutGroup.select`)
    leader:      deserialize_rollout_group(serialized) -> the rollouts, whole

The worker's buffer, from offset 0, every region 64-byte aligned:

    | rollout 0 | rollout 1 | ... | rollout G-1 | image a | image b |
      rollout region = [pickle length | pickled (rollout without arrays, array layout) |
                        padding | each turn's arrays, in turn order, each 64-byte aligned]
      image region = the image file's bytes
"""

from __future__ import annotations

import functools
import math
import pickle
import struct
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import Any, TYPE_CHECKING

import numpy as np

from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutGroupMetadata,
    RolloutTurnLengths,
)

if TYPE_CHECKING:
    from torchtitan.rl.rollout.serialized_group_handle import (
        SerializedRolloutGroupHandle,
    )

# Every region, and every array in a rollout region, starts at a multiple of this many bytes.
_ALIGNMENT = 64
# What a rollout region starts with: the byte length of the pickled rollout and array layout
# after it.
_PICKLE_LENGTH = struct.Struct("<q")

# Where one turn array sits in its rollout's region: (the `RolloutTurn` field, `np.dtype.str`,
# shape, bytes from the start of the region's arrays), e.g.
# ("completion_token_ids", "<i4", (221,), 256). A tuple, not a dataclass: a leader unpickles one
# per array, and a dataclass unpickles through a Python-level `__setstate__`.
_ArrayLayout = tuple[str, str, tuple[int, ...], int]


def _align(offset: int) -> int:
    return -(-offset // _ALIGNMENT) * _ALIGNMENT


@dataclass(frozen=True, slots=True)
class SerializedRolloutGroup:
    """A rollout group as byte regions: one per rollout (its rollout and its arrays) and one per
    distinct image file. Besides the regions it holds only a few small tuples, which is what the
    controller keeps of a trainable group until its step.

    Each region is a uint8 numpy array: a view into the worker's buffer, and its own array once
    unpickled. Numpy arrays, not `bytes`, so they unpickle writable and the deserialized arrays
    (views into them) are too.

    Example:
        rollout_group_metadata, serialized = serialize_rollout_group(group)  # 4 rollouts, one image
        serialized.rollout_ids                            # (0, 1, 2, 3)
        serialized.select({1, 3}).rollout_ids             # (1, 3): pickles only their regions
        deserialize_rollout_group(serialized.select({1, 3})).rollouts  # rollouts 1 and 3, with arrays
    """

    group_id: int

    rollout_ids: tuple[int, ...]
    """Each rollout region's `Rollout.rollout_id`."""

    rollout_regions: tuple[np.ndarray, ...]
    """uint8 [region bytes] per rollout, in `RolloutGroupMetadata.group.rollouts` order."""

    rollout_image_hashes: tuple[tuple[str, ...], ...]
    """Per rollout region: the `PromptImage.hash_value` of each image its turns show."""

    image_regions: dict[str, np.ndarray]
    """`PromptImage.hash_value` -> uint8 [the image file's bytes]."""

    @property
    def num_bytes(self) -> int:
        return sum(region.nbytes for region in self.rollout_regions) + sum(
            region.nbytes for region in self.image_regions.values()
        )

    def select(self, rollout_ids: set[int]) -> SerializedRolloutGroup:
        """Only the rollouts in `rollout_ids` (by `Rollout.rollout_id`) and the image files they
        show, with no copy: the same region arrays, fewer of them. What a DP replica leader
        gets: a group's rollouts can train on several replicas."""
        selected = selected_rollout_fields(self, rollout_ids)
        return self if selected is None else replace(self, **selected)


def selected_rollout_fields(
    group: SerializedRolloutGroup | SerializedRolloutGroupHandle, rollout_ids: set[int]
) -> dict[str, Any] | None:
    """The fields `group.select(rollout_ids)` replaces: its rollouts in `rollout_ids` and the
    regions of the images they show. None when every rollout is kept. Both kinds of serialized
    group select this way; they differ only in what a region is (bytes or a byte range)."""
    kept = [
        index
        for index, rollout_id in enumerate(group.rollout_ids)
        if rollout_id in rollout_ids
    ]
    if len(kept) == len(group.rollout_ids):
        return None
    image_hashes = {
        hash_value for index in kept for hash_value in group.rollout_image_hashes[index]
    }
    return {
        "rollout_ids": tuple(group.rollout_ids[index] for index in kept),
        "rollout_regions": tuple(group.rollout_regions[index] for index in kept),
        "rollout_image_hashes": tuple(
            group.rollout_image_hashes[index] for index in kept
        ),
        "image_regions": {
            hash_value: region
            for hash_value, region in group.image_regions.items()
            if hash_value in image_hashes
        },
    }


@functools.cache
def _field_names(turn_type: type) -> tuple[str, ...]:
    return tuple(turn_field.name for turn_field in fields(turn_type))


def _rollout_turn_lengths(rollout: Rollout) -> tuple[RolloutTurnLengths, ...]:
    """The lengths of each of `rollout`'s turns' arrays, in turn order."""
    turn_lengths = []
    for turn in rollout.turns:
        finite = np.isfinite(turn.completion_logprobs)
        turn_lengths.append(
            RolloutTurnLengths(
                num_prompt_delta_tokens=len(turn.prompt_delta_token_ids),
                num_completion_tokens=len(turn.completion_token_ids),
                completion_nonfinite_logprob_offsets=(
                    () if finite.all() else tuple(np.flatnonzero(~finite).tolist())
                ),
            )
        )
    return tuple(turn_lengths)


def serialize_rollout_group(
    group: RolloutGroup,
    *,
    allocate: Callable[[int], np.ndarray] = functools.partial(np.zeros, dtype=np.uint8),
    region_padding: int = 0,
) -> tuple[RolloutGroupMetadata, SerializedRolloutGroup]:
    """Split `group` into its metadata and its bytes: the bytes go into one buffer, with each
    rollout pickled into its region, so `deserialize_rollout_group` rebuilds the rollouts.

    Every `np.ndarray`-valued field of a turn is an array, so per-token fields a feature adds
    (e.g. top-k logprobs) serialize without code here, whatever their shape; a `None` field stays in
    the metadata. Each region pickles its rollout with `None` for every array (an empty array
    costs more to pickle and unpickle, and deserializing replaces it anyway). The envs read each
    image file once per rollout, so a group of G rollouts holds G equal copies; the buffer keeps
    one per `hash_value`.

    `allocate(num_bytes)` returns the uint8 buffer to write into (by default a new zeroed one);
    only headers, arrays and image files are written, so alignment gaps keep what it held.
    `region_padding` bytes before and after every region stay outside it, for the caller's own
    markers (`serialized_group_handle.py`).

    Example:
        rollout_group_metadata, serialized = serialize_rollout_group(group)
        rollout_group_metadata.group.rollouts[0].turns[0].completion_token_ids  # array([], dtype=int32)
        rollout_group_metadata.turn_lengths[0][0].num_completion_tokens          # 221
        deserialize_rollout_group(serialized).rollouts[0].turns[0].completion_token_ids  # the 221 ids
    """
    metadata_rollouts = []
    rollout_image_hashes = []
    # Per rollout: its region's start and length in the buffer, its pickled rollout, where its
    # arrays start in its region, and its arrays.
    rollout_payloads = []
    image_data: dict[str, bytes] = {}
    position = 0
    for rollout in group.rollouts:
        metadata_turns = []
        pickled_turns = []
        rollout_layout = []
        rollout_arrays = []
        num_array_bytes = 0
        for turn in rollout.turns:
            arrays = {
                name: value
                for name in _field_names(type(turn))
                if isinstance(value := getattr(turn, name), np.ndarray)
            }
            turn_layout: list[_ArrayLayout] = []
            for name, array in arrays.items():
                num_array_bytes = _align(num_array_bytes)
                turn_layout.append(
                    (name, array.dtype.str, array.shape, num_array_bytes)
                )
                num_array_bytes += array.nbytes
            for image in turn.prompt_delta_images:
                image_data.setdefault(image.hash_value, image.data)
            pickled_turn = replace(
                turn,
                **dict.fromkeys(arrays),
                prompt_delta_images=tuple(
                    replace(image, data=b"") for image in turn.prompt_delta_images
                ),
            )
            pickled_turns.append(pickled_turn)
            metadata_turns.append(
                replace(
                    pickled_turn,
                    # Empty, with the same dtype and trailing shape (e.g. int32 [0, 32]).
                    **{
                        name: np.empty((0, *array.shape[1:]), dtype=array.dtype)
                        for name, array in arrays.items()
                    },
                )
            )
            rollout_layout.append(tuple(turn_layout))
            rollout_arrays.append(arrays)
        metadata_rollouts.append(replace(rollout, turns=metadata_turns))
        pickled = pickle.dumps(
            (replace(rollout, turns=pickled_turns), tuple(rollout_layout)),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        arrays_offset = _align(_PICKLE_LENGTH.size + len(pickled))
        start = _align(position + region_padding)
        position = start + arrays_offset + num_array_bytes + region_padding
        rollout_image_hashes.append(
            tuple(
                dict.fromkeys(
                    image.hash_value
                    for turn in rollout.turns
                    for image in turn.prompt_delta_images
                )
            )
        )
        rollout_payloads.append(
            (
                start,
                arrays_offset + num_array_bytes,
                pickled,
                arrays_offset,
                rollout_layout,
                rollout_arrays,
            )
        )
    image_spans = {}
    for hash_value, data in image_data.items():
        start = _align(position + region_padding)
        position = start + len(data) + region_padding
        image_spans[hash_value] = start

    buffer = allocate(position)
    rollout_regions = []
    for (
        start,
        num_bytes,
        pickled,
        arrays_offset,
        rollout_layout,
        rollout_arrays,
    ) in rollout_payloads:
        region = buffer[start : start + num_bytes]
        header = _PICKLE_LENGTH.pack(len(pickled)) + pickled
        region[: len(header)] = np.frombuffer(header, dtype=np.uint8)
        for turn_layout, arrays in zip(rollout_layout, rollout_arrays, strict=True):
            for name, _, _, offset in turn_layout:
                array = arrays[name]
                array_start = arrays_offset + offset
                # Writes a non-contiguous array (e.g. a column slice) contiguous.
                np.copyto(
                    region[array_start : array_start + array.nbytes]
                    .view(array.dtype)
                    .reshape(array.shape),
                    array,
                )
        rollout_regions.append(region)
    image_regions = {}
    for hash_value, data in image_data.items():
        start = image_spans[hash_value]
        image_regions[hash_value] = buffer[start : start + len(data)]
        image_regions[hash_value][:] = np.frombuffer(data, dtype=np.uint8)
    # TODO: drop the logging fields (each turn's `prompt_messages` and `env_messages`, each
    # rollout's `logs` and `reward_breakdown`) from the metadata and the regions. Training reads
    # none of them after this worker, which already made the metrics and recorder lines. At
    # 256 prompts x 4 samples, keeping them triples the controller's GC time per step.
    rollout_group_metadata = RolloutGroupMetadata(
        group=replace(group, rollouts=metadata_rollouts),
        turn_lengths=tuple(
            _rollout_turn_lengths(rollout) for rollout in group.rollouts
        ),
    )
    return rollout_group_metadata, SerializedRolloutGroup(
        group_id=group.group_id,
        rollout_ids=tuple(rollout.rollout_id for rollout in group.rollouts),
        rollout_regions=tuple(rollout_regions),
        rollout_image_hashes=tuple(rollout_image_hashes),
        image_regions=image_regions,
    )


def deserialize_rollout_group(serialized: SerializedRolloutGroup) -> RolloutGroup:
    """The rollouts `serialized` holds, whole (arrays and image files included), in a group without
    `metrics`. The arrays are views into `serialized`'s regions."""
    image_data = {
        hash_value: region.tobytes()
        for hash_value, region in serialized.image_regions.items()
    }
    rollouts = []
    for region in serialized.rollout_regions:
        (num_pickled_bytes,) = _PICKLE_LENGTH.unpack_from(region)
        pickled_end = _PICKLE_LENGTH.size + num_pickled_bytes
        rollout, rollout_layout = pickle.loads(
            region[_PICKLE_LENGTH.size : pickled_end]
        )
        arrays_start = _align(pickled_end)
        turn_arrays = [
            {
                name: region[
                    arrays_start
                    + offset : arrays_start
                    + offset
                    + _num_bytes(dtype, shape)
                ]
                .view(np.dtype(dtype))
                .reshape(shape)
                for name, dtype, shape, offset in turn_layout
            }
            for turn_layout in rollout_layout
        ]
        rollouts.append(_join_rollout(rollout, turn_arrays, image_data))
    return RolloutGroup(group_id=serialized.group_id, rollouts=rollouts)


def _num_bytes(dtype: str, shape: tuple[int, ...]) -> int:
    # math.prod, not np.prod: ~1 us instead of ~10 us, and a leader calls this per array.
    return math.prod(shape) * np.dtype(dtype).itemsize


def _join_rollout(
    rollout: Rollout,
    turn_arrays: list[dict[str, np.ndarray]],
    image_data: dict[str, bytes],
) -> Rollout:
    """A rollout without arrays with its turns' arrays and its images' file bytes put back."""
    return replace(
        rollout,
        turns=[
            replace(
                turn,
                **arrays,
                prompt_delta_images=tuple(
                    replace(image, data=image_data[image.hash_value])
                    for image in turn.prompt_delta_images
                ),
            )
            for turn, arrays in zip(rollout.turns, turn_arrays, strict=True)
        ],
    )
