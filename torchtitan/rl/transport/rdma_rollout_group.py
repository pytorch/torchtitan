# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Large training groups that stay in their rollout worker's RDMA-registered memory
(`BaseRolloutWorker.Config.rdma_min_group_bytes`). The worker's `RolloutGroupStore` serializes
such a group straight into a buffer registered with torch transport (`keep_in_registered_buffer`),
and the group's `RolloutGroupRef` is an `RDMARolloutGroupRef` saying where each rollout sits; a
trainer DP replica leader reads only the rollouts it trains on, all reads in flight together, and
rebuilds them (`read_rdma_rollout_groups`).

    registered buffer, every region 64-byte aligned, a tag before and after each:
    | tag | rollout 0 | tag | tag | rollout 1 | tag | ... | tag | image a | tag |
      rollout region = [pickle length | pickled (rollout without arrays, array layout) |
                        padding | each turn's arrays, in turn order, each 64-byte aligned]
      image region = the image file's bytes, once per distinct image the group shows
      tag = REGION_TAG: (group_id, the buffer allocation's generation), written by the worker,
            checked by the reader; every byte the worker doesn't write is zeroed, including
            [0:48) before region 0's tag, where an image file's head tag sits if the buffer held one
"""

from __future__ import annotations

import math
import operator
import pickle
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from torchtitan.rl.rollout.types import Rollout, RolloutGroup, turn_arrays
from torchtitan.rl.transport.torch_transport_rdma import REGION_TAG

if TYPE_CHECKING:
    from torchtitan.rl.transport.torch_transport_rdma import (
        RDMAByteBufferHandle,
        RDMAByteBuffers,
    )

# Every region, and every array in a rollout region, starts at a multiple of this many bytes.
_ALIGNMENT = 64
# What a rollout region starts with: the byte length of the pickled rollout and array layout
# after it.
_PICKLE_LENGTH = struct.Struct("<q")
# Regions closer than this (only alignment padding and tags between them) are read as one range.
_MERGE_GAP_BYTES = 64

# Where one turn array sits in its rollout's region: (the `RolloutTurn` field, `np.dtype.str`,
# shape, bytes from the start of the region's arrays), e.g.
# ("completion_token_ids", "<i4", (221,), 256). A tuple, not a dataclass: a leader unpickles one
# per array, and a dataclass unpickles through a Python-level `__setstate__`.
_ArrayLayout = tuple[str, str, tuple[int, ...], int]


def _align(offset: int) -> int:
    return -(-offset // _ALIGNMENT) * _ALIGNMENT


@dataclass(frozen=True, slots=True)
class _SerializedRolloutGroup:
    """A group's byte regions: one per rollout (its rollout and its arrays) and one per distinct
    image file, each a uint8 view (writable, so the rebuilt arrays are too)."""

    group_id: int
    rollout_ids: tuple[int, ...]
    rollout_regions: tuple[np.ndarray, ...]
    rollout_image_hashes: tuple[tuple[str, ...], ...]
    """Per rollout region: the `PromptImage.hash_value` of each image its turns show."""
    image_regions: dict[str, np.ndarray]


def _num_array_and_image_bytes(group: RolloutGroup) -> int:
    """The bytes of `group`'s turn arrays and of each distinct image file it shows: nearly all of
    its serialized size, known without pickling."""
    image_bytes = {
        image.hash_value: len(image.data)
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


def _serialize(
    group: RolloutGroup, *, allocate: Callable[[int], np.ndarray]
) -> _SerializedRolloutGroup:
    """`group`'s rollouts and image files in one uint8 buffer from `allocate(num_bytes)`, laid out
    as the module docstring shows; `_deserialize` rebuilds the rollouts.

    Each region pickles its rollout with `None` for every array (an empty array costs more to
    pickle and unpickle, and deserializing replaces it anyway); every `np.ndarray` field of a turn
    counts as an array, so per-token fields a feature adds (e.g. top-k logprobs) need no code here.
    The envs read each image file once per rollout, so a group of G rollouts holds G equal
    copies; the buffer keeps one per `hash_value`. The caller writes the tags. Every other byte
    up to the last tag is written, alignment padding as zeros: a buffer reused from a larger group
    could otherwise keep one of that group's tags in the padding, and a stale read of that group's
    region would pass the tag check with this group's bytes in its middle.
    """
    rollout_image_hashes = []
    # Per rollout: its region's start and length in the buffer, its pickled rollout, where its
    # arrays start in its region, and its arrays.
    rollout_payloads = []
    image_data: dict[str, bytes] = {}
    position = 0
    for rollout in group.rollouts:
        pickled_turns = []
        rollout_layout = []
        rollout_arrays = []
        num_array_bytes = 0
        for turn in rollout.turns:
            arrays = turn_arrays(turn)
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
            rollout_layout.append(tuple(turn_layout))
            rollout_arrays.append(arrays)
        pickled = pickle.dumps(
            (replace(rollout, turns=pickled_turns), tuple(rollout_layout)),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        arrays_offset = _align(_PICKLE_LENGTH.size + len(pickled))
        start = _align(position + REGION_TAG.size)
        position = start + arrays_offset + num_array_bytes + REGION_TAG.size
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
        start = _align(position + REGION_TAG.size)
        position = start + len(data) + REGION_TAG.size
        image_spans[hash_value] = start

    buffer = allocate(position)
    # (start, end) of every byte range written below or tagged by the caller; the rest is zeroed.
    written = []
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
        written += [
            (start - REGION_TAG.size, start + len(header)),
            (start + num_bytes, start + num_bytes + REGION_TAG.size),
        ]
        for turn_layout, arrays in zip(rollout_layout, rollout_arrays, strict=True):
            for name, _, _, offset in turn_layout:
                array = arrays[name]
                array_start = arrays_offset + offset
                written.append(
                    (start + array_start, start + array_start + array.nbytes)
                )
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
        written.append((start - REGION_TAG.size, start + len(data) + REGION_TAG.size))
    unwritten_start = 0
    for start, end in sorted(written):
        buffer[unwritten_start:start] = 0
        unwritten_start = end
    return _SerializedRolloutGroup(
        group_id=group.group_id,
        rollout_ids=tuple(rollout.rollout_id for rollout in group.rollouts),
        rollout_regions=tuple(rollout_regions),
        rollout_image_hashes=tuple(rollout_image_hashes),
        image_regions=image_regions,
    )


def _deserialize(serialized: _SerializedRolloutGroup) -> RolloutGroup:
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


@dataclass(frozen=True, slots=True)
class _Region:
    """A region of a group's registered buffer with its tags: `(group_id, generation)`, the
    region, then the same tag again, so a reader can tell the range still holds this group.

    The tags catch a read made after the buffer was reused for another group. They cannot catch a
    read racing a reuse (old tags, new region): only the release order rules that out (the
    controller releases a group after every read of its step finished)."""

    offset: int
    """Bytes from the start of the buffer, at the first tag."""

    num_bytes: int
    """Both tags and the region."""


@dataclass(frozen=True, slots=True)
class RDMARolloutGroupRef:
    """A `RolloutGroupRef` to a group that stays in its rollout worker's registered buffer: where
    each rollout's region and each image's region sit, so a DP replica leader reads exactly the
    rollouts it trains on and the images they show. Its size does not grow with the arrays: one
    buffer descriptor plus a few integers per rollout and image."""

    buffer: RDMAByteBufferHandle

    group_id: int

    rollout_ids: tuple[int, ...]
    """Each rollout region's `Rollout.rollout_id`."""

    rollout_regions: tuple[_Region, ...]

    rollout_image_hashes: tuple[tuple[str, ...], ...]
    """Per rollout region: the `PromptImage.hash_value` of each image its turns show."""

    image_regions: dict[str, _Region]

    @property
    def generation(self) -> int:
        """The buffer allocation's generation (`RDMAByteBufferHandle.generation`), so
        `(group_id, generation)` names one use of a pooled buffer."""
        return self.buffer.generation

    def regions(self) -> list[_Region]:
        return [*self.rollout_regions, *self.image_regions.values()]

    @property
    def num_bytes(self) -> int:
        """The bytes a reader of these rollouts and images reads."""
        return sum(region.num_bytes for region in self.regions())

    def select(self, rollout_ids: set[int]) -> RDMARolloutGroupRef:
        """Only the rollouts in `rollout_ids` (by `Rollout.rollout_id`) and the images they show:
        a group's rollouts can train on several DP replicas, and each leader reads its own."""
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
            rollout_regions=tuple(self.rollout_regions[index] for index in kept),
            rollout_image_hashes=tuple(
                self.rollout_image_hashes[index] for index in kept
            ),
            image_regions={
                hash_value: region
                for hash_value, region in self.image_regions.items()
                if hash_value in image_hashes
            },
        )


def keep_in_registered_buffer(
    group: RolloutGroup, *, buffers: RDMAByteBuffers, min_bytes: int
) -> RDMARolloutGroupRef | None:
    """Serialize `group` into one registered buffer from `buffers`, tag its regions with
    `(group_id, buffer.generation)` and return where they are, or None (nothing allocated or
    pickled) when its arrays and distinct image files hold fewer than `min_bytes`. The buffer
    stays allocated until the caller releases it (`RDMAByteBuffers.release(ref.buffer)`).

    Example:
        ref = keep_in_registered_buffer(group, buffers=buffers, min_bytes=1 << 20)
        # an RDMARolloutGroupRef, or None under 1 MiB
    """
    if _num_array_and_image_bytes(group) < min_bytes:
        return None
    registered: list[tuple[np.ndarray, RDMAByteBufferHandle]] = []

    def allocate(num_bytes: int) -> np.ndarray:
        tensor, buffer = buffers.allocate(num_bytes)
        registered.append((tensor.numpy(), buffer))
        return registered[-1][0]

    try:
        serialized = _serialize(group, allocate=allocate)
    except BaseException:
        # Return a buffer allocated before the failure to the pool.
        for _, buffer in registered:
            buffers.release(buffer)
        raise
    [(destination, buffer)] = registered
    tag = np.frombuffer(
        REGION_TAG.pack(group.group_id, buffer.generation), dtype=np.uint8
    )

    def tagged(region: np.ndarray) -> _Region:
        # A view into `destination` with a tag's bytes free on each side.
        start = region.ctypes.data - destination.ctypes.data
        end = start + region.nbytes
        destination[start - REGION_TAG.size : start] = tag
        destination[end : end + REGION_TAG.size] = tag
        return _Region(
            offset=start - REGION_TAG.size,
            num_bytes=region.nbytes + 2 * REGION_TAG.size,
        )

    return RDMARolloutGroupRef(
        buffer=buffer,
        group_id=group.group_id,
        rollout_ids=serialized.rollout_ids,
        rollout_regions=tuple(tagged(region) for region in serialized.rollout_regions),
        rollout_image_hashes=serialized.rollout_image_hashes,
        image_regions={
            hash_value: tagged(region)
            for hash_value, region in serialized.image_regions.items()
        },
    )


def read_rdma_rollout_groups(
    refs: list[RDMARolloutGroupRef], buffers: RDMAByteBuffers
) -> list[RolloutGroup]:
    """The rollouts `refs` name, read from their rollout workers into `buffers` (the reader's own
    registered buffers): every region of every group in one `buffers.read` call, adjacent regions
    merged into one range. Each group's arrays are views into what was read.

    Raises:
        RuntimeError: a region does not start and end with its group's `(group_id, generation)`,
            i.e. the buffer was released and reused before this read (a bug in the release order).
    """
    requests = [(ref.buffer, _merged_ranges(ref.regions())) for ref in refs]
    chunks_by_request = buffers.read(requests)
    groups = []
    for ref, (_, ranges), chunks in zip(refs, requests, chunks_by_request, strict=True):
        tag = REGION_TAG.pack(ref.group_id, ref.generation)

        def region_bytes(region: _Region) -> np.ndarray:
            # The merged range holding the region, then the region within it, without its tags.
            for (range_start, range_length), chunk in zip(ranges, chunks, strict=True):
                if range_start <= region.offset < range_start + range_length:
                    start = region.offset - range_start
                    data = chunk[start : start + region.num_bytes]
                    head = data[: REGION_TAG.size].tobytes()
                    tail = data[-REGION_TAG.size :].tobytes()
                    if head != tag or tail != tag:
                        raise RuntimeError(
                            f"Rollout group {ref.group_id} (generation "
                            f"{ref.generation}): bytes {region.offset}.."
                            f"{region.offset + region.num_bytes} of its buffer hold "
                            f"{REGION_TAG.unpack(head)} ... {REGION_TAG.unpack(tail)}, so "
                            "the rollout worker reused the buffer before this read."
                        )
                    return data[REGION_TAG.size : -REGION_TAG.size]
            raise AssertionError(f"region {region} is in no read range")

        groups.append(
            _deserialize(
                _SerializedRolloutGroup(
                    group_id=ref.group_id,
                    rollout_ids=ref.rollout_ids,
                    rollout_regions=tuple(
                        region_bytes(region) for region in ref.rollout_regions
                    ),
                    rollout_image_hashes=ref.rollout_image_hashes,
                    image_regions={
                        hash_value: region_bytes(region)
                        for hash_value, region in ref.image_regions.items()
                    },
                )
            )
        )
    return groups


def _merged_ranges(regions: Iterable[_Region]) -> list[tuple[int, int]]:
    """`(offset, num_bytes)` ranges covering `regions`, merging regions less than
    `_MERGE_GAP_BYTES` apart, so a leader that needs most of a group issues few reads."""
    ranges: list[list[int]] = []
    for region in sorted(regions, key=operator.attrgetter("offset")):
        end = region.offset + region.num_bytes
        if ranges and region.offset - ranges[-1][1] < _MERGE_GAP_BYTES:
            ranges[-1][1] = end
        else:
            ranges.append([region.offset, end])
    return [(start, end - start) for start, end in ranges]
