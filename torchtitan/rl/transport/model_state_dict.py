# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Moves the trainer's model state dict into the generators' prefetch buffers with
one-sided reads over a ``torch.distributed._transport`` backend.

See ``MODEL_STATE_DICT_TRANSPORT.md``.
"""

from __future__ import annotations

import gc
import math
import mmap
import os
import sys
import uuid
import weakref
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import torch

# TODO: torch.distributed._transport, torch.cuda._pin_memory_utils,
# torch.distributed.tensor._utils and placement_types._StridedShard are private
# upstream APIs; switch to public ones once they exist (no upstream issue yet).
import torch.cuda._pin_memory_utils as pin_memory_utils
from torch.distributed._transport import new_transport
from torch.distributed.tensor import DTensor, Partial
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import _StridedShard

from torchtitan.config import Configurable

# Byte alignment of each staged piece, so it can be viewed as any dtype.
_ALIGNMENT = 16

# Allowance on top of a rank's transfer time, for connection setup and scheduling.
_READ_TIMEOUT_BASE_S = 60.0


class TensorShard(NamedTuple):
    """A generator rank's box of one tensor and the dtype it receives it in."""

    offset: tuple[int, ...]
    """Global offset of the box."""
    shape: tuple[int, ...]
    """Shape of the box, i.e. of the rank's local tensor."""
    dtype: torch.dtype


class StagedPiece(NamedTuple):
    """The part of a generator rank's shard one trainer rank holds, and where that
    trainer rank stages it."""

    byte_offset: int
    """Offset in the trainer rank's staging buffer."""
    offset: tuple[int, ...]
    """Global offset of the piece."""
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TrainerSource:
    """What a generator rank needs to read one trainer rank's staging buffer."""

    pieces: list[dict[str, StagedPiece]]
    """``pieces[rank][key]``: the staged part of generator rank ``rank``'s shard of
    ``key``, for each key this trainer rank holds part of."""
    remote_buffer: Any
    """The staging buffer's ``torch.distributed._transport.RemoteBuffer``."""
    url: bytes


@dataclass(frozen=True, slots=True)
class GeneratorRankLayout:
    """Host, shared-memory capacity, and shard layout reported by one generator rank."""

    rank: int
    host: str
    shm_dev: int | None
    """Device id of ``/dev/shm`` (``os.stat('/dev/shm').st_dev``), or None if absent."""
    shm_free_bytes: int
    shards: dict[str, TensorShard]


@dataclass(frozen=True, slots=True)
class SharedHostBuffer:
    """Host-local POSIX shared-memory prefetch buffer shared by co-located replicas."""

    path: str
    """Path under ``/dev/shm`` until unlinked after every follower attaches."""
    nbytes: int
    """Total byte length of the mapped region."""
    key_offsets: dict[str, int]
    """Aligned byte offset of each key's tensor view inside the mapped region."""
    packed_pieces: dict[str, list[_PackedPiece]]
    """Unpack plan for non-contiguous keys, shared directly with followers."""


@dataclass(frozen=True, slots=True)
class HostSharedPlan:
    """Host-local sharing plan across generator replicas."""

    prefetch_leaders: dict[int, int]
    """Follower generator index -> its co-located leader generator index."""
    rdma_reader_indices: dict[int, int]
    """Dense RDMA reader index ``0..N_readers-1`` for every leader/standalone generator."""
    skipped_low_shm_groups: tuple[tuple[int, ...], ...]
    """Co-located generator groups kept on private buffers due to low ``/dev/shm`` space."""


class _Read(NamedTuple):
    source: int
    """Index of the trainer rank in the generator's sources."""
    byte_offset: int
    """Offset in the trainer rank's staging buffer."""
    nbytes: int
    key: str
    local_byte_offset: int
    """Offset in the generator's prefetch buffer of ``key``."""


class _PackedPiece(NamedTuple):
    """A piece read whole into a packed prefetch buffer, and where it goes in the
    generator rank's shard."""

    index: tuple[slice, ...]
    """The piece's index in the shard."""
    offset: int
    """Element offset in the prefetch buffer."""
    shape: tuple[int, ...]


def _global_offset_and_local_shape(
    tensor: torch.Tensor,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Global offset and shape of this rank's local part of ``tensor``."""
    if not isinstance(tensor, DTensor):
        return (0,) * tensor.ndim, tuple(tensor.shape)
    placements = tensor.placements
    for p in placements:
        if isinstance(p, Partial):
            raise ValueError(f"Partial placements are unsupported: {placements}")
        # An uneven strided shard is not one contiguous box.
        if isinstance(p, _StridedShard) and tensor.shape[p.dim] % p.split_factor:
            raise ValueError(
                f"Uneven {p} of a tensor of shape {tuple(tensor.shape)} is unsupported"
            )
    shape, offset = compute_local_shape_and_global_offset(
        tensor.shape, tensor.device_mesh, placements
    )
    return tuple(offset), tuple(shape)


def _pinned_buffer(nbytes: int) -> torch.Tensor:
    """A pinned CPU byte buffer, pageable without an accelerator."""
    if not torch.cuda.is_available():
        return torch.empty(
            nbytes, dtype=torch.uint8, pin_memory=torch.accelerator.is_available()
        )
    # TODO: switch to a device-agnostic API once one exists. Unlike
    # pin_memory=True, this does not round the buffer up to a power of two.
    buffer = torch.empty(nbytes, dtype=torch.uint8)
    pin_memory_utils.pin_memory(buffer.data_ptr(), buffer.nbytes)
    weakref.finalize(buffer, pin_memory_utils.unpin_memory, buffer.data_ptr())
    return buffer


class _PinnedMmap(mmap.mmap):
    """An ``mmap`` subclass that unpins its mapping before CPython ``munmap``s it.

    ``torch.frombuffer`` retains a reference to this object on ``StorageImpl``'s C++
    deleter, so every tensor view into the buffer keeps the mapping alive and pinned
    until the last view is released, avoiding use-after-free on teardown.
    """

    _pinned_ptr: int | None = None
    _unpin: Any = None
    _is_finalizing = staticmethod(sys.is_finalizing)

    def close(self) -> None:
        ptr = self._pinned_ptr
        self._pinned_ptr = None
        if ptr is not None and not self._is_finalizing():
            self._unpin(ptr)
        super().close()

    def __del__(self) -> None:
        if not self.closed:
            self.close()


def _pin_shared_mmap(mm: _PinnedMmap, buffer: torch.Tensor) -> None:
    """Pin a ``/dev/shm`` mapping for DMA after transport memory registration."""
    if torch.cuda.is_available():
        ptr = buffer.data_ptr()
        pin_memory_utils.pin_memory(ptr, buffer.nbytes)
        mm._pinned_ptr = ptr
        mm._unpin = pin_memory_utils.unpin_memory


def _map_shared_buffer(
    *, path: str, nbytes: int, create: bool
) -> tuple[torch.Tensor, _PinnedMmap]:
    """Create or attach to a ``/dev/shm`` byte buffer without pinning yet."""
    size = max(nbytes, 1)
    mm: _PinnedMmap | None = None
    created = False
    try:
        if create:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            created = True
            try:
                os.posix_fallocate(fd, 0, size)
                mm = _PinnedMmap(fd, size, access=mmap.ACCESS_WRITE)
            finally:
                os.close(fd)
        else:
            fd = os.open(path, os.O_RDWR)
            try:
                mm = _PinnedMmap(fd, size, access=mmap.ACCESS_WRITE)
            finally:
                os.close(fd)
        return torch.frombuffer(mm, dtype=torch.uint8), mm
    except BaseException:
        if mm is not None and not mm.closed:
            mm.close()
        if created:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        raise


def _shared_buffer_views(
    shared_buffer: torch.Tensor,
    layout: dict[str, TensorShard],
    key_offsets: dict[str, int],
) -> dict[str, torch.Tensor]:
    """Build typed tensor views into ``shared_buffer`` matching ``layout``."""
    views: dict[str, torch.Tensor] = {}
    for key, shard in layout.items():
        nbytes = math.prod(shard.shape) * shard.dtype.itemsize
        if nbytes == 0:
            views[key] = torch.empty(shard.shape, dtype=shard.dtype)
            continue
        start = key_offsets[key]
        views[key] = (
            shared_buffer[start : start + nbytes].view(shard.dtype).view(shard.shape)
        )
    return views


def _build_packed_views(
    locals_: dict[str, torch.Tensor],
    packed: dict[str, list[_PackedPiece]],
) -> dict[str, list[tuple[tuple[slice, ...], torch.Tensor]]]:
    """Build unpack views for non-contiguous keys in ``packed``."""
    return {
        key: [
            (
                p.index,
                locals_[key][p.offset : p.offset + math.prod(p.shape)].view(p.shape),
            )
            for p in pieces
        ]
        for key, pieces in packed.items()
    }


def _release_per_process_prefetch_buffers(
    prefetched_model_state_dict: dict[str, torch.Tensor],
) -> None:
    """Drop per-process prefetch buffers and flush PyTorch's host allocator cache."""
    prefetched_model_state_dict.clear()
    gc.collect()
    # TODO: replace private torch._C._host_emptyCache() once PyTorch exposes a public
    # API (no upstream issue yet) or once ModelStateDictLoader defers buffer allocation.
    empty_host_cache = getattr(torch._C, "_host_emptyCache", None)
    if empty_host_cache is not None and torch.cuda.is_available():
        empty_host_cache()


def _shared_buffer_layout(
    layout: dict[str, TensorShard],
) -> tuple[dict[str, int], int]:
    """Compute aligned offsets and total bytes needed for ``layout`` in a shared buffer."""
    key_offsets: dict[str, int] = {}
    nbytes = 0
    for key, shard in layout.items():
        size = math.prod(shard.shape) * shard.dtype.itemsize
        if size == 0:
            continue
        key_offsets[key] = nbytes
        nbytes += -(-size // _ALIGNMENT) * _ALIGNMENT
    return key_offsets, nbytes


# Reserve 256 MiB of /dev/shm headroom for NCCL SHM channels and transient files.
_SHM_HEADROOM_BYTES = 256 * 1024 * 1024


def plan_host_shared_buffers(
    per_generator_layouts: list[list[GeneratorRankLayout]],
    generator_rank_layouts: list[dict[str, TensorShard]],
) -> HostSharedPlan:
    """Group co-located generator replicas sharing ``(host, shm_dev)`` for 1x RDMA pull.

    Assigns dense RDMA reader indices ``0..N_readers-1`` to leaders and standalone
    generators so HSDP round-robin spreads evenly across trainer replicas even when
    ``replicas_per_host`` divides ``dp_replicate``.
    """
    rank_nbytes = [
        _shared_buffer_layout(layout)[1] for layout in generator_rank_layouts
    ]
    total_gen_nbytes = sum(rank_nbytes)
    host_groups: dict[tuple[tuple[int, str, int], ...], list[int]] = {}
    shm_free_by_mount: dict[tuple[str, int], int] = {}
    for gen_idx, rows in enumerate(per_generator_layouts):
        if any(row.shm_dev is None for row in rows):
            continue
        host_sig = tuple(
            sorted(
                (row.rank, row.host, row.shm_dev)
                for row in rows
                if row.shm_dev is not None
            )
        )
        host_groups.setdefault(host_sig, []).append(gen_idx)
        for row in rows:
            assert row.shm_dev is not None
            mount = (row.host, row.shm_dev)
            shm_free_by_mount[mount] = min(
                shm_free_by_mount.get(mount, row.shm_free_bytes), row.shm_free_bytes
            )

    prefetch_leaders: dict[int, int] = {}
    planned_by_mount: dict[tuple[str, int], int] = {}
    skipped_low_shm: list[tuple[int, ...]] = []
    if total_gen_nbytes > 0:
        for host_sig, gen_indices in host_groups.items():
            if len(gen_indices) <= 1:
                continue
            needed_by_mount: dict[tuple[str, int], int] = {}
            for rank, host, shm_dev in host_sig:
                mount = (host, shm_dev)
                needed_by_mount[mount] = (
                    needed_by_mount.get(mount, 0) + rank_nbytes[rank]
                )
            fits = all(
                planned_by_mount.get(mount, 0) + needed + _SHM_HEADROOM_BYTES
                <= shm_free_by_mount.get(mount, 0)
                for mount, needed in needed_by_mount.items()
            )
            if not fits:
                skipped_low_shm.append(tuple(gen_indices))
                continue
            for mount, needed in needed_by_mount.items():
                planned_by_mount[mount] = planned_by_mount.get(mount, 0) + needed
            leader = gen_indices[0]
            for follower in gen_indices[1:]:
                prefetch_leaders[follower] = leader

    rdma_reader_indices = {
        gen_idx: reader_idx
        for reader_idx, gen_idx in enumerate(
            idx
            for idx in range(len(per_generator_layouts))
            if idx not in prefetch_leaders
        )
    }
    return HostSharedPlan(
        prefetch_leaders=prefetch_leaders,
        rdma_reader_indices=rdma_reader_indices,
        skipped_low_shm_groups=tuple(skipped_low_shm),
    )


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def shard_layout(state_dict: dict[str, torch.Tensor]) -> dict[str, TensorShard]:
    """The layout of a generator rank's state dict, in its key order."""
    return {
        key: TensorShard(*_global_offset_and_local_shape(tensor), tensor.dtype)
        for key, tensor in state_dict.items()
    }


def shared_rank_layouts(
    generator_layouts: list[list[tuple[int, dict[str, TensorShard]]]],
) -> list[dict[str, TensorShard]]:
    """The ``shard_layout`` of each generator rank, in rank order.

    The trainer stages one copy that every generator reads, so every generator
    must have the same layout.

    Args:
        generator_layouts: Each generator's ``(rank, shard_layout)`` pairs, in any
            order.

    Raises:
        ValueError: if the generators' layouts differ.
    """
    layouts = []
    for pairs in generator_layouts:
        by_rank = dict(pairs)
        layouts.append([by_rank[rank] for rank in range(len(by_rank))])
    if any(layout != layouts[0] for layout in layouts[1:]):
        raise ValueError("the generators' model state dict layouts differ")
    return layouts[0]


def _staged_pieces(
    trainer_boxes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]],
    generator_rank_layouts: list[dict[str, TensorShard]],
) -> tuple[list[dict[str, StagedPiece]], int]:
    """Lay out a trainer rank's staging buffer: for each generator rank in order, the
    intersection of each of its boxes with the trainer rank's, in its key order.
    Generator ranks that receive the same piece (e.g. a tensor replicated over TP)
    share one copy.

    Returns the pieces per generator rank and the buffer size in bytes.
    """
    nbytes = 0
    pieces = []
    byte_offsets: dict[tuple, int] = {}
    for layout in generator_rank_layouts:
        rank_pieces = {}
        for key, shard in layout.items():
            if key not in trainer_boxes:
                continue
            trainer_offset, trainer_shape = trainer_boxes[key]
            lo = [max(a, b) for a, b in zip(trainer_offset, shard.offset)]
            hi = [
                min(a + n, b + m)
                for a, n, b, m in zip(
                    trainer_offset, trainer_shape, shard.offset, shard.shape
                )
            ]
            if any(h <= low for low, h in zip(lo, hi)):
                continue
            shape = tuple(h - low for low, h in zip(lo, hi))
            byte_offset = byte_offsets.setdefault((key, tuple(lo), shape), nbytes)
            rank_pieces[key] = StagedPiece(byte_offset, tuple(lo), shape)
            if byte_offset == nbytes:
                size = math.prod(shape) * shard.dtype.itemsize
                nbytes += -(-size // _ALIGNMENT) * _ALIGNMENT
        pieces.append(rank_pieces)
    return pieces, nbytes


def _check_disjoint(
    key: str, boxes: list[tuple[tuple[int, ...], tuple[int, ...]]]
) -> None:
    """Raise if any two ``(offset, shape)`` boxes overlap."""
    boxes = sorted(boxes)
    for i, (offset, shape) in enumerate(boxes):
        for other_offset, other_shape in boxes[i + 1 :]:
            # Sorted by offset: later boxes start past this one on dim 0.
            if other_offset[0] >= offset[0] + shape[0]:
                break
            if all(
                o < so + m and so < o + n
                for o, n, so, m in zip(offset, shape, other_offset, other_shape)
            ):
                raise ValueError(f"{key}: the trainer stages overlapping pieces")


def _plan_reads(
    sources: list[TrainerSource],
    layout: dict[str, TensorShard],
    *,
    rank: int,
    generator_index: int,
) -> tuple[list[_Read], dict[str, list[_PackedPiece]]]:
    """Plan the reads that fill generator rank ``rank``'s shards from the trainer.

    Each staged piece is read whole, into the key's prefetch buffer at the next
    offset in offset order. If every piece is one contiguous run of the shard,
    that is where it belongs; otherwise the key's buffer is packed and is copied
    into the shard piece by piece on load. E.g. a ``[8, 6]`` shard covered by
    ``[2, 6]`` row pieces is read in place; covered by ``[8, 3]`` column pieces,
    it is packed.

    When several trainer ranks stage the same piece (e.g. HSDP), generator ranks
    are spread across them round-robin, by generator then rank.

    Returns the reads and the pieces of each packed key.

    Raises:
        ValueError: if the trainer does not cover a shard exactly once.
    """
    # Index of this rank across every generator's ranks.
    spread_index = generator_index * len(sources[0].pieces) + rank
    reads = []
    packed = {}
    for key, shard in layout.items():
        # (offset, shape) -> the trainer ranks staging that piece.
        stagers: dict[tuple, list[tuple[int, StagedPiece]]] = {}
        for i, source in enumerate(sources):
            piece = source.pieces[rank].get(key)
            if piece is not None:
                stagers.setdefault((piece.offset, piece.shape), []).append((i, piece))

        _check_disjoint(key, list(stagers))
        pieces = []
        offset = 0
        contiguous = True
        for _, piece_stagers in sorted(stagers.items()):
            source, piece = piece_stagers[spread_index % len(piece_stagers)]
            if any(
                o < so or o + n > so + m
                for o, n, so, m in zip(
                    piece.offset, piece.shape, shard.offset, shard.shape
                )
            ):
                raise ValueError(
                    f"{key}: a staged piece is outside the generator shard"
                )
            numel = math.prod(piece.shape)
            reads.append(
                _Read(
                    source,
                    piece.byte_offset,
                    numel * shard.dtype.itemsize,
                    key,
                    offset * shard.dtype.itemsize,
                )
            )
            pieces.append(
                _PackedPiece(
                    tuple(
                        slice(o - so, o - so + n)
                        for o, so, n in zip(piece.offset, shard.offset, piece.shape)
                    ),
                    offset,
                    piece.shape,
                )
            )
            offset += numel
            # Contiguous iff size 1 on every dim before the last one narrower
            # than the shard.
            dim = max(
                (d for d, (n, m) in enumerate(zip(piece.shape, shard.shape)) if n != m),
                default=0,
            )
            contiguous = contiguous and math.prod(piece.shape[:dim]) == 1
        if offset != math.prod(shard.shape):
            raise ValueError(
                f"{key}: the trainer covers {offset} of the generator shard's "
                f"{math.prod(shard.shape)} elements"
            )
        if not contiguous:
            packed[key] = pieces
    return reads, packed


class ModelStateDictTransport(Configurable):
    """Moves the model state dict from the trainer into the generators' prefetched
    model state dicts.

    The trainer and every generator rank each build one. The trainer stages its
    shards, cast to the generators' dtypes, in one registered pinned CPU buffer laid
    out per generator rank; each generator rank reads its pieces from every trainer
    rank directly into its own registered prefetch buffers.

    Trainer: ``register_trainer_source`` once, then ``stage`` per push.
    Generator: ``connect_generator`` once, then ``read`` per prefetch and
    ``copy_prefetched_`` per load.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        backend: Literal["mooncake", "nixl"] = "nixl"
        """The ``torch.distributed._transport`` backend."""

        min_read_bytes_per_s: float = 100e6
        """Slowest per-rank read speed that counts as progress: a rank's reads raise after 60s plus
        the time its bytes take at this speed. 100MB/s lets hundreds of ranks share one RDMA NIC."""

    def __init__(self, config: Config):
        self._backend = config.backend
        # Lazily constructed on trainer/leader/standalone paths so host-shared
        # followers never open unused RDMA/UCX NIC contexts.
        self._transport: Any | None = None
        self._min_read_bytes_per_s = config.min_read_bytes_per_s
        # Trainer: the staging buffer and, per key with pieces on this rank, the
        # dtype it is staged in and a (local index, staging view) per piece.
        self._staging: torch.Tensor | None = None
        self._staging_plan: dict[
            str, tuple[torch.dtype, list[tuple[tuple[slice, ...], torch.Tensor]]]
        ] = {}
        # Generator: (local view, remote buffer) per read, or None until connected;
        # the prefetch buffers; and (shard index, packed view) per piece of each
        # packed key.
        self._reads: list[tuple[Any, Any]] | None = None
        self._prefetched: dict[str, torch.Tensor] = {}
        self._packed: dict[str, list[tuple[tuple[slice, ...], torch.Tensor]]] = {}
        # Host-local shared prefetch buffer state (kept alive for tensor views).
        self._shared_buffer: torch.Tensor | None = None
        self._shared_path: str | None = None
        # Seconds to wait for the reads, which connect_generator sets from their bytes.
        self._read_timeout_s = _READ_TIMEOUT_BASE_S

    def _get_transport(self) -> Any:
        if self._transport is None:
            self._transport = new_transport(self._backend)
        return self._transport

    def register_trainer_source(
        self,
        model_state_dict: dict[str, torch.Tensor],
        *,
        generator_rank_layouts: list[dict[str, TensorShard]],
        transfer_dtype: torch.dtype | None,
        preserve_dtype_keys: frozenset[str],
    ) -> TrainerSource:
        """Allocate and register this trainer rank's staging buffer for the generator
        ranks' layouts, which every generator shares.

        Args:
            model_state_dict: This trainer rank's model state dict.
            generator_rank_layouts: ``shard_layout`` of each rank of a generator,
                in rank order.
            transfer_dtype: The dtype parameters are sent in, or None for their own.
            preserve_dtype_keys: Keys sent in their own dtype.

        Raises:
            ValueError: if a generator receives a key in a dtype other than the
                trainer sends it in.
        """
        dtypes = {}
        boxes = {}
        for key, tensor in model_state_dict.items():
            if not any(key in layout for layout in generator_rank_layouts):
                continue
            dtypes[key] = (
                tensor.dtype
                if transfer_dtype is None or key in preserve_dtype_keys
                else transfer_dtype
            )
            for layout in generator_rank_layouts:
                if key in layout and layout[key].dtype != dtypes[key]:
                    raise ValueError(
                        f"{key}: the trainer sends {dtypes[key]}, the generator "
                        f"receives {layout[key].dtype}"
                    )
            boxes[key] = _global_offset_and_local_shape(tensor)

        pieces, nbytes = _staged_pieces(boxes, generator_rank_layouts)
        staging = _pinned_buffer(max(nbytes, 1))
        transport = self._get_transport()
        memory = transport.register_memory(staging)
        self._staging_plan = {}
        copied = set()
        for rank_pieces in pieces:
            for key, piece in rank_pieces.items():
                if piece.byte_offset in copied:
                    continue
                copied.add(piece.byte_offset)
                dtype = dtypes[key]
                start = piece.byte_offset
                end = start + math.prod(piece.shape) * dtype.itemsize
                index = tuple(
                    slice(o - to, o - to + n)
                    for o, to, n in zip(piece.offset, boxes[key][0], piece.shape)
                )
                view = staging[start:end].view(dtype).view(piece.shape)
                self._staging_plan.setdefault(key, (dtype, []))[1].append((index, view))
        self._staging = staging
        return TrainerSource(pieces, memory.to_remote_buffer(), transport.bind())

    def stage(self, model_state_dict: dict[str, torch.Tensor]) -> None:
        """Cast this trainer rank's shards and copy them into the staging buffer.

        The copies are asynchronous; synchronize the current stream before
        generators read.
        """
        with torch.no_grad():
            for key, (dtype, copies) in self._staging_plan.items():
                # Cast on the device: a casting device-to-host copy_ goes through
                # a pageable temporary and casts on the CPU.
                local = _local(model_state_dict[key]).to(dtype)
                for index, view in copies:
                    view.copy_(local[index], non_blocking=True)

    def connect_generator(
        self,
        prefetched_model_state_dict: dict[str, torch.Tensor],
        *,
        sources: list[TrainerSource],
        rank: int,
        generator_index: int,
        share_on_host: bool = False,
    ) -> SharedHostBuffer | None:
        """Register this generator rank's prefetch buffers, connect to every trainer
        rank and plan the reads.

        When ``share_on_host`` is True, allocates one ``/dev/shm`` pinned buffer for
        this ``(host, rank)`` and returns its descriptor so co-located followers can
        attach via ``attach_shared_host_buffer`` with zero cross-host reads. During
        startup, ``ModelStateDictLoader`` briefly holds its initial per-process
        buffers until this method drops them and flushes the host allocator cache.

        Args:
            prefetched_model_state_dict: The buffers ``read`` fills, whose
                ``shard_layout`` the trainer staged for. Packed keys hold
                their pieces out of place; load them with ``copy_prefetched_``.
            sources: Every trainer rank's ``register_trainer_source`` result.
            rank: This rank within its generator.
            generator_index: Dense RDMA reader index of this generator (for HSDP
                round-robin spread across trainer replicas).
            share_on_host: If True, allocate and register a host-shared ``/dev/shm``
                pinned buffer and return its ``SharedHostBuffer`` descriptor.
        """
        layout = shard_layout(prefetched_model_state_dict)
        reads, packed = _plan_reads(
            sources,
            layout,
            rank=rank,
            generator_index=generator_index,
        )
        transport = self._get_transport()
        for source in sources:
            transport.connect(source.url)

        created_shared: SharedHostBuffer | None = None
        if share_on_host:
            key_offsets, nbytes = _shared_buffer_layout(layout)
            shm_path = f"/dev/shm/torchtitan_msd_{uuid.uuid4().hex}"
            shared_buf, mm = _map_shared_buffer(
                path=shm_path, nbytes=nbytes, create=True
            )
            self._shared_path = shm_path
            try:
                views = _shared_buffer_views(shared_buf, layout, key_offsets)
                locals_ = {key: tensor.view(-1) for key, tensor in views.items()}
                # Register with the RDMA backend before pinning (avoids Mooncake/ROCm
                # stalls on already-pinned >= 4 GiB buffers, kvcache-ai/Mooncake#6475).
                if reads:
                    memory = transport.register_memory(shared_buf)
                    self._reads = [
                        (
                            memory.to_mutable_view(
                                key_offsets[r.key] + r.local_byte_offset, r.nbytes
                            ),
                            sources[r.source].remote_buffer.slice(
                                r.byte_offset, r.nbytes
                            ),
                        )
                        for r in reads
                    ]
                else:
                    self._reads = []
                _pin_shared_mmap(mm, shared_buf)
                self._packed = _build_packed_views(locals_, packed)
                self._shared_buffer = shared_buf
                self._prefetched = views
                _release_per_process_prefetch_buffers(prefetched_model_state_dict)
            except BaseException:
                self.unlink_shared_buffer()
                raise
            created_shared = SharedHostBuffer(
                path=shm_path,
                nbytes=nbytes,
                key_offsets=key_offsets,
                packed_pieces=packed,
            )
        else:
            locals_ = {
                key: _local(tensor).view(-1)
                for key, tensor in prefetched_model_state_dict.items()
            }
            # Only keys with reads: backends reject registering empty tensors.
            memories = {
                key: transport.register_memory(locals_[key])
                for key in {r.key for r in reads}
            }
            self._reads = [
                (
                    memories[r.key].to_mutable_view(r.local_byte_offset, r.nbytes),
                    sources[r.source].remote_buffer.slice(r.byte_offset, r.nbytes),
                )
                for r in reads
            ]
            self._prefetched = prefetched_model_state_dict
            self._packed = _build_packed_views(locals_, packed)

        self._read_timeout_s = (
            _READ_TIMEOUT_BASE_S
            + sum(r.nbytes for r in reads) / self._min_read_bytes_per_s
        )
        return created_shared

    def attach_shared_host_buffer(
        self,
        prefetched_model_state_dict: dict[str, torch.Tensor],
        *,
        shared_host_buffer: SharedHostBuffer,
    ) -> None:
        """Attach a co-located follower rank to its host leader's ``/dev/shm`` buffer.

        Opens no RDMA/UCX transport context and issues zero cross-host reads.
        """
        layout = shard_layout(prefetched_model_state_dict)
        shared_buf, mm = _map_shared_buffer(
            path=shared_host_buffer.path,
            nbytes=shared_host_buffer.nbytes,
            create=False,
        )
        _pin_shared_mmap(mm, shared_buf)
        views = _shared_buffer_views(shared_buf, layout, shared_host_buffer.key_offsets)
        locals_ = {key: tensor.view(-1) for key, tensor in views.items()}
        self._shared_buffer = shared_buf
        self._reads = []
        self._prefetched = views
        self._packed = _build_packed_views(locals_, shared_host_buffer.packed_pieces)
        _release_per_process_prefetch_buffers(prefetched_model_state_dict)

    def unlink_shared_buffer(self) -> None:
        """Unlink the ``/dev/shm`` path after all followers have mapped it."""
        path = self._shared_path
        self._shared_path = None
        if path is not None:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    async def read(self) -> None:
        """Fill the prefetch buffers from the trainer's staging buffers.

        A timeout leaves the transfers in flight: the prefetch buffers are
        undefined and the job must restart.
        """
        assert self._reads is not None, "connect_generator must be called first"
        if not self._reads:
            return
        await self._get_transport().read_batch_async(
            self._reads, timeout=self._read_timeout_s
        )

    def copy_prefetched_(self, state_dict: dict[str, torch.Tensor]) -> Iterable[str]:
        """Copy ``state_dict`` in place from the prefetch buffers, unpacking packed
        keys. Returns its keys."""
        unpacked = False
        with torch.no_grad():
            for key, tensor in state_dict.items():
                pieces = self._packed.get(key)
                if pieces is None:
                    tensor.copy_(self._prefetched[key])
                    continue
                unpacked = True
                local = _local(tensor)
                for index, view in pieces:
                    local[index].copy_(view, non_blocking=True)
        # Packed copies are async; finish them before the next read reuses
        # the prefetch buffers.
        if unpacked and torch.accelerator.is_available():
            torch.accelerator.current_stream().synchronize()
        return state_dict.keys()
