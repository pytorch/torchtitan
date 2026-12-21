# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Moves the trainer's model state dict into the generators' prefetch buffers or
GPU weights with one-sided reads over a ``torch.distributed._transport`` backend.

See ``MODEL_STATE_DICT_TRANSPORT.md``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import weakref
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import torch

# TODO: torch.distributed._transport, torch.cuda._pin_memory_utils,
# torch.distributed.tensor._utils, placement_types._StridedShard and DTensor's
# constructor are private upstream APIs; switch to public ones once they exist
# (no upstream issue yet).
import torch.cuda._pin_memory_utils as pin_memory_utils
from torch.distributed._transport import new_transport
from torch.distributed.tensor import DTensor, Partial
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import _StridedShard

from torchtitan.config import Configurable
from torchtitan.rl.transport._double_buffered_reader import (
    DoubleBufferedReader,
    RemoteRead,
)
from torchtitan.tools.utils import get_visible_devices_env_var, round_up

logger = logging.getLogger(__name__)

# Byte alignment of each staged piece and prefetch buffer, so it can be viewed as
# any dtype.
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


class Read(NamedTuple):
    source: int
    """Index of the trainer rank in the generator's sources."""
    byte_offset: int
    """Offset in the trainer rank's staging buffer."""
    nbytes: int
    key: str
    local_byte_offset: int
    """Offset in the generator's prefetch buffer of ``key``."""
    index: tuple[slice, ...]
    """The piece's index in the generator rank's shard of ``key``."""
    shape: tuple[int, ...]


class StagingCopy(NamedTuple):
    """Copy a trainer-local tensor slice into its view of the staging buffer."""

    key: str
    """State dict key of the source tensor."""
    local_index: tuple[slice, ...]
    """Slice within the trainer rank's local tensor, not the global tensor."""
    byte_offset: int
    """Start of the view in the trainer's staging buffer, in bytes."""
    view: torch.Tensor
    """Destination view with the piece's shape and transfer dtype."""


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


def pinned_buffer(numel: int, *, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
    """An owning pinned CPU tensor, pageable without an accelerator."""
    if not torch.cuda.is_available():
        return torch.empty(
            numel,
            dtype=dtype,
            device="cpu",
            pin_memory=torch.accelerator.is_available(),
        )
    # TODO: switch to a device-agnostic API once one exists. Unlike
    # pin_memory=True, this does not round the buffer up to a power of two.
    buffer = torch.empty(numel, dtype=dtype, device="cpu")
    pin_memory_utils.pin_memory(buffer.data_ptr(), buffer.nbytes)
    # On the storage, not the tensor: views of the buffer can outlive it.
    weakref.finalize(
        buffer.untyped_storage(), pin_memory_utils.unpin_memory, buffer.data_ptr()
    )
    return buffer


def local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def prefetch_buffers(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Uninitialized pinned CPU tensors shaped like ``state_dict``'s local tensors, for a
    generator rank's prefetches to fill. A DTensor's buffer is a DTensor with its spec.

    They are views of one pinned buffer, which ``connect_generator`` registers once:
    registering hundreds of keys one by one can take tens of seconds on some backends
    (Mooncake).
    """
    locals_ = {key: local_tensor(tensor) for key, tensor in state_dict.items()}
    offsets = {}
    nbytes = 0
    for key, local in locals_.items():
        offsets[key] = nbytes
        nbytes += round_up(local.nbytes, _ALIGNMENT)
    buffer = pinned_buffer(max(nbytes, 1))
    buffers = {}
    for key, tensor in state_dict.items():
        local = locals_[key]
        start = offsets[key]
        view = buffer[start : start + local.nbytes].view(local.dtype).view(local.shape)
        # Not DTensor.from_local: it moves the local tensor to the mesh's device.
        buffers[key] = (
            DTensor(view, tensor._spec, requires_grad=False)
            if isinstance(tensor, DTensor)
            else view
        )
    return buffers


def _packed_views(
    reads: list[Read], packed: set[str], flat: dict[str, torch.Tensor]
) -> dict[str, list[tuple[tuple[slice, ...], torch.Tensor]]]:
    """The pieces of each ``packed`` key in ``flat`` as (index in the shard, view
    of ``flat[key]``), from the key's ``reads``.

    E.g. a ``[2, 4]`` shard made of two ``[2, 2]`` column pieces, stored one after
    the other in ``flat``::

        flat:  [a a a a b b b b]
        shard: [a a b b]
               [a a b b]

        -> [(shard[:, 0:2], flat[0:4] as 2x2), (shard[:, 2:4], flat[4:8] as 2x2)]
    """
    views: dict[str, list[tuple[tuple[slice, ...], torch.Tensor]]] = {}
    for r in reads:
        if r.key in packed and r.key in flat:
            start = r.local_byte_offset // flat[r.key].element_size()
            piece = flat[r.key][start : start + math.prod(r.shape)].view(r.shape)
            views.setdefault(r.key, []).append((r.index, piece))
    return views


def _copy_staged_(
    state_dict: dict[str, torch.Tensor],
    staged: dict[str, torch.Tensor],
    packed: dict[str, list[tuple[tuple[slice, ...], torch.Tensor]]],
) -> bool:
    """Copy ``state_dict`` in place from ``staged``, unpacking ``packed`` keys from
    their pieces. Returns whether any key was unpacked, with non-blocking copies.

    E.g. for the shard in ``_packed_views``: ``shard[:, 0:2] = flat[0:4]`` and
    ``shard[:, 2:4] = flat[4:8]``. A key that is not packed is copied whole.
    """
    unpacked = False
    with torch.no_grad():
        for key, tensor in state_dict.items():
            pieces = packed.get(key)
            if pieces is None:
                local_tensor(tensor).copy_(local_tensor(staged[key]))
                continue
            unpacked = True
            local = local_tensor(tensor)
            for index, view in pieces:
                local[index].copy_(view, non_blocking=True)
    return unpacked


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
) -> tuple[list[Read], set[str]]:
    """Plan the reads that fill generator rank ``rank``'s shards from the trainer.

    Each staged piece is read whole, into the key's prefetch buffer at the next
    offset in offset order. If every piece is one contiguous run of the shard,
    that is where it belongs; otherwise the key's buffer is packed and is copied
    into the shard piece by piece on load. E.g. a ``[8, 6]`` shard covered by
    ``[2, 6]`` row pieces is read in place; covered by ``[8, 3]`` column pieces,
    it is packed.

    When several trainer ranks stage the same piece (e.g. HSDP), generator ranks
    are spread across them round-robin, by generator then rank.

    Returns the reads and the packed keys.

    Raises:
        ValueError: if the trainer does not cover a shard exactly once.
    """
    # Index of this rank across every generator's ranks.
    spread_index = generator_index * len(sources[0].pieces) + rank
    reads = []
    packed = set()
    for key, shard in layout.items():
        # (offset, shape) -> the trainer ranks staging that piece.
        stagers: dict[tuple, list[tuple[int, StagedPiece]]] = {}
        for i, source in enumerate(sources):
            piece = source.pieces[rank].get(key)
            if piece is not None:
                stagers.setdefault((piece.offset, piece.shape), []).append((i, piece))

        _check_disjoint(key, list(stagers))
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
            index = tuple(
                slice(o - so, o - so + n)
                for o, so, n in zip(piece.offset, shard.offset, piece.shape)
            )
            reads.append(
                Read(
                    source,
                    piece.byte_offset,
                    numel * shard.dtype.itemsize,
                    key,
                    offset * shard.dtype.itemsize,
                    index,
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
            packed.add(key)
    return reads, packed


class ModelStateDictTransport(Configurable):
    """Moves the model state dict from the trainer into the generators' prefetched
    model state dicts.

    The trainer and every generator rank each build one. The trainer stages its
    shards, cast to the generators' dtypes, in one registered pinned CPU buffer laid
    out per generator rank; each generator rank reads its pieces from every trainer
    rank directly into its own registered prefetch buffers.

    ``ModelStateDictDeltaTransport`` (its own ``Config``) reads only the changes
    after the first pull.

    Trainer: ``register_trainer_source`` once, then ``prepare_transfer`` per push.
    Generator: ``connect_generator`` once, then ``read`` per prefetch and
    ``copy_prefetched_`` per load; or, reading straight into GPU weights,
    ``connect_generator_gpu`` once, then ``read_into`` per load.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        backend: Literal["mooncake", "nixl"] = "nixl"
        """The ``torch.distributed._transport`` backend."""

        gpu_staging_nbytes: int = 1 * 1024 * 1024 * 1024
        """Most bytes in each of the two GPU staging buffers of
        ``model_state_dict_load_mode="gpu_fetch"``: larger loads are read through
        them in several chunks. 1 GiB bounds staging at 2 GiB per generator rank
        for every model."""

        min_read_bytes_per_s: float = 100e6
        """Slowest per-rank read speed that counts as progress: a rank's reads raise after 60s plus
        the time its bytes take at this speed. 100MB/s lets hundreds of ranks share one RDMA NIC."""

        trainer_ucx_net_devices_per_gpu: tuple[str, ...] = ()
        """Optional per-physical-GPU ``UCX_NET_DEVICES`` overrides applied on
        trainer ranks only (generators keep all planes in ``UCX_NET_DEVICES``).
        List one entry per physical GPU on the host so each trainer rank binds
        a dedicated NUMA-local RDMA NIC plane."""

        def __post_init__(self) -> None:
            if self.gpu_staging_nbytes <= 0:
                raise ValueError(
                    f"gpu_staging_nbytes must be positive, got {self.gpu_staging_nbytes}"
                )
            if self.trainer_ucx_net_devices_per_gpu and self.backend != "nixl":
                raise ValueError(
                    "trainer_ucx_net_devices_per_gpu only applies to backend='nixl', "
                    f"got backend={self.backend!r}"
                )
            if any(not dev.strip() for dev in self.trainer_ucx_net_devices_per_gpu):
                raise ValueError(
                    "trainer_ucx_net_devices_per_gpu entries must be non-empty"
                )

    def __init__(self, config: Config, *, is_trainer: bool = False):
        # TODO(https://github.com/pytorch/pytorch/issues/210605): remove this
        # env-var override once torch.distributed._transport's NIXL backend
        # selects the NUMA-local NIC automatically (Mooncake's equivalent is
        # https://github.com/pytorch/pytorch/issues/204113).
        devices = config.trainer_ucx_net_devices_per_gpu if is_trainer else ()
        if devices:
            logical_idx = torch.accelerator.current_device_index()
            visible_env = get_visible_devices_env_var()
            visible_raw = os.environ.get(visible_env)
            if visible_raw is None:
                physical_idx = logical_idx
            else:
                entry = visible_raw.split(",")[logical_idx].strip()
                if not entry.isdigit():
                    raise ValueError(
                        "trainer_ucx_net_devices_per_gpu needs integer GPU ids in "
                        f"{visible_env}, got {entry!r}"
                    )
                physical_idx = int(entry)
            if physical_idx >= len(devices):
                raise ValueError(
                    f"trainer_ucx_net_devices_per_gpu has {len(devices)} entries "
                    f"but this rank uses physical GPU {physical_idx}; list one entry "
                    "per physical GPU on the host"
                )
            selected = devices[physical_idx]
            previous = os.environ.get("UCX_NET_DEVICES")
            os.environ["UCX_NET_DEVICES"] = selected
            logger.info(
                "ModelStateDictTransport trainer GPU %d (logical %d) -> UCX_NET_DEVICES=%s",
                physical_idx,
                logical_idx,
                selected,
            )
            try:
                self._transport = new_transport(config.backend)
            finally:
                if previous is None:
                    os.environ.pop("UCX_NET_DEVICES", None)
                else:
                    os.environ["UCX_NET_DEVICES"] = previous
        else:
            self._transport = new_transport(config.backend)
        self._min_read_bytes_per_s = config.min_read_bytes_per_s
        self._gpu_staging_nbytes = config.gpu_staging_nbytes
        # Group staging copies by key so full sync casts each local tensor once.
        self._staging: torch.Tensor | None = None
        self._staging_plan: dict[str, tuple[torch.dtype, list[StagingCopy]]] = {}
        # Generator: (local view, remote buffer) per read, or None until connected;
        # the prefetch buffers; and (shard index, packed view) per piece of each
        # packed key.
        self._reads: list[tuple[Any, Any]] | None = None
        self._read_plan: list[Read] = []
        self._prefetched: dict[str, torch.Tensor] = {}
        self._packed: dict[str, list[tuple[tuple[slice, ...], torch.Tensor]]] = {}
        # Generator, GPU fetch: each load group's layout, in load order.
        self._gpu_load_groups: list[dict[str, TensorShard]] = []
        # Generator, GPU fetch: the load group the next ``read_into`` reads.
        self._gpu_next_group = 0
        self._gpu_reader: DoubleBufferedReader | None = None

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
        staging = pinned_buffer(max(nbytes, 1))
        memory = self._transport.register_memory(staging)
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
                self._staging_plan.setdefault(key, (dtype, []))[1].append(
                    StagingCopy(key, index, start, view)
                )
        self._staging = staging
        return TrainerSource(pieces, memory.to_remote_buffer(), self._transport.bind())

    def _stage(self, model_state_dict: dict[str, torch.Tensor]) -> None:
        """Cast this trainer rank's shards and copy them into the staging buffer."""
        with torch.no_grad():
            for key, (dtype, copies) in self._staging_plan.items():
                # Cast on the device: a casting device-to-host copy_ goes through
                # a pageable temporary and casts on the CPU.
                local = local_tensor(model_state_dict[key]).to(dtype)
                for copy in copies:
                    copy.view.copy_(local[copy.local_index], non_blocking=True)

    async def prepare_transfer(
        self,
        model_state_dict: dict[str, torch.Tensor],
        *,
        stream: torch.Stream | None = None,
    ) -> None:
        """Stage the shards, and return once the copies finish."""
        with stream if stream is not None else nullcontext():
            self._stage(model_state_dict)
        if stream is not None:
            await asyncio.to_thread(stream.synchronize)

    def connect_generator(
        self,
        prefetched_model_state_dict: dict[str, torch.Tensor],
        *,
        load_groups: list[list[str]],
        sources: list[TrainerSource],
        rank: int,
        generator_index: int,
    ) -> None:
        """Register this generator rank's prefetch buffers, connect to every trainer
        rank and plan the reads.

        Args:
            prefetched_model_state_dict: The buffers ``read`` fills, from
                ``prefetch_buffers``, whose ``shard_layout`` the trainer staged
                for. Packed keys hold their pieces out of place; load them with
                ``copy_prefetched_``.
            load_groups: The keys of each ``copy_prefetched_`` call of a load
                (e.g. each FSDP group's), covering every prefetched key. Delta
                sync applies each group's changes at once.
            sources: Every trainer rank's ``register_trainer_source`` result.
            rank: This rank within its generator.
            generator_index: Index of this rank's generator.

        Raises:
            ValueError: if the buffers are not views of one storage, or if the
                trainer does not cover a shard exactly once.
        """
        locals_ = {
            key: local_tensor(tensor).view(-1)
            for key, tensor in prefetched_model_state_dict.items()
        }
        if len({local.untyped_storage().data_ptr() for local in locals_.values()}) > 1:
            raise ValueError(
                "prefetched_model_state_dict must be views of one storage, as "
                "prefetch_buffers makes them"
            )
        reads, packed = _plan_reads(
            sources,
            shard_layout(prefetched_model_state_dict),
            rank=rank,
            generator_index=generator_index,
        )
        for source in sources:
            self._transport.connect(source.url)
        self._reads = []
        if reads:
            storage = locals_[reads[0].key].untyped_storage()
            memory = self._transport.register_memory(
                torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage)
            )
            self._reads = [
                (
                    memory.to_mutable_view(
                        locals_[r.key].data_ptr()
                        - storage.data_ptr()
                        + r.local_byte_offset,
                        r.nbytes,
                    ),
                    sources[r.source].remote_buffer.slice(r.byte_offset, r.nbytes),
                )
                for r in reads
            ]
        self._read_plan = reads
        self._prefetched = prefetched_model_state_dict
        self._packed = _packed_views(reads, packed, locals_)

    def connect_generator_gpu(
        self,
        load_groups: list[dict[str, TensorShard]],
        *,
        sources: list[TrainerSource],
        rank: int,
        generator_index: int,
    ) -> None:
        """Connect to every trainer rank and plan reads into two GPU staging buffers
        of at most ``Config.gpu_staging_nbytes`` each, which each load allocates
        and registers (``DoubleBufferedReader``).

        Args:
            load_groups: ``shard_layout`` of the tensors of each ``read_into`` call
                of a load, in load order. The trainer staged for their union.
            sources: Every trainer rank's ``register_trainer_source`` result.
            rank: This rank within its generator.
            generator_index: Index of this rank's generator.
        """
        layout = {key: shard for group in load_groups for key, shard in group.items()}
        reads, packed = _plan_reads(
            sources, layout, rank=rank, generator_index=generator_index
        )
        for source in sources:
            self._transport.connect(source.url)
        reads_by_key: dict[str, list[Read]] = {}
        for r in reads:
            reads_by_key.setdefault(r.key, []).append(r)

        def row_nbytes(r: Read) -> int:
            # A piece of an unpacked key is a contiguous run of its shard, so it
            # can be split between any two elements. A packed key's piece can be
            # strided in the shard, so it is split between first-dim slices,
            # which are contiguous in the trainer's staging buffer.
            if r.key not in packed:
                return layout[r.key].dtype.itemsize
            return r.nbytes // r.shape[0] if r.shape else r.nbytes

        self._gpu_load_groups = load_groups
        self._gpu_reader = DoubleBufferedReader(
            self._transport,
            [
                RemoteRead(
                    remote=sources[r.source].remote_buffer.slice(
                        r.byte_offset, r.nbytes
                    ),
                    nbytes=r.nbytes,
                    row_nbytes=row_nbytes(r),
                    key=r.key,
                    index=r.index,
                )
                for group in load_groups
                for key in group
                for r in reads_by_key.get(key, ())
            ],
            buffer_nbytes=self._gpu_staging_nbytes,
            timeout_s=lambda nbytes: _READ_TIMEOUT_BASE_S
            + nbytes / self._min_read_bytes_per_s,
        )

    def read_into(self, state_dict: dict[str, torch.Tensor]) -> Iterable[str]:
        """Read one load group's latest trainer values into its tensors. Returns its
        keys.

        Loads must fetch the groups in load order. The first chunk of a load is
        read here; every later chunk was read while the chunk before it was
        copied out (and, at the end of a group, loaded).
        """
        assert (
            self._gpu_reader is not None
        ), "connect_generator_gpu must be called first"
        group = self._gpu_next_group
        # A group fetched out of order would be copied from another group's bytes.
        assert (
            state_dict.keys() == self._gpu_load_groups[group].keys()
        ), f"read_into expected load group {group}"
        with torch.no_grad():
            self._gpu_reader.read(
                {key: local_tensor(tensor) for key, tensor in state_dict.items()}
            )
        self._gpu_next_group = (group + 1) % len(self._gpu_load_groups)
        return state_dict.keys()

    async def read(self) -> None:
        """Fill the prefetch buffers from the trainer's staging buffers.

        A timeout leaves the transfers in flight: the prefetch buffers are
        undefined and the job must restart.
        """
        assert self._reads is not None, "connect_generator must be called first"
        await self._read_buffers(
            self._reads, nbytes=sum(r.nbytes for r in self._read_plan)
        )

    async def _read_buffers(self, reads: list[tuple[Any, Any]], *, nbytes: int) -> None:
        if reads:
            timeout = _READ_TIMEOUT_BASE_S + nbytes / self._min_read_bytes_per_s
            await self._transport.read_batch_async(reads, timeout=timeout)

    async def close(self) -> None:
        """Drain outstanding reads before releasing registered memory."""
        await self._transport.close_async()

    def copy_prefetched_(self, state_dict: dict[str, torch.Tensor]) -> Iterable[str]:
        """Copy ``state_dict`` in place from the prefetch buffers, unpacking packed
        keys. Returns its keys."""
        unpacked = _copy_staged_(state_dict, self._prefetched, self._packed)
        # Packed copies are async; finish them before the next read reuses
        # the prefetch buffers.
        if unpacked and torch.accelerator.is_available():
            torch.accelerator.current_stream().synchronize()
        return state_dict.keys()
