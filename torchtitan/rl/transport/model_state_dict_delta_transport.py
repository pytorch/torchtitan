# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Delta sync for ``ModelStateDictTransport``: after the first pull, each pull
reads only the words that changed since the preceding push.

See ``MODEL_STATE_DICT_DELTA_TRANSPORT.md``.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import torch

from torchtitan.rl.transport._double_buffered_reader import (
    DoubleBufferedReader,
    RemoteRead,
)
from torchtitan.rl.transport.model_state_dict import (
    local_tensor,
    ModelStateDictTransport,
    pinned_buffer,
    Read,
    TensorShard,
    TrainerSource,
)

from torchtitan.rl.transport.model_state_dict_delta_compression import DeltaCompression
from torchtitan.rl.transport.model_state_dict_delta_encoding import (
    DeltaRecordCodec,
    PieceWords,
    SparseXorRecordCodec,
)


def _piece_words(read: Read, shard: TensorShard) -> PieceWords:
    """Where the words of ``read``'s piece are in its (contiguous) shard.

    E.g. a ``[4, 2]`` bf16 piece at column 2 of a ``[4, 6]`` shard has 4 rows of
    2 words, 6 words apart: ``PieceWords(2, 4, 2, 0, 6)``.

    Raises:
        ValueError: if the piece is not a box of at most three dims of whole
            16-bit words.
    """
    itemsize = shard.dtype.itemsize
    # Each dim in bytes, outer to inner: piece start, piece extent, shard size.
    starts = [index.start for index in read.index]
    extents = list(read.shape)
    sizes = list(shard.shape)
    starts[-1] *= itemsize
    extents[-1] *= itemsize
    sizes[-1] *= itemsize
    strides = [math.prod(sizes[d + 1 :]) for d in range(len(sizes))]
    first = sum(start * stride for start, stride in zip(starts, strides))
    # (extent, stride) of each dim, merging a dim into the next inner one when
    # its stride spans that dim exactly, e.g. rows of whole rows.
    dims: list[tuple[int, int]] = []
    for extent, stride in zip(extents, strides):
        if extent == 1:
            continue
        if dims and dims[-1][1] == extent * stride:
            extent *= dims.pop()[0]
        dims.append((extent, stride))
    if not dims or dims[-1][1] != 1:
        dims.append((1, 1))
    if len(dims) > 3:
        raise ValueError(f"{read.key}: unsupported piece {read.index} of {shard}")
    dims = [(1, 0)] * (3 - len(dims)) + dims
    (blocks, block_stride), (rows, row_stride), (cols, _) = dims
    if (first | cols | block_stride | row_stride) % 2:
        raise ValueError(f"{read.key}: piece {read.index} splits 16-bit words")
    return PieceWords(first // 2, rows, cols // 2, block_stride // 2, row_stride // 2)


def _warm_up(record_codec: DeltaRecordCodec) -> None:
    """Warm the codec up on this rank's accelerator, if any."""
    if torch.accelerator.is_available():
        accelerator = torch.accelerator.current_accelerator()
        assert accelerator is not None
        record_codec.warm_up(
            torch.device(accelerator.type, torch.accelerator.current_device_index())
        )


class DeltaRecord(NamedTuple):
    """Location of a staged piece's record in a trainer rank's delta buffer."""

    offset: int
    nbytes: int
    num_changes: int
    """The number of changed words in the record."""


# A delta buffer's header (``_DeltaHeader``), in words of this dtype.
_HEADER_DTYPE = torch.int64
# Words before the entries: push index, record count.
_HEADER_PREFIX_WORDS = 2
# Words per entry: ``StagedPiece.byte_offset``, record offset, record size,
# record's number of changes.
_HEADER_ENTRY_WORDS = 4


class _DeltaHeader(NamedTuple):
    """One generator rank's part of the front of a trainer rank's delta buffer,
    which that generator rank reads before the records.

    Encoded as push index, record count (-1 if ``records`` is None), then (piece
    byte offset, record offset, record size, number of changes) per record. E.g.
    3 pieces, push 5 changes the pieces at 16 and 48::

        [5, 2,  16, 112, 41, 10,  48, 153, 25, 6,  (unused) x 4]

    Read as: push 5, 2 records; piece 16's record is at 112 (right after the
    112-byte header) with size 41 and 10 changes, piece 48's at 153 with size 25
    and 6 changes.
    """

    push: int
    records: dict[int, DeltaRecord] | None
    """The record of each staged piece that changed since the preceding push, by
    its ``StagedPiece.byte_offset``. None to read the push whole: the first push,
    or a push with more changes than a window or the delta buffer holds."""

    @staticmethod
    def nbytes(num_pieces: int) -> int:
        """Size of the header for ``num_pieces`` staged pieces."""
        return _HEADER_DTYPE.itemsize * (
            _HEADER_PREFIX_WORDS + _HEADER_ENTRY_WORDS * num_pieces
        )

    def encode(self, buffer: torch.Tensor) -> None:
        """Write the header to the front of byte tensor ``buffer``."""
        words = [self.push, -1 if self.records is None else len(self.records)]
        for start, record in (self.records or {}).items():
            words += [start, record.offset, record.nbytes, record.num_changes]
        buffer[: _HEADER_DTYPE.itemsize * len(words)].view(_HEADER_DTYPE).copy_(
            torch.tensor(words, dtype=_HEADER_DTYPE)
        )

    @staticmethod
    def decode(buffer: torch.Tensor) -> _DeltaHeader:
        """Read the header from byte tensor ``buffer``."""
        words = buffer.view(_HEADER_DTYPE)
        push, count = words[:_HEADER_PREFIX_WORDS].tolist()
        if count < 0:
            return _DeltaHeader(push, None)
        entries = words[
            _HEADER_PREFIX_WORDS : _HEADER_PREFIX_WORDS + _HEADER_ENTRY_WORDS * count
        ]
        return _DeltaHeader(
            push,
            {
                start: DeltaRecord(offset, nbytes, num_changes)
                for start, offset, nbytes, num_changes in entries.view(
                    -1, _HEADER_ENTRY_WORDS
                ).tolist()
            },
        )


@dataclass(frozen=True, slots=True)
class DeltaTrainerSource(TrainerSource):
    """A ``TrainerSource`` that also stages each push's changes, for delta sync
    (``ModelStateDictDeltaTransport``)."""

    delta_remote_buffer: Any
    """The delta buffer's ``torch.distributed._transport.RemoteBuffer``: the header
    (``_DeltaHeader``) of each generator rank in rank order, then the records of
    the latest push."""
    delta_header_nbytes: list[int]
    """The size of each generator rank's header."""


class _TrainerDelta:
    """Publish per-piece deltas in a registered buffer."""

    def __init__(
        self,
        transport: Any,
        record_codec: DeltaRecordCodec,
        *,
        record_capacity_nbytes: int,
        rank_byte_offsets: list[frozenset[int]],
        compression: DeltaCompression | None,
        codec_threads: int,
    ) -> None:
        # Stages trainer changes and packs them into per-piece records.
        self._record_codec = record_codec
        # Compresses records for transfer; None sends them as is.
        self._compression = compression
        # The ``StagedPiece.byte_offset`` of each generator rank's pieces, and the
        # size of its header.
        self._rank_byte_offsets = rank_byte_offsets
        self.header_nbytes = [
            _DeltaHeader.nbytes(len(byte_offsets)) for byte_offsets in rank_byte_offsets
        ]
        # Owns the pinned host memory where this rank writes the headers and packs
        # the wire records.
        self._delta = pinned_buffer(sum(self.header_nbytes) + record_capacity_nbytes)
        # Pushes so far, for the header.
        self._num_pushes = 0
        # Remote handle generators use to read this rank's records over RDMA.
        self.delta_buffer = transport.register_memory(self._delta).to_remote_buffer()
        # True once the first full push has established a baseline to diff against.
        self.has_baseline = False
        # CPU workers that encode and compress pieces in parallel.
        self._executor = ThreadPoolExecutor(
            codec_threads, thread_name_prefix="model_state_dict_delta"
        )

    async def prepare_transfer(
        self, local_tensors: dict[str, torch.Tensor], *, stream: torch.Stream | None
    ) -> None:
        encoded = await self._record_codec.encode(
            local_tensors,
            executor=self._executor,
            compress=None if self._compression is None else self._compression.compress,
            stream=stream,
        )
        self.write_header(
            None
            if encoded is None
            else await asyncio.to_thread(self._pack_records, encoded)
        )

    def write_header(self, records: dict[int, DeltaRecord] | None) -> None:
        """Write the next push's header of each generator rank, with the part of
        ``records`` for its pieces."""
        self._num_pushes += 1
        start = 0
        for byte_offsets, nbytes in zip(self._rank_byte_offsets, self.header_nbytes):
            rank_records = None
            if records is not None:
                rank_records = {
                    offset: records[offset]
                    for offset in byte_offsets
                    if offset in records
                }
            _DeltaHeader(self._num_pushes, rank_records).encode(
                self._delta[start : start + nbytes]
            )
            start += nbytes

    def _pack_records(
        self, encoded: Iterator[tuple[int, torch.Tensor, int] | None]
    ) -> dict[int, DeltaRecord] | None:
        """Copy the encoded records into the delta buffer, back to back after the
        headers, and return where each one landed. Return None if they don't all
        fit: the push is then read whole.

        ``encoded`` yields (the piece's byte offset in the staging buffer, its
        record, its number of changes), or None for an unchanged piece. A record
        is the piece's changes, ``[gap width | gaps | XORs]``, passed through the
        configured compression (as is without one). The result is keyed by that
        staging offset, which is how generators look up a piece's record. E.g.
        pieces A, B and C staged at bytes 0, 16 and 48, where B and C changed
        (records of 37 and 21 bytes), and 100 bytes of headers::

            staging buffer: [ A @0 | B @16 | C @48 ]
            delta buffer:   [ headers: 0-99 | B's record: 100-136 | C's record: 137-157 ]
            returns:        {16: DeltaRecord(offset=100, nbytes=37, num_changes=9),
                             48: DeltaRecord(offset=137, nbytes=21, num_changes=5)}

        On overflow, e.g. a 1 GiB buffer and 1.2 GiB of records, the records that
        fit are still copied, but None is returned. The headers then tell
        generators to read the whole push from the staging buffer, which already
        holds it, so the records in the delta buffer are ignored.

        Keep reading ``encoded`` to the end even after a record doesn't fit: CPU
        threads are still producing records from the codec's buffers, and the
        next push must not overwrite those buffers until every thread is done.
        """
        records = {}
        buffer = self._delta.numpy()
        offset = sum(self.header_nbytes)
        # Copy on the codec threads (after the encodes queued before them): one
        # thread copies at a fraction of the host's memory bandwidth.
        copies = []
        for record in encoded:
            if record is None:
                continue
            start, data, num_changes = record
            end = offset + data.nbytes
            if end <= buffer.nbytes:
                copies.append(
                    self._executor.submit(np.copyto, buffer[offset:end], data.numpy())
                )
                records[start] = DeltaRecord(offset, data.nbytes, num_changes)
            offset = end
        for copy in copies:
            copy.result()
        if offset > buffer.nbytes:
            return None
        # Empty, not None, for a rank with no changes (including no pieces).
        return records

    def close(self) -> None:
        self._executor.shutdown()


# A piece's Read, its compressed record in the receive buffer, and its number of
# changes.
_RecordRead = tuple[Read, torch.Tensor, int]


class _DeltaPlan(NamedTuple):
    """How a generator rank reads one trainer rank's records.

    Fixed at connect: where this rank's header sits in the trainer's delta
    buffer, and where the header lands in this rank's header buffer.
    Varies every push: which pieces have records, and where each sits in the
    trainer's buffer and how long it is, since records are packed back to back.
    So each pull reads the header from its fixed spot, then the records it lists.

    A header covers many pieces, and a piece covers part of one key: the header
    has one entry per changed piece this rank reads from the trainer, and each
    entry points to that piece's record.
    """

    records: dict[int, Read]
    """The read of each piece this rank reads, by its ``StagedPiece.byte_offset``.
    """
    delta_buffer: Any
    header_receive_offset: int
    """Where in the header buffer this rank's header from this trainer rank goes."""
    header_nbytes: int
    header_source: Any
    """This rank's header in the trainer's delta buffer, after the headers of
    lower generator ranks: e.g. bytes 112-223 for generator rank 1 of 2 with
    112-byte headers."""


class _DeltaHeaderReader:
    """A generator rank's header from each trainer rank, in its own buffer.

    Args:
        transport: The generator rank's transport, connected to every source.
        reads: The rank's planned reads (``ModelStateDictTransport._read_plan``).
        sources: Every trainer rank's ``register_trainer_source`` result.
        rank: This rank within its generator.
    """

    def __init__(
        self,
        transport: Any,
        reads: list[Read],
        sources: list[DeltaTrainerSource],
        *,
        rank: int,
    ) -> None:
        self.plans = []
        offset = 0
        for i, source in enumerate(sources):
            # This rank's pieces from trainer rank i, in staging order, so records
            # adjacent in its delta buffer merge into one read.
            source_reads = sorted(
                (read for read in reads if read.source == i),
                key=lambda read: read.byte_offset,
            )
            header_nbytes = source.delta_header_nbytes[rank]
            self.plans.append(
                _DeltaPlan(
                    {read.byte_offset: read for read in source_reads},
                    source.delta_remote_buffer,
                    offset,
                    header_nbytes,
                    source.delta_remote_buffer.slice(
                        sum(source.delta_header_nbytes[:rank]), header_nbytes
                    ),
                )
            )
            offset += header_nbytes
        # The header buffer: this rank's header from each trainer rank, back to
        # back. Header sizes are whole int64 words (``_DeltaHeader.nbytes``), so
        # each header starts on a word boundary.
        receive = pinned_buffer(offset)
        self._receive = (receive, transport.register_memory(receive))
        self.header_nbytes = sum(plan.header_nbytes for plan in self.plans)

    def header_reads(self) -> list[tuple[Any, Any]]:
        """The RDMA reads of this rank's header from each trainer rank into the
        header buffer, as (destination, source)."""
        memory = self._receive[1]
        return [
            (
                memory.to_mutable_view(plan.header_receive_offset, plan.header_nbytes),
                plan.header_source,
            )
            for plan in self.plans
        ]

    def decode_headers(self) -> list[_DeltaHeader]:
        """This rank's header from each trainer rank, after ``header_reads``."""
        receive_buffer = self._receive[0]
        return [
            _DeltaHeader.decode(
                receive_buffer[
                    plan.header_receive_offset : plan.header_receive_offset
                    + plan.header_nbytes
                ]
            )
            for plan in self.plans
        ]

    def changed(
        self, headers: list[_DeltaHeader]
    ) -> tuple[int, list[list[tuple[Read, DeltaRecord]]] | None]:
        """The push of ``headers`` (from ``decode_headers``), and this rank's
        changed pieces from each trainer rank with their records, in staging
        order; None to read the push whole, as a header says."""
        push = headers[0].push
        # Every trainer rank writes each push's header before generators read.
        pushes = [header.push for header in headers]
        if any(p != push for p in pushes):
            raise RuntimeError(
                f"trainer ranks' headers are from different pushes: {pushes}"
            )
        changes = []
        for plan, header in zip(self.plans, headers, strict=True):
            # Select only this generator's changed pieces, in staging order.
            directory = header.records
            if directory is None:
                return push, None
            needed = [
                (read, directory[byte_offset])
                for byte_offset, read in plan.records.items()
                if byte_offset in directory
            ]
            changes.append(needed)
        return push, changes


def _key_groups(
    load_groups: Iterable[Iterable[str]], reads: list[Read]
) -> dict[str, int]:
    """The load group of each key, checking that every read key is in exactly one
    load group.

    Raises:
        ValueError: if a key is in more than one load group, or a read key in none.
    """
    key_groups: dict[str, int] = {}
    for i, group in enumerate(load_groups):
        for key in group:
            if key in key_groups:
                raise ValueError(f"{key}: appears multiple times in load_groups")
            key_groups[key] = i
    missing = {read.key for read in reads} - key_groups.keys()
    if missing:
        raise ValueError(f"load_groups is missing read keys: {sorted(missing)[:5]}")
    return key_groups


def _merge_runs(
    needed: list[tuple[Read, DeltaRecord]],
    receive_offsets: list[int],
    group_of: Callable[[Read], int],
) -> tuple[list[list[int]], list[int]]:
    """Place one trainer rank's changed records back to back in their group's
    receive buffer, and merge them into RDMA reads.

    Returns the runs, each ``[group, delta buffer offset, receive offset, bytes]``:
    one read per run of records of one group adjacent in the trainer's delta
    buffer; and each record's receive offset. ``receive_offsets`` holds where each
    group's next record goes, and is advanced past the records.

    E.g. records of 17 and 33 bytes at delta buffer offsets 300 and 317, both in
    group 0, with ``receive_offsets == [0]``::

        runs:     [[0, 300, 0, 50]]    # adjacent in the delta buffer: one read
        offsets:  [0, 17]
    """
    runs: list[list[int]] = []
    offsets = []
    for read, delta_record in needed:
        group = group_of(read)
        receive_offset = receive_offsets[group]
        # A record of the last run's group that starts where the run ends in the
        # delta buffer extends that run; otherwise it starts a new run. A group's
        # records are placed back to back in its buffer, so a run is contiguous
        # there too.
        if (
            runs
            and runs[-1][0] == group
            and runs[-1][1] + runs[-1][3] == delta_record.offset
        ):
            runs[-1][3] += delta_record.nbytes
        else:
            runs.append(
                [group, delta_record.offset, receive_offset, delta_record.nbytes]
            )
        offsets.append(receive_offset)
        receive_offsets[group] += delta_record.nbytes
    return runs, offsets


class _GeneratorDelta:
    """A generator rank's delta sync: reads and decompresses the records of its
    pieces, applies them to the weights a load copies, and to the prefetch buffers
    after the load.

    Args:
        transport: The generator rank's transport, connected to every source.
        reads: The rank's planned reads (``ModelStateDictTransport._read_plan``).
        sources: Every trainer rank's ``register_trainer_source`` result.
        prefetched: The prefetch buffers (``connect_generator``'s
            ``prefetched_model_state_dict``).
        load_groups: The keys of each ``copy_prefetched_`` call of a load.
        rank: This rank within its generator.
        codec_threads: ``ModelStateDictDeltaTransport.Config.codec_threads``.
    """

    def __init__(
        self,
        transport: Any,
        reads: list[Read],
        sources: list[DeltaTrainerSource],
        prefetched: dict[str, torch.Tensor],
        load_groups: list[list[str]],
        *,
        rank: int,
        record_codec: DeltaRecordCodec,
        compression: DeltaCompression | None,
        codec_threads: int,
    ) -> None:
        self._record_codec = record_codec
        self._compression = compression
        self.header_reader = _DeltaHeaderReader(transport, reads, sources, rank=rank)
        # Per trainer rank, where its records go in the receive buffer and how many
        # bytes they can take.
        self._receive_plans: list[tuple[int, int]] = []
        offset = 0
        for plan in self.header_reader.plans:
            # The trainer's own bound for these records.
            capacity = record_codec.receive_capacity_nbytes(
                (
                    (read.key, read.local_byte_offset, read.nbytes)
                    for read in plan.records.values()
                )
            )
            self._receive_plans.append((offset, capacity))
            offset += capacity
        # The receive buffer: for each trainer rank, room for this rank's records
        # from it (``capacity``, the most those records can take). E.g. 2 trainer
        # ranks, record capacities C0 and C1:
        #   [ T0 records: 0 to C0 | T1 records: C0 to C0+C1 ]
        # (A trainer's delta buffer instead holds every generator rank's header,
        # then all its records.) A rank that reads no pieces has none.
        self._receive = None
        if offset:
            receive = pinned_buffer(offset)
            self._receive = (receive, transport.register_memory(receive))
        self._prefetched = prefetched
        # Capture the actor thread's device; executor threads must not use GPU 0
        # by default when allocating pinned memory.
        self._device_index = (
            torch.accelerator.current_device_index()
            if torch.accelerator.is_available()
            else None
        )
        self._executor = ThreadPoolExecutor(
            codec_threads, thread_name_prefix="model_state_dict_delta"
        )
        self._key_groups = _key_groups(load_groups, reads)
        # Batches awaiting a load, or loaded and waiting for CPU write-back.
        self._pending: dict[int, DeltaRecordCodec.Batch] = {}
        self._loaded: list[DeltaRecordCodec.Batch] = []
        # The background write-backs into the prefetch buffers, which a read waits
        # for before the next load copies from them (wait_write_backs).
        self._writebacks: list[Future] = []
        self._writeback_failed = False
        # The push the prefetch buffers hold, with the changes awaiting a load; None
        # before the first read.
        self.prefetched_push: int | None = None

    def plan_pull(
        self, headers: list[_DeltaHeader]
    ) -> tuple[list[tuple[Any, Any]], list[_RecordRead]] | None:
        """Plan this push's record reads from the headers this rank just read.

        Returns (RDMA reads, records): one read per run of records adjacent in a
        trainer's delta buffer, and each record's piece with its bytes in the
        receive buffer, to decode once the reads land. Returns None to read the
        push whole: a header says so, the prefetch buffers don't hold the preceding
        push, or this rank's records from a trainer don't fit its receive capacity.

        E.g. from trainer rank 0, this rank reads pieces at staging bytes 0 and 16
        (``plan.records``), and its records go at byte 0 of the receive buffer.
        Trainer rank 0's header says both changed::

            header.records:  {0: DeltaRecord(offset=300, nbytes=17, num_changes=4),
                              16: DeltaRecord(offset=317, nbytes=33, num_changes=8)}
            reads:           [(receive[0 : 50], delta buffer[300 : 350])]
                             # adjacent in the delta buffer: one read
            records:         [(Read for byte 0, receive[0 : 17], 4),
                              (Read for byte 16, receive[17 : 50], 8)]

        One record is one piece's changes, and a piece is part of one key: e.g.
        ``wk`` split across trainer ranks 0 and 1 has a piece, and so a record, on
        each. Merged reads only save RDMA transfers: each record is still decoded
        and applied on its own, into ``read.key`` at ``read.local_byte_offset``.
        """
        push, changes = self.header_reader.changed(headers)
        if changes is None or self.prefetched_push != push - 1:
            return None
        if not any(changes):
            return [], []
        # The receive buffer, and its registration the reads write into.
        assert self._receive is not None
        receive_buffer = self._receive[0]
        receive_memory = self._receive[1]
        # Each RDMA read as (destination: bytes of this generator rank's receive
        # buffer, source: bytes of the trainer rank's delta buffer).
        reads = []
        # Per record, for decode: its piece's Read and its bytes in the receive buffer.
        records = []
        for plan, (receive_offset, receive_capacity), needed in zip(
            self.header_reader.plans, self._receive_plans, changes, strict=True
        ):
            # This rank's records from this trainer rank do not fit its share of
            # the receive buffer (its changes are concentrated in this rank's
            # pieces): read the push whole.
            if (
                sum(delta_record.nbytes for _, delta_record in needed)
                > receive_capacity
            ):
                return None
            # One group: this trainer rank's share of the receive buffer.
            runs, offsets = _merge_runs(needed, [receive_offset], lambda read: 0)
            records += [
                (
                    read,
                    receive_buffer[offset : offset + delta_record.nbytes],
                    delta_record.num_changes,
                )
                for (read, delta_record), offset in zip(needed, offsets, strict=True)
            ]
            reads += [
                (
                    receive_memory.to_mutable_view(receive_offset, nbytes),
                    plan.delta_buffer.slice(delta_offset, nbytes),
                )
                for _, delta_offset, receive_offset, nbytes in runs
            ]
        return reads, records

    def _allocate_batch_buffer(self, numel: int, *, dtype: torch.dtype) -> torch.Tensor:
        if self._device_index is None:
            return torch.empty(numel, dtype=dtype)
        # Pin the exact allocation, not a size class in the caching host allocator.
        with torch.accelerator.device_index(self._device_index):
            return pinned_buffer(numel, dtype=dtype)

    def decode(self, records: list[_RecordRead]) -> dict[int, DeltaRecordCodec.Batch]:
        """Prepare the read records by load group."""
        return self._record_codec.decode(
            (
                (
                    self._key_groups[read.key],
                    read.key,
                    read.local_byte_offset,
                    payload,
                    num_changes,
                )
                for read, payload, num_changes in records
            ),
            executor=self._executor,
            allocate=self._allocate_batch_buffer,
            decompress=(
                None if self._compression is None else self._compression.decompress
            ),
        )

    def check_ready_to_read(self) -> None:
        if self._pending:
            raise RuntimeError("the previous read was never loaded")
        if self._writeback_failed:
            raise RuntimeError("previous delta write-back failed; restart weight sync")

    def set_pending(self, batches: dict[int, DeltaRecordCodec.Batch]) -> None:
        self._pending = batches

    def group_for_load(
        self, keys: Iterable[str]
    ) -> tuple[int, DeltaRecordCodec.Batch] | None:
        """Find the batch for this load and validate its keys before applying it."""
        if not self._pending:
            return None
        keys = set(keys)
        group_ids = {self._key_groups.get(key) for key in keys}
        if len(group_ids) > 1:
            raise RuntimeError("weight load mixes keys from different load groups")
        group_id = next(iter(group_ids), None)
        if group_id is None or group_id not in self._pending:
            return None
        group = self._pending[group_id]
        if not keys.issuperset(group.keys):
            raise RuntimeError("weight load omits changed keys in its load group")
        return group_id, group

    def finish_group_load(self, group_id: int) -> None:
        """Start CPU write-back after the last changed group has loaded."""
        if len(self._pending) == 1 and torch.accelerator.is_available():
            # Finish the async copies from every changed group before write-back.
            torch.accelerator.current_stream().synchronize()
        self._loaded.append(self._pending.pop(group_id))
        if not self._pending:
            self._writebacks = [
                self._executor.submit(self._write_back, group) for group in self._loaded
            ]
            self._loaded = []

    def wait_write_backs(self) -> None:
        """Wait for the background writes into the prefetch buffers."""
        try:
            wait(self._writebacks)
            for future in self._writebacks:
                future.result()
        except BaseException:
            # The old CPU snapshot may have been updated only in part.
            self._writeback_failed = True
            raise
        finally:
            self._writebacks = []

    def _write_back(self, group: DeltaRecordCodec.Batch) -> None:
        """Apply one group's changes to its CPU prefetch buffers."""
        group.xor_into_(
            {key: local_tensor(self._prefetched[key]) for key in group.keys}, {}
        )

    def close(self) -> None:
        try:
            self.wait_write_backs()
        finally:
            self._executor.shutdown()


class _GpuGeneratorDelta:
    """A generator rank's delta sync for ``gpu_fetch``: reads the records of its
    pieces during the load, one load group at a time, through two GPU staging
    buffers, and decodes them on the GPU.

    Args:
        transport: The generator rank's transport, connected to every source.
        reads: The rank's planned reads (``ModelStateDictTransport._read_plan``).
        sources: Every trainer rank's ``register_trainer_source`` result.
        load_groups: The keys of each ``read_into`` call of a load.
        rank: This rank within its generator.
        staging_nbytes: ``ModelStateDictTransport.Config.gpu_staging_nbytes``.
        timeout_s: The timeout of a read of the given bytes.
    """

    def __init__(
        self,
        transport: Any,
        reads: list[Read],
        sources: list[DeltaTrainerSource],
        load_groups: list[dict[str, TensorShard]],
        *,
        rank: int,
        record_codec: DeltaRecordCodec,
        staging_nbytes: int,
        timeout_s: Callable[[int], float],
    ) -> None:
        self._transport = transport
        self._record_codec = record_codec
        self._staging_nbytes = staging_nbytes
        self._timeout_s = timeout_s
        self.header_reader = _DeltaHeaderReader(transport, reads, sources, rank=rank)
        self._key_groups = _key_groups(load_groups, reads)
        self._num_groups = len(load_groups)
        # The current load's record reader and, per load group, each changed
        # piece's read and record size; None while the load reads the push whole.
        self.planned: tuple[
            DoubleBufferedReader, list[list[tuple[Read, int, int, int]]]
        ] | None = None
        # The push the GPU weights hold, or are loading; None before the first
        # load.
        self.loaded_push: int | None = None
        # Set when a load fails partway: the weights may hold part of a push, and
        # RDMA may still write into the failed reader's staging buffers.
        self.load_failed = False

    def check_ready_to_read(self) -> None:
        if self.load_failed:
            raise RuntimeError("previous delta load failed; restart weight sync")

    def plan_pull(
        self, headers: list[_DeltaHeader]
    ) -> tuple[DoubleBufferedReader, list[list[tuple[Read, int, int, int]]]] | None:
        """Plan this push's record reads from the headers this rank just read.

        Returns (reader, records): one read per run of records of one load group
        adjacent in a trainer's delta buffer, through the two GPU staging buffers
        in load order, and per load group, each record's piece with its bytes in
        the group's buffer, to decode once the group's reads land. Returns
        None to read the push whole: a header says so, or the weights don't hold
        the preceding push.

        E.g. from trainer rank 0, this rank reads pieces at staging bytes 0 and 16
        (``plan.records``), both in load group 3, whose buffer has no records
        before them. Trainer rank 0's header says both changed::

            header.records:  {0: DeltaRecord(offset=300, nbytes=17, num_changes=4),
                              16: DeltaRecord(offset=317, nbytes=33, num_changes=8)}
            reads:           [RemoteRead(delta buffer[300 : 350], group 3 [0 : 50])]
                             # adjacent in the delta buffer: one read
            records[3]:      [(Read for byte 0, 0, 17, 4),
                              (Read for byte 16, 17, 33, 8)]

        A run never spans two load groups, so each ``read_into`` waits only for
        its own group's records.
        """
        push, changes = self.header_reader.changed(headers)
        if changes is None or self.loaded_push != push - 1:
            return None
        # Each RDMA read as (load group, destination: bytes of the group's GPU
        # buffer, source: bytes of the trainer rank's delta buffer).
        reads = []
        # Per load group, per record, for decode: its piece's Read, its bytes in the
        # group's buffer, and its number of changes.
        records: list[list[tuple[Read, int, int, int]]] = [
            [] for _ in range(self._num_groups)
        ]
        # Where each load group's next record goes in its buffer.
        receive_offsets = [0] * self._num_groups
        for plan, needed in zip(self.header_reader.plans, changes, strict=True):
            # A run never spans two load groups.
            runs, offsets = _merge_runs(
                needed, receive_offsets, lambda read: self._key_groups[read.key]
            )
            for (read, delta_record), offset in zip(needed, offsets, strict=True):
                records[self._key_groups[read.key]].append(
                    (read, offset, delta_record.nbytes, delta_record.num_changes)
                )
            reads += [
                (
                    group,
                    RemoteRead(
                        remote=plan.delta_buffer.slice(delta_offset, nbytes),
                        nbytes=nbytes,
                        row_nbytes=1,
                        key=str(group),
                        index=(slice(receive_offset, receive_offset + nbytes),),
                    ),
                )
                for group, delta_offset, receive_offset, nbytes in runs
            ]
        # The staging buffers read in load order, one load group per ``read_into``.
        reads.sort(key=lambda group_read: group_read[0])
        reader = DoubleBufferedReader(
            self._transport,
            [remote_read for _, remote_read in reads],
            buffer_nbytes=self._staging_nbytes,
            timeout_s=self._timeout_s,
        )
        return reader, records

    def decode(self, records: list[_RecordRead]) -> dict[int, DeltaRecordCodec.Batch]:
        """Prepare the read records by load group, on their device."""
        return self._record_codec.decode(
            (
                (
                    self._key_groups[read.key],
                    read.key,
                    read.local_byte_offset,
                    payload,
                    num_changes,
                )
                for read, payload, num_changes in records
            ),
            executor=None,
            allocate=torch.empty,
        )


class ModelStateDictDeltaTransport(ModelStateDictTransport):
    """Transfer sparse changes between consecutive full states.

    The controller pulls and loads every push on every generator, in order,
    before the trainer overwrites its staging buffers. A generator whose weights
    do not hold the preceding push (the header's push index) reads the push whole.

    With ``cpu_prefetch``, ``read`` reads and decodes the records into a CPU
    receive buffer during generation, ``copy_prefetched_`` applies them to the
    weights a load copies from the prefetch buffers, and CPU threads then apply
    them to the prefetch buffers.

    With ``gpu_fetch``, each ``read_into`` reads one load group's records through
    two GPU staging buffers, decodes them on the GPU (``_DeviceSparseXorDecoder``),
    and XORs them into the group's shards, which hold the preceding push: the
    loader refills each sharded parameter from its unsharded weight. So there is
    no CPU snapshot, and the generator sizes no buffer by the changed-word limit
    (the trainer's limit still sends a denser push whole). E.g. a load of groups
    0-2 whose records fill three staging buffers::

        RDMA read    | headers | records of g0, g1 | records of g2 |
        decode + XOR                     | g0 | g1 |               | g2 |
        all-gather                            | g0 | g1 |               | g2 |
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ModelStateDictTransport.Config):
        record_codec: DeltaRecordCodec.Config = field(
            default_factory=SparseXorRecordCodec.Config
        )
        """Matching codec for trainer and generator; sparse XOR by default."""

        compression: DeltaCompression.Config | None = None
        """Compression of each record; None sends records uncompressed. Set
        ``ZstdDeltaCompression.Config()`` to compress them with zstd."""

        codec_threads: int = 32
        """Threads per process that compress (trainer) or decompress and write back
        (generator) the records; zstd and PyTorch ops release the GIL. 32 was
        measured on GB300 hosts (144 CPUs, 4 ranks per host, each with a 72-CPU
        affinity), where the generator's write-back keeps all 32 busy; lower it
        on hosts with more ranks per CPU."""

        def __post_init__(self) -> None:
            if self.codec_threads < 1:
                raise ValueError(
                    f"codec_threads must be at least 1, got {self.codec_threads}"
                )

    def __init__(self, config: Config):
        super().__init__(config)
        self._codec_threads = config.codec_threads
        self._record_codec_config = config.record_codec
        self._record_codec = config.record_codec.build()
        self._compression = (
            None if config.compression is None else config.compression.build()
        )
        self._trainer_delta: _TrainerDelta | None = None
        self._generator_delta: _GeneratorDelta | None = None
        self._gpu_generator_delta: _GpuGeneratorDelta | None = None
        # Per packed key: where each piece's words are in its shard, by the piece's
        # first word in the staged layout.
        self._gpu_piece_words: dict[str, dict[int, PieceWords]] = {}

    def register_trainer_source(
        self,
        model_state_dict: dict[str, torch.Tensor],
        *,
        generator_rank_layouts: list[dict[str, TensorShard]],
        transfer_dtype: torch.dtype | None,
        preserve_dtype_keys: frozenset[str],
    ) -> TrainerSource:
        """Register the staging buffer, then the delta buffer."""
        source = super().register_trainer_source(
            model_state_dict,
            generator_rank_layouts=generator_rank_layouts,
            transfer_dtype=transfer_dtype,
            preserve_dtype_keys=preserve_dtype_keys,
        )
        staging = self._staging
        assert staging is not None
        pieces = [copy for _, copies in self._staging_plan.values() for copy in copies]
        record_capacity_nbytes = self._record_codec.register_trainer(
            staging,
            pieces,
            allocate=pinned_buffer,
        )
        _warm_up(self._record_codec)
        self._trainer_delta = _TrainerDelta(
            self._transport,
            self._record_codec,
            record_capacity_nbytes=record_capacity_nbytes,
            rank_byte_offsets=[
                frozenset(piece.byte_offset for piece in rank_pieces.values())
                for rank_pieces in source.pieces
            ],
            compression=self._compression,
            codec_threads=self._codec_threads,
        )
        return DeltaTrainerSource(
            source.pieces,
            source.remote_buffer,
            source.url,
            self._trainer_delta.delta_buffer,
            self._trainer_delta.header_nbytes,
        )

    async def prepare_transfer(
        self,
        model_state_dict: dict[str, torch.Tensor],
        *,
        stream: torch.Stream | None = None,
    ) -> None:
        """Stage a full snapshot and any delta records for this push, and its
        header."""
        delta = self._trainer_delta
        assert delta is not None
        if not delta.has_baseline:
            await super().prepare_transfer(model_state_dict, stream=stream)
            delta.has_baseline = True
            delta.write_header(None)
            return
        with torch.no_grad():
            local_tensors = {
                key: local_tensor(model_state_dict[key]) for key in self._staging_plan
            }
        await delta.prepare_transfer(local_tensors, stream=stream)

    def connect_generator(
        self,
        prefetched_model_state_dict: dict[str, torch.Tensor],
        *,
        load_groups: list[list[str]],
        sources: list[TrainerSource],
        rank: int,
        generator_index: int,
    ) -> None:
        """Plan the reads, then which of each trainer rank's records this rank
        applies.

        Raises:
            ValueError: if the trainer does not use delta sync.
        """
        if not all(isinstance(source, DeltaTrainerSource) for source in sources):
            raise ValueError("delta sync, but the trainer stages no deltas")
        super().connect_generator(
            prefetched_model_state_dict,
            load_groups=load_groups,
            sources=sources,
            rank=rank,
            generator_index=generator_index,
        )
        self._generator_delta = _GeneratorDelta(
            self._transport,
            self._read_plan,
            sources,
            prefetched_model_state_dict,
            load_groups,
            rank=rank,
            record_codec=self._record_codec,
            compression=self._compression,
            codec_threads=self._codec_threads,
        )
        _warm_up(self._record_codec)

    async def read(self) -> None:
        """Read this rank's header from every trainer rank. If the prefetch buffers hold the
        preceding push and every trainer rank's records fit the receive buffer,
        read and decompress the records of this rank's pieces, which
        ``copy_prefetched_`` applies; otherwise read every piece whole."""
        delta = self._generator_delta
        assert delta is not None, "connect_generator must be called first"
        # The controller orders live pulls. A new generator still needs a full
        # snapshot before it can apply a delta, even if the trainer already has one.
        delta.check_ready_to_read()
        await self._read_buffers(
            delta.header_reader.header_reads(), nbytes=delta.header_reader.header_nbytes
        )
        headers = delta.header_reader.decode_headers()
        planned = delta.plan_pull(headers)
        if planned is None:
            # Whole reads overwrite the prefetch buffers: finish writing the last
            # push's changes into them first.
            await asyncio.to_thread(delta.wait_write_backs)
            await super().read()
        else:
            reads, records = planned
            batches = {}
            try:
                if reads:
                    await self._read_buffers(
                        reads, nbytes=sum(payload.nbytes for _, payload, _ in records)
                    )
                    batches = await asyncio.to_thread(delta.decode, records)
            finally:
                # Read and decode can overlap write-back, but must not publish
                # new batches if the previous write-back failed.
                await asyncio.to_thread(delta.wait_write_backs)
            delta.set_pending(batches)
        delta.prefetched_push = headers[0].push

    async def close(self) -> None:
        """Drain the codec workers before releasing registered buffers."""

        def shutdown() -> None:
            if self._trainer_delta is not None:
                self._trainer_delta.close()
            if self._generator_delta is not None:
                self._generator_delta.close()

        try:
            await asyncio.to_thread(shutdown)
        finally:
            await super().close()

    def copy_prefetched_(self, state_dict: dict[str, torch.Tensor]) -> Iterable[str]:
        """Copy ``state_dict`` in place from the prefetch buffers, applying the
        changes of a delta ``read``. Returns its keys.

        After a delta ``read``, the prefetch buffers still hold the preceding push:
        each key with changes is copied to ``state_dict``'s device and updated
        there. Packed keys are unpacked from that copy. Once every change is
        loaded, CPU threads update the prefetch buffers in the background, which
        the next ``read`` waits for.
        """
        delta = self._generator_delta
        assert delta is not None, "connect_generator must be called first"
        entry = delta.group_for_load(state_dict)
        if entry is None:
            return super().copy_prefetched_(state_dict)
        group_id, group = entry
        unchanged = {}
        # Each changed key's tensor in the staged layout, and the copies that load
        # the updated copies of packed or subclass tensors.
        targets = {}
        unpack = []
        with torch.no_grad():
            for key, tensor in state_dict.items():
                if key not in group.keys:
                    unchanged[key] = tensor
                    continue
                local = local_tensor(tensor)
                pieces = self._packed.get(key)
                prefetched = local_tensor(self._prefetched[key])
                if (
                    pieces is None
                    and type(local) is torch.Tensor
                    and local.is_contiguous()
                ):
                    # The prefetch buffer has the tensor's layout: update in place.
                    local.copy_(prefetched, non_blocking=True)
                    targets[key] = local
                    continue
                # Packed, or a tensor subclass (e.g. a quantized parameter): update a
                # contiguous copy.
                source = prefetched.to(local.device, non_blocking=True, copy=True)
                targets[key] = source
                if pieces is None:
                    unpack.append((local, source))
                    continue
                # Unpack from the copy as ModelStateDictTransport.copy_prefetched_
                # does from the prefetch buffer: each piece's view of the prefetch
                # buffer gives its offset in it.
                source = source.view(-1)
                for index, view in pieces:
                    offset = view.storage_offset() - prefetched.storage_offset()
                    unpack.append(
                        (
                            local[index],
                            source[offset : offset + view.numel()].view(view.shape),
                        )
                    )
            group.xor_into_(targets, {})
            for destination, updated in unpack:
                destination.copy_(updated, non_blocking=True)
        super().copy_prefetched_(unchanged)
        delta.finish_group_load(group_id)
        return state_dict.keys()

    def connect_generator_gpu(
        self,
        load_groups: list[dict[str, TensorShard]],
        *,
        sources: list[TrainerSource],
        rank: int,
        generator_index: int,
    ) -> None:
        """Plan the whole reads (``ModelStateDictTransport.connect_generator_gpu``),
        then this rank's header and pieces in each trainer rank's delta buffer.

        Raises:
            ValueError: if the trainer does not use delta sync.
        """
        if not all(isinstance(source, DeltaTrainerSource) for source in sources):
            raise ValueError("delta sync, but the trainer stages no deltas")
        super().connect_generator_gpu(
            load_groups, sources=sources, rank=rank, generator_index=generator_index
        )
        # Records are read into GPU staging: decode them there.
        self._record_codec = self._record_codec_config.build(decode_on_device=True)
        _warm_up(self._record_codec)
        shards = {key: shard for group in load_groups for key, shard in group.items()}
        self._gpu_piece_words = {
            key: {
                read.local_byte_offset // 2: _piece_words(read, shards[key])
                for read in reads
            }
            for key, reads in self._gpu_packed.items()
        }
        self._gpu_generator_delta = _GpuGeneratorDelta(
            self._transport,
            self._read_plan,
            sources,
            load_groups,
            rank=rank,
            record_codec=self._record_codec,
            staging_nbytes=self._gpu_staging_nbytes,
            timeout_s=self._read_timeout_s,
        )

    def read_into(self, state_dict: dict[str, torch.Tensor]) -> Iterable[str]:
        """Read one load group's tensors from the trainer, applying the changes of
        a delta pull to them in place. Returns its keys.

        The group's shards hold the preceding push: the loader refills them from
        the unsharded weights. Loads must fetch the groups in load order; the
        first group of a load reads this rank's header from every trainer rank.
        """
        delta = self._gpu_generator_delta
        assert delta is not None, "connect_generator_gpu must be called first"
        delta.check_ready_to_read()
        group_id = self._gpu_next_group
        if group_id == 0:
            self._transport.read_batch(
                delta.header_reader.header_reads(),
                async_op=True,
                timeout=self._read_timeout_s(delta.header_reader.header_nbytes),
            ).wait()
            headers = delta.header_reader.decode_headers()
            delta.planned = delta.plan_pull(headers)
            delta.loaded_push = headers[0].push
        try:
            planned = delta.planned
            if planned is None:
                keys = super().read_into(state_dict)
            else:
                # A group fetched out of order would get another group's changes.
                assert (
                    state_dict.keys() == self._gpu_load_groups[group_id].keys()
                ), f"read_into expected load group {group_id}"
                # Read this group's records into a buffer on the GPU, and decode them
                # there.
                reader, records = planned
                group = None
                group_records = records[group_id]
                if group_records:
                    _, receive_offset, nbytes, _ = group_records[-1]
                    buffer = torch.empty(
                        receive_offset + nbytes,
                        dtype=torch.uint8,
                        device=local_tensor(next(iter(state_dict.values()))).device,
                    )
                    reader.read({str(group_id): buffer})
                    group = delta.decode(
                        [
                            (
                                read,
                                buffer[receive_offset : receive_offset + nbytes],
                                num_changes,
                            )
                            for read, receive_offset, nbytes, num_changes in group_records
                        ]
                    )[group_id]
                if group is not None:
                    # Update the shards in place, packed pieces where they sit in
                    # their shards. The shards of keys without changes hold the
                    # preceding push.
                    with torch.no_grad():
                        group.xor_into_(
                            {key: local_tensor(state_dict[key]) for key in group.keys},
                            self._gpu_piece_words,
                        )
                self._gpu_next_group = (self._gpu_next_group + 1) % len(
                    self._gpu_load_groups
                )
                keys = state_dict.keys()
        except BaseException:
            # Refuse later loads, as the CPU path does after a failed write-back.
            # The failed reader stays in ``planned``, so its staging buffers stay
            # alive.
            delta.load_failed = True
            raise
        return keys
