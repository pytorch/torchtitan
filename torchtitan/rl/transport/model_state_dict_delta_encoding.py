# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Record encoding and decoding for sparse XOR model state dict deltas."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np
import torch

from torchtitan.config import Configurable
from torchtitan.rl.transport.model_state_dict import StagingCopy

__all__ = ["DeltaRecordCodec", "PieceWords", "SparseXorRecordCodec"]

_WORD_NBYTES = torch.int16.itemsize
_WINDOW_NBYTES = 64 * 1024 * 1024  # 64 MiB


def _validate_word_range(key: str, byte_offset: int, nbytes: int) -> None:
    # The codec treats tensor data as 2-byte words. bf16 and fp32 pieces have
    # even byte lengths; bool and uint8 pieces must have an even element count.
    if byte_offset % _WORD_NBYTES or nbytes % _WORD_NBYTES:
        raise ValueError(
            f"{key}: delta sync requires whole 2-byte words, got "
            f"{nbytes} bytes at offset {byte_offset}"
        )


def _capacity(nbytes: int, divisor: int) -> int:
    """Cap changed words at 1 / divisor of this region's 16-bit words, rounded up."""
    return -(-nbytes // _WORD_NBYTES // divisor)


def _deltas_nbytes(num_changes: int) -> int:
    """Budget four bytes per change: a 16-bit gap and a 16-bit XOR."""
    return 4 * num_changes


def _diff_tensor(
    original: torch.Tensor,
    new: torch.Tensor,
    *,
    boundaries: torch.Tensor,
    count_out: torch.Tensor,
    gaps_out: torch.Tensor,
    xors_out: torch.Tensor,
    boundaries_out: torch.Tensor,
) -> None:
    """Find changed words in two int16 vectors without synchronizing the host.

    If ``count_out`` fits in the output buffers, it gives the number of valid
    gaps and XORs. Otherwise it is one more than the buffer capacity. Each gap
    counts the unchanged words since the previous change; the first counts from
    word 0. For each word of the ascending ``boundaries`` (int64), the three rows
    of ``boundaries_out`` give the number of changes before it, the first changed
    word at or after it, and the last changed word before it.

    E.g. words 2, 3 and 7 changed, and boundaries [0, 3]: gaps [2, 0, 3] and
    ``boundaries_out`` [[0, 1], [2, 3], [-, 2]] (the first entry's last changed
    word is unused).
    """
    # TODO: Use a device-side branch (e.g. in a fused kernel) to report overflow
    # and skip XORs and sparse output copies without a host sync.

    # Request one more index than the output can hold. If the extra slot is not
    # the fill value (one past the last word), at least one changed word won't
    # fit. The fill keeps positions ascending for searchsorted.
    num_words = new.numel()
    positions = torch.nonzero_static(
        new != original, size=gaps_out.numel() + 1, fill_value=num_words
    ).view(-1)
    count_out.copy_((positions < num_words).sum(dtype=torch.int32))
    index = torch.searchsorted(positions[:-1], boundaries)
    boundaries_out.copy_(
        torch.stack(
            [
                index,
                positions.index_select(0, index),
                positions.index_select(0, (index - 1).clamp_min_(0)),
            ]
        ),
        non_blocking=True,
    )
    positions = positions[:-1]
    # Cast on-device to avoid a pageable temporary in a casting D2H copy.
    gaps_out.copy_(
        torch.diff(positions, prepend=positions.new_full((1,), -1)).sub_(1).int(),
        non_blocking=True,
    )
    positions = positions.clamp_max_(num_words - 1)
    xors_out.copy_(
        new.index_select(0, positions).bitwise_xor_(
            original.index_select(0, positions)
        ),
        non_blocking=True,
    )


def _encode_record(gaps: list[np.ndarray], xors: list[np.ndarray]) -> np.ndarray:
    """Pack one changed piece's gaps and matching XORs, each given in fragments.

    A gap counts the unchanged words before a change, from the piece's beginning:
    for example, changed words [2, 3, 7] with XORs [1, 4, 8] have gaps [2, 0, 3].
    The record stores the gap width (2 bytes per gap here), then the gaps, then
    the XORs.
    """
    num_changes = sum(fragment.size for fragment in gaps)
    gap_dtype = (
        np.uint16
        if max(int(fragment.max()) for fragment in gaps) < 1 << 16
        else np.uint32
    )
    gap_itemsize = np.dtype(gap_dtype).itemsize
    record = np.empty(1 + num_changes * (gap_itemsize + _WORD_NBYTES), dtype=np.uint8)
    record[0] = gap_itemsize
    split = 1 + num_changes * gap_itemsize
    # The views may be unaligned (e.g. 2-byte gaps from byte 1): numpy copies them.
    np.concatenate(gaps, out=record[1:split].view(gap_dtype), casting="unsafe")
    np.concatenate(xors, out=record[split:].view(np.int16))
    return record


def _decode_record(record: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a record into its gaps and XORs without copying."""
    if not record.size or record[0] not in (2, 4):
        raise ValueError("invalid sparse XOR record")
    gap_itemsize = int(record[0])
    payload = record[1:]
    num_changes, remainder = divmod(payload.size, gap_itemsize + _WORD_NBYTES)
    if not num_changes or remainder:
        raise ValueError("invalid sparse XOR record")
    split = num_changes * gap_itemsize
    gaps = payload[:split].view(np.uint16 if gap_itemsize == 2 else np.uint32)
    return gaps, payload[split:].view(np.int16)


class _Window(NamedTuple):
    """A ``[start, end)`` byte range in the trainer's staging buffer.

    ``pieces`` lists every staged piece that overlaps the range, and
    ``boundaries`` the window-relative words where those pieces start and end
    within it, ascending, with the column of each in ``boundary_changes``. The
    host buffers hold the int32 gaps and int16 XORs of the window's changes, up
    to its change capacity, and ``_diff_tensor``'s three rows per boundary.
    """

    start: int
    end: int
    pieces: list[StagingCopy]
    boundaries: dict[int, int]
    gaps: torch.Tensor
    xors: torch.Tensor
    boundary_changes: torch.Tensor


class _WindowDiff:
    """Stage a sparse diff against the previous model state one window at a time.

    The caller retains the current full buffer for fallback. ``allocate`` takes a
    number of elements and a dtype and returns an owning (optionally pinned) CPU
    tensor. Keep those owners alive across asynchronous copies.
    """

    def __init__(
        self,
        staging: torch.Tensor,
        pieces: list[StagingCopy],
        *,
        capacity_divisor: int,
        allocate: Callable[..., torch.Tensor],
    ) -> None:
        # Full CPU snapshot: read the previous values, then overwrite them.
        self._staging = staging
        # Copies that fill the staging buffer, in byte-offset order.
        self.pieces = sorted(pieces, key=lambda piece: piece.byte_offset)
        for piece in self.pieces:
            _validate_word_range(piece.key, piece.byte_offset, piece.view.nbytes)

        # If there's nothing to send, the buffer holds only a dummy byte.
        staging_nbytes = staging.numel() if pieces else 0

        # Split the buffer into 64 MiB windows; the last one can be smaller.
        bounds = [
            (start, min(start + _WINDOW_NBYTES, staging_nbytes))
            for start in range(0, staging_nbytes, _WINDOW_NBYTES)
        ]
        # List the pieces each window needs to copy. A piece that crosses a
        # window boundary appears in both lists.
        window_pieces: list[list[StagingCopy]] = [[] for _ in bounds]
        for piece in self.pieces:
            for index in self._windows_of(piece):
                window_pieces[index].append(piece)

        # Give each window room to store the gaps and XORs of up to
        # 1 / capacity_divisor of its words, rounded up.
        self._windows = []
        for (start, end), members in zip(bounds, window_pieces, strict=True):
            capacity = _capacity(end - start, capacity_divisor)
            boundaries = sorted(
                {
                    (min(max(byte, start), end) - start) // _WORD_NBYTES
                    for piece in members
                    for byte in (
                        piece.byte_offset,
                        piece.byte_offset + piece.view.nbytes,
                    )
                }
            )
            self._windows.append(
                _Window(
                    start,
                    end,
                    members,
                    {word: column for column, word in enumerate(boundaries)},
                    allocate(capacity, dtype=torch.int32),
                    allocate(capacity, dtype=torch.int16),
                    allocate(3 * max(len(boundaries), 1), dtype=torch.long).view(3, -1),
                )
            )
        # Every window's boundaries, back to back, to copy to the device in one
        # copy on the first ``stage``; then each window's slice there.
        boundaries = [word for window in self._windows for word in window.boundaries]
        self._host_boundaries = allocate(max(len(boundaries), 1), dtype=torch.long)
        self._host_boundaries[: len(boundaries)] = torch.tensor(
            boundaries, dtype=torch.long
        )
        self._device_boundaries: list[torch.Tensor] | None = None

        # CPU buffer with one changed-word count per window for the current push.
        self._counts = allocate(max(len(bounds), 1), dtype=torch.int32)
        # Streams that upload and download windows while others are diffed;
        # created on the first ``stage``, on the local tensors' device.
        self._copy_streams: tuple[torch.Stream, torch.Stream] | None = None
        # Total byte budget for sending this rank's delta records.
        self.capacity_nbytes = _deltas_nbytes(
            sum(window.gaps.numel() for window in self._windows)
        )

    @staticmethod
    def _windows_of(piece: StagingCopy) -> range:
        """Return the indices of all windows that overlap the piece's bytes.

        If the piece ends exactly at a window boundary, the next window is
        not included.
        """
        return range(
            piece.byte_offset // _WINDOW_NBYTES,
            -(-(piece.byte_offset + piece.view.nbytes) // _WINDOW_NBYTES),
        )

    def stage(self, local_tensors: dict[str, torch.Tensor]) -> None:
        """Diff each window before replacing it with the new values.

        ``local_tensors`` holds the new trainer-local tensors by state dict key.
        Slice each piece before casting it to the staging view's dtype.
        """
        if not self.pieces:
            return

        device = local_tensors[self.pieces[0].key].device
        if any(tensor.device != device for tensor in local_tensors.values()):
            raise ValueError(
                "delta staging requires all local tensors on the same device"
            )
        counts = torch.empty(len(self._windows), dtype=torch.int32, device=device)

        # On an accelerator, pipeline the windows over three streams: ``upload``
        # copies window i + 2 to the device while the current stream diffs window i
        # and ``download`` copies window i - 1's new values back. Each direction
        # alternates between two device buffers; events keep a buffer from being
        # refilled before its last reader is done. On CPU, all run in order.
        pipelined = device.type != "cpu"
        if pipelined and self._copy_streams is None:
            self._copy_streams = (torch.Stream(device), torch.Stream(device))
        compute = torch.accelerator.current_stream(device) if pipelined else None
        upload, download = self._copy_streams if pipelined else (None, None)
        if self._device_boundaries is None:
            sizes = [len(window.boundaries) for window in self._windows]
            device_boundaries = self._host_boundaries.to(device, non_blocking=True)
            self._device_boundaries = list(device_boundaries[: sum(sizes)].split(sizes))

        def wait(stream: torch.Stream | None, event: torch.Event | None) -> None:
            if stream is not None and event is not None:
                stream.wait_event(event)

        def record(stream: torch.Stream | None) -> torch.Event | None:
            return None if stream is None else stream.record_event()

        originals = [
            torch.empty(_WINDOW_NBYTES, dtype=torch.uint8, device=device)
            for _ in range(2)
        ]
        news = [torch.empty_like(original) for original in originals]
        # Per buffer: the last event its next writer waits for, and the event its
        # next reader waits for.
        diffed: list[torch.Event | None] = [None, None]
        uploaded: list[torch.Event | None] = [None, None]
        downloaded: list[torch.Event | None] = [None, None]

        def upload_window(index: int) -> None:
            window = self._windows[index]
            buffer = index % 2
            wait(upload, diffed[buffer])
            with upload or nullcontext():
                originals[buffer][: window.end - window.start].copy_(
                    self._staging[window.start : window.end], non_blocking=True
                )
            uploaded[buffer] = record(upload)

        for index in range(min(2, len(self._windows))):
            upload_window(index)
        # Record changed-word positions and XORs, then save the new window.
        for index, window in enumerate(self._windows):
            buffer = index % 2
            nbytes = window.end - window.start
            wait(compute, uploaded[buffer])
            wait(compute, downloaded[buffer])
            original = originals[buffer][:nbytes]
            new = news[buffer][:nbytes]
            new.copy_(original)  # Preserve padding between pieces.
            # Fill this window with new values from the pieces that overlap it.
            for piece in window.pieces:
                local_slice = local_tensors[piece.key][piece.local_index]
                data = (
                    local_slice.to(piece.view.dtype)
                    .contiguous()
                    .view(-1)
                    .view(torch.uint8)
                )
                lo = max(window.start, piece.byte_offset)
                hi = min(window.end, piece.byte_offset + piece.view.nbytes)
                new[lo - window.start : hi - window.start].copy_(
                    data[lo - piece.byte_offset : hi - piece.byte_offset]
                )
            _diff_tensor(
                original.view(torch.int16),
                new.view(torch.int16),
                boundaries=self._device_boundaries[index],
                count_out=counts[index],
                gaps_out=window.gaps,
                xors_out=window.xors,
                boundaries_out=window.boundary_changes,
            )
            diffed[buffer] = record(compute)
            wait(download, diffed[buffer])
            with download or nullcontext():
                self._staging[window.start : window.end].copy_(new, non_blocking=True)
            downloaded[buffer] = record(download)
            if index + 2 < len(self._windows):
                upload_window(index + 2)
        if compute is not None:
            # Order the copies before later work on the current stream, which may
            # free the buffers or read the staging buffer.
            compute.wait_stream(upload)
            compute.wait_stream(download)

        self._counts[: counts.numel()].copy_(counts, non_blocking=True)

    def change_counts(self) -> list[int] | None:
        """Return the count per window, or None if any window exceeds capacity."""
        counts = self._counts[: len(self._windows)].tolist()
        if any(
            count > window.gaps.numel()
            for count, window in zip(counts, self._windows, strict=True)
        ):
            return None
        return counts

    def changes_for_piece(
        self, piece: StagingCopy
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        """Return this piece's gaps and XORs, one fragment per window it has
        changes in, or None if unchanged.

        Rewrites each fragment's first gap in place (it counted from the previous
        change in its window, or from word 0) to count from the piece's previous
        change, or from its beginning.
        """
        gaps: list[np.ndarray] = []
        xors: list[np.ndarray] = []
        # The piece-relative word of the piece's last change so far.
        previous = -1
        for index in self._windows_of(piece):
            window = self._windows[index]
            # Where this piece starts and ends in this window, in window words.
            lo = (max(piece.byte_offset, window.start) - window.start) // _WORD_NBYTES
            hi = (
                min(piece.byte_offset + piece.view.nbytes, window.end) - window.start
            ) // _WORD_NBYTES
            rows = window.boundary_changes.numpy()
            first_change, first_word, _ = rows[:, window.boundaries[lo]]
            end_change, _, last_word = rows[:, window.boundaries[hi]]
            if first_change == end_change:
                continue
            # The window's word 0 in piece-relative words (negative if the piece
            # starts in this window).
            window_word = (window.start - piece.byte_offset) // _WORD_NBYTES
            fragment = window.gaps[first_change:end_change].numpy().view(np.uint32)
            fragment[0] = first_word + window_word - previous - 1
            previous = last_word + window_word
            gaps.append(fragment)
            xors.append(window.xors[first_change:end_change].numpy())

        return (gaps, xors) if gaps else None


class PieceWords(NamedTuple):
    """Where a piece's 16-bit words are in a contiguous tensor: a box of up to
    three dims, ``[blocks, rows, cols]`` in staged order. Word ``p`` of the piece
    is at word ``first + b * block_stride + r * row_stride + c`` of the tensor,
    where ``p = (b * rows + r) * cols + c``.

    E.g. a ``[4, 2]`` bf16 column piece at column 2 of a ``[4, 6]`` shard:
    ``PieceWords(first=2, rows=4, cols=2, block_stride=0, row_stride=6)``. A
    contiguous piece at word 10: ``PieceWords(10, 1, 1, 1, 0)``.
    """

    first: int
    rows: int
    cols: int
    block_stride: int
    row_stride: int


@dataclass(slots=True, eq=False)
class _SparseXorBatch:
    """Changes for one load group, packed by key for one cumulative sum."""

    gaps: torch.Tensor
    """One 32-bit gap per change, stored in an int32 tensor."""
    xors: torch.Tensor
    """One int16 XOR per change, in the same order as the gaps."""
    starts: torch.Tensor
    """Index of each piece's first change in the packed arrays."""
    shifts: torch.Tensor
    """Corrections that restart the running sum at each piece's offset in its key."""
    keys: dict[str, tuple[int, int]]
    """The half-open slice of gaps and XORs for each state dict key."""
    has_unsigned_gaps: bool
    """Whether to read gaps as unsigned 32-bit (needed when any gap exceeds the
    signed int32 range)."""
    pieces: list[tuple[str, int, int]]
    """Each piece, in change order: its key, its first word in that key (staged
    layout), and the index of its first change (as ``starts``)."""

    @classmethod
    def pack(
        cls,
        changes: list[tuple[str, int, np.ndarray, np.ndarray]],
        *,
        allocate: Callable[..., torch.Tensor],
    ) -> _SparseXorBatch:
        """Pack the changes for one load group, grouped by state dict key.

        Args:
            changes: One entry per changed piece: its key, its word offset
                within that key, its gaps (uint16 or uint32), and its XORs (int16).
            allocate: Allocator for the batch's CPU buffers.
        """
        num_changes = sum(gaps.size for _, _, gaps, _ in changes)
        gaps = allocate(num_changes, dtype=torch.int32)
        xors = allocate(num_changes, dtype=torch.int16)
        gaps_np, xors_np = gaps.numpy().view(np.uint32), xors.numpy()
        starts, shifts, keys, pieces = [], [], {}, []
        start = previous_end = 0
        has_unsigned_gaps = False
        for key, offset, piece_gaps, piece_xors in sorted(changes, key=lambda c: c[0]):
            end = start + piece_gaps.size
            gaps_np[start:end] = piece_gaps
            xors_np[start:end] = piece_xors
            if piece_gaps.dtype == np.uint32 and int(piece_gaps.max()) >= 1 << 31:
                has_unsigned_gaps = True
            # Shift at the first change so the running sum restarts at this
            # piece's offset rather than continuing from the preceding piece.
            starts.append(start)
            shifts.append(offset - previous_end)
            pieces.append((key, offset, start))
            previous_end = offset + int(piece_gaps.sum(dtype=np.int64)) + (end - start)
            first, _ = keys.get(key, (start, end))
            keys[key] = (first, end)
            start = end
        starts_tensor = allocate(len(starts), dtype=torch.long)
        shifts_tensor = allocate(len(shifts), dtype=torch.long)
        starts_tensor.numpy()[:] = starts
        shifts_tensor.numpy()[:] = shifts
        return cls(
            gaps,
            xors,
            starts_tensor,
            shifts_tensor,
            keys,
            has_unsigned_gaps,
            pieces,
        )

    def xor_into_(
        self,
        tensors: Mapping[str, torch.Tensor],
        layouts: Mapping[str, Mapping[int, PieceWords]],
    ) -> None:
        """Reconstruct positions once and apply every key's changes to
        ``tensors[key]`` in place (see ``DeltaRecordCodec.Batch.xor_into_``)."""
        device = tensors[next(iter(self.keys))].device
        non_blocking = device.type != "cpu"
        positions = self.gaps.to(device, non_blocking=non_blocking).long()
        if self.has_unsigned_gaps:
            positions.bitwise_and_(0xFFFFFFFF)
        positions.add_(1).index_add_(
            0,
            self.starts.to(device, non_blocking=non_blocking),
            self.shifts.to(device, non_blocking=non_blocking),
        )
        positions.cumsum_(0).sub_(1)
        xors = self.xors.to(device, non_blocking=non_blocking)
        _xor_pieces_(positions, xors, self.pieces, tensors, layouts, running_sums=False)


@dataclass(slots=True, eq=False)
class _DeviceSparseXorBatch:
    """Changes for one load group, decoded from their records on the records'
    device (e.g. a GPU), so ``xor_into_`` needs no positions pass."""

    steps: torch.Tensor
    """Running sum over the batch's changes of (gap + 1), int64: a change's word
    in its piece is its running sum minus that of the change before its piece's
    first change, minus 1."""
    xors: torch.Tensor
    """One int16 XOR per change, in the same order."""
    keys: set[str]
    """The state dict keys that have changes."""
    pieces: list[tuple[str, int, int]]
    """Each piece, in change order: its key, its first word in that key (staged
    layout), and the index of its first change."""

    @classmethod
    def pack(
        cls, changes: list[tuple[str, int, torch.Tensor, int]]
    ) -> _DeviceSparseXorBatch:
        """Pack one load group's changes from their records, on the records' device
        (e.g. a GPU), without synchronizing the host.

        Args:
            changes: One entry per changed piece: its key, its word offset within
                that key, its record (uint8, as ``_encode_record`` packs it), and
                its number of changes (from its header entry).

        A record's size and number of changes give its gap width, so the host
        knows where each gap and XOR is without reading the records, and the
        device reads them there. E.g. a 19-byte record with 3 changes has 4-byte
        gaps at bytes 1-12 and XORs at bytes 13-18.
        """
        first_record = changes[0][2]
        device = first_record.device
        if all(
            record.data_ptr() == previous.data_ptr() + previous.numel()
            for (_, _, previous, _), (_, _, record, _) in zip(changes, changes[1:])
        ):
            # Back to back already, e.g. in one receive buffer: view them as one.
            data = first_record.as_strided(
                (sum(record.numel() for _, _, record, _ in changes),),
                (1,),
            )
        else:
            data = torch.cat([record for _, _, record, _ in changes])
        # Per record, below. E.g. two records. ``data`` holds only the
        # records, which encode the changed words, not the weights:
        #   A: ``wk``'s one piece, which starts at word 0 of ``wk``. Words 2, 3 and
        #      7 changed, with XORs 1, 4 and 8: gaps 2, 0, 3, 2 bytes each.
        #   B: ``wq``'s second piece (``wq`` is split between two trainer ranks
        #      at word 100000), which starts at word 100000 of ``wq``. Its words 5
        #      and 70006 changed, with XORs 5 and 6: gaps 5, 70000, which need 4
        #      bytes each.
        #
        #   data:       byte  0      A's gap width (2)
        #               bytes 1-6    A's 3 gaps
        #               bytes 7-12   A's 3 XORs
        #               byte  13     B's gap width (4)
        #               bytes 14-21  B's 2 gaps
        #               bytes 22-25  B's 2 XORs
        #   changes:    [A0, A1, A2] [B0, B1]  (one [] per record; decoded as one
        #                                       flat list of 5 changes)
        #   positions:  [2, 3, 7] [100005, 170006]  (changed words)
        #
        # The number of changes in the records before it, i.e. where its changes
        # begin in ``changes`` (``starts``). E.g. [0, 3].
        cumsum_changes: list[int] = []
        # Its number of changes. E.g. [3, 2].
        counts: list[int] = []
        # Where its gaps begin in ``data``. E.g. [1, 14].
        gap_bytes: list[int] = []
        # Where its XORs begin in ``data``. E.g. [7, 22].
        xor_bytes: list[int] = []
        # Bytes per gap, 2 or 4. E.g. [2, 4].
        gap_itemsizes: list[int] = []
        keys = set()
        pieces = []
        byte = num_changes = 0
        for key, offset, record, count in changes:
            # [gap width (1 byte) | gaps | XORs (2 bytes each)]: the gap bytes must
            # split evenly into ``count`` gaps of 2 or 4 bytes.
            gap_itemsize, remainder = divmod(
                record.numel() - 1 - count * _WORD_NBYTES, max(count, 1)
            )
            if count < 1 or remainder or gap_itemsize not in (2, 4):
                raise ValueError("invalid sparse XOR record")
            cumsum_changes.append(num_changes)
            pieces.append((key, offset, num_changes))
            counts.append(count)
            gap_bytes.append(byte + 1)
            xor_bytes.append(byte + 1 + count * gap_itemsize)
            gap_itemsizes.append(gap_itemsize)
            keys.add(key)
            byte += record.numel()
            num_changes += count
        meta = torch.tensor(
            [cumsum_changes, counts, gap_bytes, xor_bytes, gap_itemsizes],
            dtype=torch.int64,
        )
        if device.type != "cpu":
            # Pinned, so the host does not block on the copy.
            meta = meta.pin_memory().to(device, non_blocking=True)
        (
            cumsum_changes,
            counts,
            gap_bytes,
            xor_bytes,
            gap_itemsizes,
        ) = meta.unbind(0)
        if device.type == "cuda":
            from torchtitan.rl.transport import _sparse_xor_triton

            # One kernel reads every change's (gap + 1) and XOR, as below.
            steps, xors = _sparse_xor_triton.decode_records(
                data, cumsum_changes, gap_bytes, xor_bytes, gap_itemsizes, num_changes
            )
        else:
            gaps, xors = cls._read_gaps_and_xors(
                data,
                cumsum_changes,
                counts,
                gap_bytes,
                xor_bytes,
                gap_itemsizes,
                num_changes,
            )
            # The host can't see the gaps: always read them as unsigned.
            steps = (gaps.long() & 0xFFFFFFFF) + 1
        # E.g. A's (gap + 1)s 3, 1, 4 and B's 6, 70001 give running sums 3, 4, 8,
        # 14, 70015: B's words are 14 - 8 - 1 = 5 and 70015 - 8 - 1 = 70006.
        return cls(steps.cumsum_(0), xors, keys, pieces)

    @staticmethod
    def _read_gaps_and_xors(
        data: torch.Tensor,
        cumsum_changes: torch.Tensor,
        counts: torch.Tensor,
        gap_bytes: torch.Tensor,
        xor_bytes: torch.Tensor,
        gap_itemsizes: torch.Tensor,
        num_changes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Every record's gaps (int32 bits) and XORs (int16) from ``data``, with
        torch ops (on CUDA, ``_sparse_xor_triton.decode_records`` instead)."""
        device = data.device
        # Per change: which record it is in, and its place in that record (0, 1,
        # ...). E.g. counts [3, 2] give change_record [0, 0, 0, 1, 1] and
        # change_in_record [0, 1, 2, 0, 1].
        change_record = torch.repeat_interleave(
            torch.arange(counts.numel(), device=device),
            counts,
            output_size=num_changes,
        )
        change_in_record = (
            torch.arange(num_changes, device=device) - cumsum_changes[change_record]
        )
        gap_itemsize = gap_itemsizes[change_record]
        # Gaps and XORs are little-endian integers, but a record can start at an
        # odd byte, where bytes can't be viewed as int16/int32: gather each value's
        # bytes into a new (aligned) tensor and view that. In the example, B1's gap
        # is at byte 14 + 1 * 4 = 18: bytes 18-21 viewed as int32 give 70000. A
        # 2-byte gap also gathers the 2 bytes after it (the next gap, or the XORs,
        # still in the record), then keeps its low 16 bits.
        gap_at = gap_bytes[change_record] + change_in_record * gap_itemsize
        gaps = data[gap_at[:, None] + torch.arange(4, device=device)]
        gaps = gaps.view(torch.int32).squeeze(-1)
        gaps = torch.where(gap_itemsize == 4, gaps, gaps & 0xFFFF)
        # XORs the same way, 2 bytes each: A's at bytes 7, 9, 11, B's at 22, 24.
        xor_at = xor_bytes[change_record] + change_in_record * _WORD_NBYTES
        xors = data[xor_at[:, None] + torch.arange(2, device=device)]
        return gaps, xors.view(torch.int16).squeeze(-1)

    def xor_into_(
        self,
        tensors: Mapping[str, torch.Tensor],
        layouts: Mapping[str, Mapping[int, PieceWords]],
    ) -> None:
        """Apply every key's changes to ``tensors[key]`` in place (see
        ``DeltaRecordCodec.Batch.xor_into_``). The tensors are on the batch's device."""
        _xor_pieces_(
            self.steps, self.xors, self.pieces, tensors, layouts, running_sums=True
        )


def _xor_pieces_(
    values: torch.Tensor,
    xors: torch.Tensor,
    pieces: list[tuple[str, int, int]],
    tensors: Mapping[str, torch.Tensor],
    layouts: Mapping[str, Mapping[int, PieceWords]],
    *,
    running_sums: bool,
) -> None:
    """XOR each change into the word of its piece's tensor that holds it; on CUDA,
    with one kernel.

    ``values`` holds each change's word in its key (staged layout), or with
    ``running_sums``, the running sum of (gap + 1) (``_DeviceSparseXorBatch.steps``).
    ``pieces`` gives each piece's key, its first word in that key, and its first
    change, in change order.
    """
    # Each piece's words in its tensor; staged-layout pieces are contiguous.
    piece_words = [
        layouts.get(key, {}).get(offset) or PieceWords(offset, 1, 1, 1, 0)
        for key, offset, _ in pieces
    ]
    for key, _, _ in pieces:
        assert tensors[key].is_contiguous(), f"{key}: needs a contiguous tensor"
    if values.device.type == "cuda":
        from torchtitan.rl.transport import _sparse_xor_triton

        # One row per piece; pinned, so the host does not block on the copy.
        table = torch.tensor(
            [
                [first, offset, tensors[key].data_ptr(), *words]
                for (key, offset, first), words in zip(pieces, piece_words)
            ],
            dtype=torch.int64,
        )
        _sparse_xor_triton.scatter_xor_(
            values,
            xors,
            *table.T.contiguous().pin_memory().to(values.device, non_blocking=True),
            running_sums=running_sums,
        )
        return
    ends = [first for _, _, first in pieces[1:]] + [values.numel()]
    for (key, offset, first), words, end in zip(pieces, piece_words, ends):
        # The piece's words in staged order, e.g. [0, 1, 2] for its first three.
        if running_sums:
            before = values[first - 1] if first else 0
            p = values[first:end] - before - 1
        else:
            p = values[first:end] - offset
        at = (
            words.first
            + p // (words.rows * words.cols) * words.block_stride
            + p // words.cols % words.rows * words.row_stride
            + p % words.cols
        )
        tensors[key].view(-1).view(torch.int16)[at] ^= xors[first:end]


class DeltaRecordCodec(Configurable, ABC):
    """Stage, encode, and decode model state dict deltas.

    Trainer:
        register_trainer() -> send buffer size
        Local weights -> encode() [stage -> wait -> encode] -> delta records

    Generator:
        receive_capacity_nbytes() -> receive buffer size
        Delta records -> decode() -> batches -> xor_into_()
    """

    class Batch(Protocol):
        """A load group's updates, independent of their encoding."""

        @property
        def keys(self) -> Collection[str]:
            """The state dict keys that have changes."""

        def xor_into_(
            self,
            tensors: Mapping[str, torch.Tensor],
            layouts: Mapping[str, Mapping[int, PieceWords]],
        ) -> None:
            """Apply every key's changes to ``tensors[key]`` in place.

            Each tensor is contiguous. ``layouts[key]`` maps each of the key's
            pieces, by its first word in the staged layout, to its words in the
            tensor; the tensors of other keys have the staged layout.
            """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pass

    # Trainer: set up staging and encode records.

    @abstractmethod
    def register_trainer(
        self,
        staging: torch.Tensor,
        pieces: list[StagingCopy],
        *,
        allocate: Callable[..., torch.Tensor],
    ) -> int:
        """Set up trainer staging and return the send buffer budget in bytes."""

    @abstractmethod
    async def encode(
        self,
        local_tensors: dict[str, torch.Tensor],
        *,
        executor: ThreadPoolExecutor,
        compress: Callable[[torch.Tensor], torch.Tensor] | None = None,
        stream: torch.Stream | None = None,
    ) -> Iterator[tuple[int, torch.Tensor, int] | None] | None:
        """Stage new values and return their delta records.

        Pass the staging stream for accelerator tensors, or None for CPU tensors.
        Items are (staging byte offset, record passed through ``compress``, or as
        is if None, number of changes in the record), or None for unchanged
        pieces. Return None instead of an iterator if the push needs a full read.
        Consume the iterator before encoding another push.
        """

    # Generator: size the receive buffer and decode records into batches.

    @abstractmethod
    def receive_capacity_nbytes(self, pieces: Iterable[tuple[str, int, int]]) -> int:
        """Budget receive bytes for (key, byte offset within key, byte size) entries."""

    def warm_up(self, device: torch.device) -> None:
        """Prepare ``device`` for this side's work (e.g. load or compile its
        kernels), so the first push or load does not pay for it. Does nothing by
        default."""

    @abstractmethod
    def decode(
        self,
        records: Iterable[tuple[int, str, int, torch.Tensor, int]],
        *,
        executor: ThreadPoolExecutor | None,
        allocate: Callable[..., torch.Tensor],
        decompress: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[int, Batch]:
        """Decode received records into one batch of updates per load group.

        Each entry in ``records`` is one piece's record:

        - group: the load group of the piece's key, i.e. which weight load
          applies it;
        - key: the state dict key the piece is part of;
        - byte offset within key: where the piece starts in this generator
          rank's shard of the key;
        - payload: the record's bytes as received, still compressed if the
          trainer compressed them;
        - number of changes: in the record, from its header entry.

        E.g. ``wq`` in load group 0, and ``wk`` in load group 1 split across two
        trainer ranks, so it has two pieces::

            records:  [(0, "wq", 0, wq_record, 12),
                       (1, "wk", 0, wk_record_from_trainer_1, 3),
                       (1, "wk", 64, wk_record_from_trainer_0, 5)]
            returns:  {0: Batch(keys={"wq"}), 1: Batch(keys={"wk"})}

        ``decompress`` undoes the trainer's compression (None if records are
        uncompressed), ``allocate`` makes the batches' buffers, and ``executor``
        runs CPU work (None for a decoder that has none). Batches own their data, so the
        received bytes can be reused once this returns, or, for records on a device,
        by work ordered after this on the current stream.
        """


class _SparseXorDecoder(ABC):
    """How a generator decodes sparse XOR records into one batch per load group,
    for ``SparseXorRecordCodec.decode``."""

    @abstractmethod
    def decode(
        self,
        records: Iterable[tuple[int, str, int, torch.Tensor, int]],
        *,
        executor: ThreadPoolExecutor | None,
        allocate: Callable[..., torch.Tensor],
        decompress: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[int, DeltaRecordCodec.Batch]:
        """See ``DeltaRecordCodec.decode``."""


class _CpuSparseXorDecoder(_SparseXorDecoder):
    """Decompresses and splits records on CPU threads, then packs each load group's
    changes into batches whose positions ``xor_into_`` rebuilds on the load's
    device (``_SparseXorBatch``)."""

    def decode(
        self,
        records: Iterable[tuple[int, str, int, torch.Tensor, int]],
        *,
        executor: ThreadPoolExecutor | None,
        allocate: Callable[..., torch.Tensor],
        decompress: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[int, DeltaRecordCodec.Batch]:
        """Decode records into one batch per load group (see
        ``DeltaRecordCodec.decode``).
        """
        assert executor is not None, "the CPU decoder decodes on a thread pool"

        def decode_piece(
            record: tuple[int, str, int, torch.Tensor, int],
        ) -> tuple[int, str, int, np.ndarray, np.ndarray]:
            group, key, byte_offset, payload, _ = record
            if decompress is not None:
                payload = decompress(payload)
            gaps, xors = _decode_record(payload.numpy())
            return group, key, byte_offset // _WORD_NBYTES, gaps, xors

        # Two passes on the thread pool, one after the other; each runs its tasks in
        # parallel. First decompress and split every record (one task per piece).
        # Once all are done, pack each load group's pieces into one batch (one task
        # per group), since a group needs all its pieces. E.g. 3 records in groups
        # [0, 1, 1] run 3 decode tasks, then 2 pack tasks: group 0's one piece and
        # group 1's two pieces.
        groups = defaultdict(list)
        for group, key, word_offset, gaps, xors in executor.map(decode_piece, records):
            groups[group].append((key, word_offset, gaps, xors))
        batches = executor.map(
            lambda group: _SparseXorBatch.pack(group, allocate=allocate),
            groups.values(),
        )
        return dict(zip(groups, batches, strict=True))


class SparseXorRecordCodec(DeltaRecordCodec):
    """Encode and prepare sparse XOR updates for application."""

    @dataclass(kw_only=True, slots=True)
    class Config(DeltaRecordCodec.Config):
        capacity_divisor: int = 16
        """Cap each 64 MiB window at 1 / divisor changed words, else read the push
        whole. At 16, the record buffers budget 8 MiB per 64 MiB covered (four bytes
        per allowed 2-byte word). This gives headroom over the roughly 2% change
        rate measured on Qwen3.5-27B without provisioning for a dense update. The
        trainer and generator must use the same value."""

        def __post_init__(self) -> None:
            if self.capacity_divisor < 1:
                raise ValueError(
                    f"capacity_divisor must be at least 1, got {self.capacity_divisor}"
                )

    def __init__(self, config: Config, *, decode_on_device: bool = False):
        """``decode_on_device`` decodes records where they are, e.g. GPU staging
        (``_DeviceSparseXorDecoder``), instead of on CPU threads
        (``_CpuSparseXorDecoder``)."""
        self._capacity_divisor = config.capacity_divisor
        self._decoder = (
            _DeviceSparseXorDecoder() if decode_on_device else _CpuSparseXorDecoder()
        )
        self._window_diff: _WindowDiff | None = None

    def register_trainer(
        self,
        staging: torch.Tensor,
        pieces: list[StagingCopy],
        *,
        allocate: Callable[..., torch.Tensor],
    ) -> int:
        """Set up the trainer's diff buffers and return the record byte budget."""
        self._window_diff = _WindowDiff(
            staging,
            pieces,
            capacity_divisor=self._capacity_divisor,
            allocate=allocate,
        )
        return self._window_diff.capacity_nbytes

    def warm_up(self, device: torch.device) -> None:
        """On a trainer (after ``register_trainer``), run the diff once on
        ``device``: loading its kernels took over 4 s of the first push on GB300.
        On a generator, compile the CUDA decode and apply kernels
        (``_sparse_xor_triton``)."""
        if device.type == "cpu":
            return
        if self._window_diff is not None:
            words = torch.zeros(2, dtype=torch.int16, device=device)
            _diff_tensor(
                words,
                words + 1,
                boundaries=torch.zeros(1, dtype=torch.long, device=device),
                count_out=torch.empty((), dtype=torch.int32, device=device),
                gaps_out=torch.empty(1, dtype=torch.int32, pin_memory=True),
                xors_out=torch.empty(1, dtype=torch.int16, pin_memory=True),
                boundaries_out=torch.empty(3, 1, dtype=torch.long, pin_memory=True),
            )
            torch.accelerator.synchronize(device)
        elif device.type == "cuda":
            from torchtitan.rl.transport import _sparse_xor_triton

            _sparse_xor_triton.warm_up(device)

    def receive_capacity_nbytes(self, pieces: Iterable[tuple[str, int, int]]) -> int:
        """Budget for pieces given as (key, byte offset in the key, byte size)."""
        capacity = 0
        for key, byte_offset, nbytes in pieces:
            _validate_word_range(key, byte_offset, nbytes)
            capacity += _capacity(nbytes, self._capacity_divisor)
        return _deltas_nbytes(capacity)

    async def encode(
        self,
        local_tensors: dict[str, torch.Tensor],
        *,
        executor: ThreadPoolExecutor,
        compress: Callable[[torch.Tensor], torch.Tensor] | None = None,
        stream: torch.Stream | None = None,
    ) -> Iterator[tuple[int, torch.Tensor, int] | None] | None:
        """Stage and encode changes, or return None if a window exceeds capacity."""
        window_diff = self._window_diff
        assert window_diff is not None
        with stream if stream is not None else nullcontext(), torch.no_grad():
            window_diff.stage(local_tensors)
        return await asyncio.to_thread(self._encode_staged, executor, compress, stream)

    def _encode_staged(
        self,
        executor: ThreadPoolExecutor,
        compress: Callable[[torch.Tensor], torch.Tensor] | None,
        stream: torch.Stream | None,
    ) -> Iterator[tuple[int, torch.Tensor, int] | None] | None:
        window_diff = self._window_diff
        assert window_diff is not None
        # The counts and sparse outputs must reach CPU before workers read them.
        if stream is not None:
            stream.synchronize()
        if window_diff.change_counts() is None:
            return None

        def encode_piece(piece: StagingCopy) -> tuple[int, torch.Tensor, int] | None:
            changes = window_diff.changes_for_piece(piece)
            if changes is None:
                return None
            record = torch.from_numpy(_encode_record(*changes))
            return (
                piece.byte_offset,
                record if compress is None else compress(record),
                sum(positions.size for positions in changes[0]),
            )

        return executor.map(encode_piece, window_diff.pieces)

    def decode(
        self,
        records: Iterable[tuple[int, str, int, torch.Tensor, int]],
        *,
        executor: ThreadPoolExecutor | None,
        allocate: Callable[..., torch.Tensor],
        decompress: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[int, DeltaRecordCodec.Batch]:
        """Decode records into one batch per load group with the codec's decoder
        (see ``DeltaRecordCodec.decode``).
        """
        return self._decoder.decode(
            records, executor=executor, allocate=allocate, decompress=decompress
        )


class _DeviceSparseXorDecoder(_SparseXorDecoder):
    """Decodes uncompressed records on the device that holds them, e.g. GPU
    staging, without a host sync or CPU threads (``_DeviceSparseXorBatch.pack``):
    each record's number of changes, from its header entry, gives its layout."""

    def decode(
        self,
        records: Iterable[tuple[int, str, int, torch.Tensor, int]],
        *,
        executor: ThreadPoolExecutor | None,
        allocate: Callable[..., torch.Tensor],
        decompress: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[int, DeltaRecordCodec.Batch]:
        """Decode records into one batch per load group (see
        ``DeltaRecordCodec.decode``) on the records' device. ``executor`` and
        ``allocate`` are unused. The decode is queued on the current stream, so
        only work ordered after it on that stream may reuse the received bytes.

        Raises:
            ValueError: if ``decompress`` is set: records must be uncompressed.
        """
        if decompress is not None:
            raise ValueError("the device decoder decodes uncompressed records")
        groups = defaultdict(list)
        for group, key, byte_offset, payload, num_changes in records:
            groups[group].append(
                (key, byte_offset // _WORD_NBYTES, payload, num_changes)
            )
        return {
            group: _DeviceSparseXorBatch.pack(changes)
            for group, changes in groups.items()
        }
