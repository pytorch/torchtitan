# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for sparse XOR delta records on CUDA.

A load group's changes are flat arrays of segments (one per record, i.e. per
piece), each segment described by one row of small per-segment tables. Each kernel handles a
block of changes and finds every change's segment by binary search over the
segments' first change indices, so one launch covers the whole group instead of
several small kernels per segment.
"""

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _segment(index, firsts, num_segments, search_steps):
    """The segment of each change: the last ``s`` with ``firsts[s] <= index``,
    after ``search_steps`` (at least log2(num_segments) + 1) halvings.

    ``firsts`` is ascending and ``firsts[0] == 0``.
    """
    lo = tl.zeros(index.shape, tl.int64)
    hi = tl.full(index.shape, num_segments, tl.int64)
    for _ in range(search_steps):
        mid = (lo + hi) // 2
        go_right = tl.load(firsts + mid, mask=mid < hi, other=0) <= index
        lo = tl.where(go_right & (mid < hi), mid, lo)
        hi = tl.where(go_right | (mid >= hi), hi, mid)
    return lo


# Sizes, and the alignment of the record bytes and per-record table rows, vary
# every load: don't compile a variant per value.
@triton.jit(
    do_not_specialize=[
        "data",
        "firsts",
        "gap_bytes",
        "xor_bytes",
        "gap_itemsizes",
        "num_records",
        "num_changes",
        "search_steps",
    ]
)
def _decode_records(
    data,
    firsts,
    gap_bytes,
    xor_bytes,
    gap_itemsizes,
    num_records,
    steps_out,
    xors_out,
    num_changes,
    search_steps,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < num_changes
    record = _segment(index, firsts, num_records, search_steps)
    in_record = index - tl.load(firsts + record, mask=mask, other=0)
    width = tl.load(gap_itemsizes + record, mask=mask, other=2)
    # Little-endian gaps and XORs, a byte at a time: records start at any byte.
    at = tl.load(gap_bytes + record, mask=mask, other=0) + in_record * width
    wide = mask & (width == 4)
    # Assemble in int64, then keep the low bits.
    gap = tl.load(data + at, mask=mask, other=0).to(tl.int64)
    gap |= tl.load(data + at + 1, mask=mask, other=0).to(tl.int64) << 8
    gap |= tl.load(data + at + 2, mask=wide, other=0).to(tl.int64) << 16
    gap |= tl.load(data + at + 3, mask=wide, other=0).to(tl.int64) << 24
    tl.store(steps_out + index, gap + 1, mask=mask)
    at = tl.load(xor_bytes + record, mask=mask, other=0) + in_record * 2
    xor = tl.load(data + at, mask=mask, other=0).to(tl.int32)
    xor |= tl.load(data + at + 1, mask=mask, other=0).to(tl.int32) << 8
    tl.store(xors_out + index, xor.to(tl.int16), mask=mask)


@triton.jit(
    do_not_specialize=[
        "num_changes",
        "firsts",
        "offsets",
        "addresses",
        "words_first",
        "rows",
        "cols",
        "block_strides",
        "row_strides",
        "num_pieces",
        "search_steps",
    ]
)
def _scatter_xor(
    positions,
    xors,
    num_changes,
    firsts,
    offsets,
    addresses,
    words_first,
    rows,
    cols,
    block_strides,
    row_strides,
    num_pieces,
    search_steps,
    RUNNING_SUMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < num_changes
    piece = _segment(index, firsts, num_pieces, search_steps)
    # The change's word in its piece, in staged order, then in its tensor.
    value = tl.load(positions + index, mask=mask, other=0)
    if RUNNING_SUMS:
        first = tl.load(firsts + piece, mask=mask, other=0)
        before = tl.load(positions + first - 1, mask=mask & (first > 0), other=0)
        p = value - before - 1
    else:
        p = value - tl.load(offsets + piece, mask=mask, other=0)
    piece_cols = tl.load(cols + piece, mask=mask, other=1)
    piece_rows = tl.load(rows + piece, mask=mask, other=1)
    row = p // piece_cols
    word = (
        tl.load(words_first + piece, mask=mask, other=0)
        + row // piece_rows * tl.load(block_strides + piece, mask=mask, other=0)
        + row % piece_rows * tl.load(row_strides + piece, mask=mask, other=0)
        + p % piece_cols
    )
    address = tl.load(addresses + piece, mask=mask, other=0) + word * 2
    words = address.to(tl.pointer_type(tl.int16))
    xor = tl.load(xors + index, mask=mask, other=0)
    tl.store(words, tl.load(words, mask=mask, other=0) ^ xor, mask=mask)


def _search_steps(num_segments: int) -> int:
    return max(num_segments, 1).bit_length()


def decode_records(
    data: torch.Tensor,
    firsts: torch.Tensor,
    gap_bytes: torch.Tensor,
    xor_bytes: torch.Tensor,
    gap_itemsizes: torch.Tensor,
    num_changes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read every change's (gap + 1) (int64, gaps unsigned) and XOR (int16) from
    the records in ``data``.

    The int64 per-record tables give each record's first change index, the bytes
    in ``data`` where its gaps and XORs start, and its gap width (2 or 4 bytes).
    """
    steps = torch.empty(num_changes, dtype=torch.int64, device=data.device)
    xors = torch.empty(num_changes, dtype=torch.int16, device=data.device)
    if num_changes:
        _decode_records[(triton.cdiv(num_changes, _BLOCK),)](
            data,
            firsts,
            gap_bytes,
            xor_bytes,
            gap_itemsizes,
            firsts.numel(),
            steps,
            xors,
            num_changes,
            _search_steps(firsts.numel()),
            BLOCK=_BLOCK,
        )
    return steps, xors


def scatter_xor_(
    positions: torch.Tensor,
    xors: torch.Tensor,
    firsts: torch.Tensor,
    offsets: torch.Tensor,
    addresses: torch.Tensor,
    words_first: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    block_strides: torch.Tensor,
    row_strides: torch.Tensor,
    *,
    running_sums: bool,
) -> None:
    """XOR ``xors[i]`` into the 16-bit word of its piece's tensor that holds the
    piece's word ``positions[i] - offsets[piece]``; with ``running_sums``,
    ``positions`` holds running sums of (gap + 1) instead, and the piece's word is
    ``positions[i] - positions[firsts[piece] - 1] - 1`` (``- 0 - 1`` for change 0).

    Piece ``k`` owns changes ``firsts[k]`` up to ``firsts[k + 1]`` (ascending, from
    0); its tensor's data starts at device address ``addresses[k]``, and the last
    five int64 tables are its ``PieceWords``. Changes must not repeat a word.
    """
    num_changes = positions.numel()
    if num_changes:
        _scatter_xor[(triton.cdiv(num_changes, _BLOCK),)](
            positions,
            xors,
            num_changes,
            firsts,
            offsets,
            addresses,
            words_first,
            rows,
            cols,
            block_strides,
            row_strides,
            firsts.numel(),
            _search_steps(firsts.numel()),
            RUNNING_SUMS=running_sums,
            BLOCK=_BLOCK,
        )


def warm_up(device: torch.device) -> None:
    """Compile both kernels on ``device`` with one tiny record, so the first load
    does not (about 1.3 s for Qwen3.5-27B)."""
    # One record: gap width 2, gap 0, XOR 1.
    data = torch.tensor([2, 0, 0, 1, 0], dtype=torch.uint8, device=device)
    table = torch.tensor([0, 1, 3, 2], dtype=torch.int64, device=device)
    steps, xors = decode_records(data, *table.view(4, 1), num_changes=1)
    words = torch.zeros(1, dtype=torch.int16, device=device)
    piece = torch.tensor(
        [0, 0, words.data_ptr(), 0, 1, 1, 1, 0], dtype=torch.int64, device=device
    )
    # Word 0 of ``words`` as a running sum of (gap + 1), and as a position.
    running_sum = steps.cumsum(0)
    scatter_xor_(running_sum, xors, *piece.view(8, 1), running_sums=True)
    scatter_xor_(running_sum - 1, xors, *piece.view(8, 1), running_sums=False)
