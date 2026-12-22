# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from torchtitan.rl.transport import model_state_dict_delta_encoding as encoding
from torchtitan.rl.transport.model_state_dict import StagingCopy
from torchtitan.rl.transport.model_state_dict_delta_encoding import (
    PieceWords,
    SparseXorRecordCodec,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def pinned_buffer(numel: int, *, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
    return torch.empty(numel, dtype=dtype, pin_memory=True)


def test_sparse_xor_round_trip_on_cuda_side_stream(monkeypatch):
    """The trainer diffs on a side stream with non-blocking copies into pinned
    memory, which the CPU workers read only after the stream synchronizes."""
    monkeypatch.setattr(encoding, "_WINDOW_NBYTES", 1 << 20)
    numel = 3 * (1 << 20) // 2  # 1.5M bf16 words: 3 windows.
    previous = torch.randn(numel, device="cuda").to(torch.bfloat16)
    staging = pinned_buffer(previous.nbytes)
    staging.view(torch.bfloat16).copy_(previous)
    words = staging.view(torch.bfloat16)
    half = numel // 2
    # Two pieces, each crossing a window boundary.
    pieces = [
        StagingCopy("w", (slice(0, half),), 0, words[:half]),
        StagingCopy("w", (slice(half, numel),), 2 * half, words[half:]),
    ]
    trainer = SparseXorRecordCodec.Config(capacity_divisor=8).build()
    trainer.register_trainer(staging, pieces, allocate=pinned_buffer)
    generator = SparseXorRecordCodec.Config().build()
    stream = torch.cuda.Stream()

    training = previous.clone()
    with ThreadPoolExecutor(max_workers=4) as executor:
        # The second push runs with the stream's allocations cached, as every push
        # after the first does in training.
        for _ in range(2):
            training[torch.randperm(numel, device="cuda")[: numel // 50]] += 1
            # Hold the stream busy, so the diff's copies into pinned memory land
            # well after encode is called: reading them before the stream
            # synchronizes would decode stale positions and XORs.
            with torch.cuda.stream(stream):
                torch.cuda._sleep(1 << 30)
            encoded = asyncio.run(
                trainer.encode(
                    {"w": training},
                    executor=executor,
                    stream=stream,
                )
            )
            assert encoded is not None
            records = [record for record in encoded if record is not None]
            assert [offset for offset, _, _ in records] == [0, 2 * half]
            batches = generator.decode(
                [
                    (0, "w", offset, payload, num_changes)
                    for offset, payload, num_changes in records
                ],
                executor=executor,
                allocate=pinned_buffer,
            )
            # The staging buffer now holds the new values.
            torch.testing.assert_close(words.cuda(), training, rtol=0, atol=0)
            batches[0].xor_into_({"w": previous}, {})
            torch.testing.assert_close(previous, training, rtol=0, atol=0)


def test_device_sparse_xor_decodes_on_cuda_without_host_sync():
    """Records in device memory decode and apply there with no host sync, into a
    contiguous key and into a key whose two column pieces are packed when staged."""
    generator = torch.Generator().manual_seed(0)
    previous = {
        "w": torch.randint(-(1 << 15), 1 << 15, (300000,), dtype=torch.int16),
        "packed": torch.randint(-(1 << 15), 1 << 15, (600, 500), dtype=torch.int16),
    }
    changed = {key: tensor.clone() for key, tensor in previous.items()}
    # "packed" stages its [600, 250] column pieces one after the other.
    columns = {0: slice(0, 250), 150000: slice(250, 500)}
    records = []
    for key, word_offset, num_words, num_changes in [
        ("w", 0, 1000, 9),
        ("w", 1000, 299000, 7),
        ("packed", 0, 150000, 50),
        ("packed", 150000, 150000, 3),
    ]:
        positions = torch.randperm(num_words, generator=generator)[:num_changes]
        positions = positions.sort().values
        xors = torch.randint(1, 1 << 15, (num_changes,), generator=generator)
        xors = xors.to(torch.int16)
        if key == "w":
            changed[key][word_offset + positions] ^= xors
        else:
            piece = changed[key][:, columns[word_offset]].flatten()
            piece[positions] ^= xors
            changed[key][:, columns[word_offset]] = piece.view(600, 250)
        gaps = np.diff(positions.numpy(), prepend=-1) - 1
        record = encoding._encode_record([gaps], [xors.numpy()])
        records.append(
            (0, key, 2 * word_offset, torch.from_numpy(record).cuda(), num_changes)
        )
    weights = {key: tensor.cuda() for key, tensor in previous.items()}
    layouts = {
        "packed": {
            0: PieceWords(first=0, rows=600, cols=250, block_stride=0, row_stride=500),
            150000: PieceWords(250, 600, 250, 0, 500),
        }
    }
    codec = SparseXorRecordCodec.Config().build(decode_on_device=True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        batch = codec.decode(records, executor=None, allocate=torch.empty)[0]
        batch.xor_into_(weights, layouts)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    for key, tensor in weights.items():
        torch.testing.assert_close(tensor.cpu(), changed[key], rtol=0, atol=0)
