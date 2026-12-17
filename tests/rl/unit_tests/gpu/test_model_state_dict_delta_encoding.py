# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from torchtitan.rl.transport import model_state_dict_delta_encoding as encoding
from torchtitan.rl.transport.model_state_dict import StagingCopy
from torchtitan.rl.transport.model_state_dict_delta_encoding import SparseXorRecordCodec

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
            batches[0].on_device(previous.device)("w", previous)
            torch.testing.assert_close(previous, training, rtol=0, atol=0)


def test_device_sparse_xor_decodes_on_cuda_without_host_sync():
    """Records in device memory decode and apply there with no host sync."""
    generator = torch.Generator().manual_seed(0)
    previous = torch.randint(-(1 << 15), 1 << 15, (300000,), dtype=torch.int16)
    changed = previous.clone()
    records = []
    for word_offset, num_words, num_changes in [(0, 1000, 9), (1000, 299000, 7)]:
        positions = torch.randperm(num_words, generator=generator)[:num_changes]
        positions = positions.sort().values
        xors = torch.randint(1, 1 << 15, (num_changes,), generator=generator)
        xors = xors.to(torch.int16)
        changed[word_offset + positions] ^= xors
        record = encoding._encode_record([positions.numpy()], [xors.numpy()])
        records.append(
            (0, "w", 2 * word_offset, torch.from_numpy(record).cuda(), num_changes)
        )
    weights = previous.cuda()
    codec = SparseXorRecordCodec.Config().build(decode_on_device=True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        batch = codec.decode(records, executor=None, allocate=torch.empty)[0]
        batch.on_device(weights.device)("w", weights)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.testing.assert_close(weights.cpu(), changed, rtol=0, atol=0)
