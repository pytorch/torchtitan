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


def test_sparse_xor_round_trip_across_windows_and_pieces(monkeypatch):
    monkeypatch.setattr(encoding, "_WINDOW_NBYTES", 16)
    previous = torch.arange(16, dtype=torch.int16)
    training = previous.clone()
    training[[2, 6, 10]] ^= torch.tensor([0x11, 0x22, 0x33], dtype=torch.int16)
    staging = previous.clone().view(torch.uint8)
    words = staging.view(torch.int16)
    pieces = [
        StagingCopy("w", (slice(0, 4),), 0, words[:4]),
        StagingCopy("w", (slice(4, 12),), 8, words[4:12]),
        StagingCopy("w", (slice(12, 16),), 24, words[12:]),
    ]
    trainer = SparseXorRecordCodec.Config(capacity_divisor=1).build()
    trainer.register_trainer(staging, pieces, allocate=torch.empty)

    generator = SparseXorRecordCodec.Config().build()
    with ThreadPoolExecutor(max_workers=2) as executor:
        encoded = asyncio.run(trainer.encode({"w": training}, executor=executor))
        torch.testing.assert_close(words, training, rtol=0, atol=0)
        assert encoded is not None
        records = [record for record in encoded if record is not None]
        assert [(offset, num_changes) for offset, _, num_changes in records] == [
            (0, 1),
            (8, 2),
        ]
        batches = generator.decode(
            [
                (0, "w", offset, payload, num_changes)
                for offset, payload, num_changes in records
            ],
            executor=executor,
            allocate=torch.empty,
        )

    # The decoded batch must still work after the receive buffers are reused.
    for _, payload, _ in records:
        payload.zero_()
    apply_ = batches[0].on_device(previous.device)
    apply_("w", previous)
    torch.testing.assert_close(previous, training, rtol=0, atol=0)


@pytest.mark.parametrize("offset,nbytes", [(0, 3), (1, 2)])
def test_sparse_xor_rejects_partial_words(offset, nbytes):
    staging = torch.empty(4, dtype=torch.uint8)
    piece = StagingCopy(
        "w", (slice(0, nbytes),), offset, staging[offset : offset + nbytes]
    )
    codec = SparseXorRecordCodec.Config().build()
    with pytest.raises(ValueError, match="whole 2-byte words"):
        codec.register_trainer(staging, [piece], allocate=torch.empty)
    with pytest.raises(ValueError, match="whole 2-byte words"):
        codec.receive_capacity_nbytes([("w", offset, nbytes)])


def test_sparse_xor_rejects_mixed_devices():
    staging = torch.zeros(4, dtype=torch.uint8)
    pieces = [
        StagingCopy(key, (slice(None),), offset, staging[offset : offset + 2])
        for key, offset in [("a", 0), ("b", 2)]
    ]
    codec = SparseXorRecordCodec.Config().build()
    codec.register_trainer(staging, pieces, allocate=torch.empty)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(ValueError, match="same device"):
            asyncio.run(
                codec.encode(
                    {
                        "a": torch.empty(2, dtype=torch.uint8),
                        "b": torch.empty(2, device="meta", dtype=torch.uint8),
                    },
                    executor=executor,
                )
            )
