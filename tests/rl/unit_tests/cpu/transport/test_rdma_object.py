# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `RDMAObject` (`torchtitan.rl.transport.rdma_object`). Most use
`LoopbackTransport` (`rdma_loopback.py`), an in-process stand-in for this process's owner and
reader transports; the last reads across processes with the real "nixl" backend."""

from __future__ import annotations

import asyncio
import pickle
import re
import socket

import numpy as np
import pytest
import torch

from monarch.actor import Actor, current_rank, endpoint, this_host
from renderers import PlaceholderRange
from torchtitan.rl.rollout.training_sample_builder import (
    get_sample_token_counts,
    TrainingSample,
)
from torchtitan.rl.rollout.types import PromptImage, RolloutTurnID
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import RDMAError, RDMAObject, start_owner
from torchtitan.tools.utils import round_up

from tests.rl.unit_tests.cpu.test_training_batch_planner import _assert_samples_equal
from tests.rl.unit_tests.cpu.transport.rdma_loopback import (
    LoopbackTransport,
    use_loopback_rdma,
)


def _rdma_object(data: bytes) -> RDMAObject:
    return RDMAObject.register(data, min_buffer_bytes=1)


def test_a_value_reads_back_from_its_object_alone(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    data = bytes(range(256)) * 10

    registered = _rdma_object(data)
    # A reader gets a pickled copy, without the owner's pool range.
    received = pickle.loads(pickle.dumps(registered))
    assert registered.registered and not received.registered
    reads = [asyncio.run(received.read()) for _ in range(2)]

    assert reads == [data, data]
    # Only the value's range is read, from the owner the object names, connected once.
    assert [(remote.offset, remote.length) for remote in transport.reads] == [
        (0, registered.num_bytes)
    ] * 2
    assert transport.connected_urls == [b"loopback"]


def test_large_arrays_and_tensors_read_back_as_views_of_the_read_buffer(
    monkeypatch,
) -> None:
    """Numpy arrays and plain CPU tensors of at least `min_buffer_bytes`, of any dtype, read back
    as views of the one read buffer, at 16-byte aligned offsets. Smaller ones, and a tensor that
    requires grad, are unpickled from the pickle bytes."""
    transport = use_loopback_rdma(monkeypatch)
    read_buffers = []
    read_bytes = RDMAObject._read_bytes

    async def read_and_keep_buffer(self: RDMAObject) -> memoryview:
        read_buffers.append(await read_bytes(self))
        return read_buffers[-1]

    monkeypatch.setattr(RDMAObject, "_read_bytes", read_and_keep_buffer)
    # Sizes that are no multiple of 16, so each large buffer after the first starts after padding.
    large = {
        "int64": torch.arange(509),
        "float32": torch.linspace(0, 1, 509),
        "bfloat16": torch.linspace(0, 1, 1018, dtype=torch.bfloat16).view(509, 2),
        "bool": torch.arange(1300) % 3 == 0,
        # Not contiguous: its 1100 bytes go out of band as a contiguous copy.
        "uint8 column": torch.arange(2200, dtype=torch.uint8).view(1100, 2)[:, 0],
        "numpy": np.arange(509, dtype=np.float64),
    }
    small = {
        "tensor": torch.arange(10),
        "numpy": np.arange(10),
        "requires grad": torch.ones(509, requires_grad=True),
    }
    value = {"large": large, "small": small, "name": "microbatch"}

    registered = RDMAObject.register(value, min_buffer_bytes=1024)
    read_back = asyncio.run(pickle.loads(pickle.dumps(registered)).read())

    assert len(transport.reads) == 1
    [read_buffer] = read_buffers
    start = np.frombuffer(read_buffer, dtype=np.uint8).ctypes.data

    def offset_in_read_buffer(leaf: torch.Tensor | np.ndarray) -> int | None:
        pointer = (
            leaf.data_ptr() if isinstance(leaf, torch.Tensor) else leaf.ctypes.data
        )
        offset = pointer - start
        return offset if 0 <= offset < registered.num_bytes else None

    assert read_back["name"] == "microbatch"
    for group, is_large in ((large, True), (small, False)):
        for name, leaf in group.items():
            read_leaf = read_back["large" if is_large else "small"][name]
            if isinstance(leaf, torch.Tensor):
                assert read_leaf.dtype == leaf.dtype and torch.equal(
                    read_leaf.detach(), leaf.detach()
                ), name
                assert read_leaf.requires_grad == leaf.requires_grad, name
            else:
                np.testing.assert_array_equal(read_leaf, leaf)
            offset = offset_in_read_buffer(read_leaf)
            assert (offset is not None) == is_large, name
            if is_large:
                assert offset % 16 == 0, name


def test_a_value_after_an_odd_sized_one_starts_aligned(monkeypatch) -> None:
    """A reader views out-of-band buffers as wider dtypes, so every range starts 16-byte aligned
    and a dropped range returns all of it."""
    use_loopback_rdma(monkeypatch)
    odd = _rdma_object(b"x" * 5)
    after = _rdma_object(b"y" * 32)

    [(chunk, odd_offset, odd_nbytes)] = odd.registered
    [(_, after_offset, _)] = after.registered
    assert odd.num_bytes % 16
    assert (odd_nbytes, after_offset % 16) == (round_up(odd.num_bytes, 16), 0)
    assert asyncio.run(odd.read()) == b"x" * 5
    asyncio.run(odd.drop())
    assert chunk.free[0] == (odd_offset, odd_nbytes)


def test_a_dropped_value_returns_its_range_to_the_pool(monkeypatch) -> None:
    """Pool chunks are reused, never unregistered: a NIXL reader keeps the metadata of buffers
    it has read (module docstring)."""
    transport = use_loopback_rdma(monkeypatch)
    first = _rdma_object(b"a" * 5000)
    [(chunk, offset, _)] = first.registered
    asyncio.run(first.drop())

    second = _rdma_object(b"b" * 6000)

    assert not first.registered
    assert second.registered[0][:2] == (chunk, offset)
    assert asyncio.run(second.read()) == b"b" * 6000
    # Only the pool's chunk stays registered: the read registered a buffer for itself alone.
    assert list(transport.registered.values()) == [chunk.buffer]


def test_a_failed_read_keeps_its_buffer_registered(monkeypatch) -> None:
    """A failed or timed-out transfer may still write into its buffer. The error names the
    reader's and the owner's hosts."""
    transport = use_loopback_rdma(monkeypatch)
    registered = _rdma_object(b"x" * 100)
    transport.fail_reads = True
    host = re.escape(socket.gethostname())
    with pytest.raises(
        RDMAError,
        match=rf"{host} could not read an RDMA object from {host}: .*peer unreachable",
    ):
        asyncio.run(registered.read())
    transport.fail_reads = False

    assert asyncio.run(registered.read()) == b"x" * 100
    # The pool's chunk and the failed read's buffer; the good read unregistered its own.
    assert len(transport.registered) == 2


def test_a_failed_connect_raises_and_is_retried_by_the_next_read(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    registered = _rdma_object(b"x" * 100)
    connect = transport.connect

    def unreachable(peer_url: bytes) -> int:
        raise RuntimeError("connect failed: peer unreachable")

    monkeypatch.setattr(transport, "connect", unreachable)
    with pytest.raises(RDMAError, match="could not read an RDMA object from"):
        asyncio.run(registered.read())
    monkeypatch.setattr(transport, "connect", connect)

    assert asyncio.run(registered.read()) == b"x" * 100
    assert transport.connected_urls == [b"loopback"]


def _training_sample(num_tokens: int, *, group_id: int = 0) -> TrainingSample:
    """A sample with images and top-k rows (one per loss token, every other token)."""
    tokens = np.arange(num_tokens)
    loss_mask = tokens % 2 == 1
    logprobs = -tokens.astype(np.float32) / num_tokens
    num_loss_tokens = int(loss_mask[1:].sum())
    loss_token_counts, routing_token_counts = get_sample_token_counts(
        loss_mask, logprobs, num_mtp_layers=0
    )
    return TrainingSample(
        min_policy_version=3,
        max_policy_version=4,
        rollout_id=RolloutTurnID(group_id=group_id, rollout_id=1, turn_id=2),
        token_ids=tokens + 1000 * group_id,
        loss_mask=loss_mask,
        logprobs=logprobs,
        advantage=np.where(loss_mask, 0.5, 0.0).astype(np.float32),
        loss_token_counts=loss_token_counts,
        routing_token_counts=routing_token_counts,
        images=(
            PromptImage(
                hash_value="large",
                source_path="large.png",
                grid_thw=(1, 4, 4),
                data=bytes(range(256)) * 9,
            ),
            PromptImage(
                hash_value="small",
                source_path="small.png",
                grid_thw=(1, 2, 2),
                data=b"tiny",
            ),
        ),
        image_placeholders=(
            PlaceholderRange(offset=1, length=4),
            PlaceholderRange(offset=6, length=1),
        ),
        topk_token_ids=np.arange(num_loss_tokens * 4, dtype=np.int32).reshape(
            num_loss_tokens, 4
        ),
        topk_logprobs=-np.ones((num_loss_tokens, 4), dtype=np.float32),
    )


_ARRAY_FIELDS = (
    "token_ids",
    "loss_mask",
    "logprobs",
    "advantage",
    "topk_token_ids",
    "topk_logprobs",
)


def test_a_value_reads_back_with_its_large_arrays_viewing_the_read_buffer(
    monkeypatch,
) -> None:
    """`register` / `read`: samples with images and top-k rows read back in one read.
    Their arrays of at least `min_buffer_bytes` are views of the read buffer, at 16-byte aligned
    offsets; the smaller ones are unpickled from the pickle bytes."""
    transport = use_loopback_rdma(monkeypatch)
    read_buffers = []
    read_bytes = RDMAObject._read_bytes

    async def read_and_keep_buffer(self: RDMAObject) -> memoryview:
        read_buffers.append(await read_bytes(self))
        return read_buffers[-1]

    monkeypatch.setattr(RDMAObject, "_read_bytes", read_and_keep_buffer)
    # At 509 tokens the int64 (4072 B), float32 (2036 B) and top-k (4064 B) arrays are large, at
    # sizes that are no multiple of 16; the bool mask (509 B) is small.
    samples = [_training_sample(509), _training_sample(510, group_id=1)]
    min_buffer_bytes = 1024

    registered = RDMAObject.register(samples, min_buffer_bytes=min_buffer_bytes)
    # A reader gets a pickled copy, without the owner's pool range.
    received = pickle.loads(pickle.dumps(registered))
    read_samples = asyncio.run(received.read())

    _assert_samples_equal(read_samples, samples)
    assert len(transport.reads) == 1
    [read_buffer] = read_buffers
    read_buffer_array = np.frombuffer(read_buffer, dtype=np.uint8)
    for sample in read_samples:
        for name in _ARRAY_FIELDS:
            array = getattr(sample, name)
            is_large = array.nbytes >= min_buffer_bytes
            assert np.shares_memory(array, read_buffer_array) == is_large, name
            if is_large:
                offset = array.ctypes.data - read_buffer_array.ctypes.data
                assert offset % 16 == 0, name


def test_a_value_without_large_arrays_reads_back_from_its_pickle_bytes(
    monkeypatch,
) -> None:
    use_loopback_rdma(monkeypatch)
    samples = [_training_sample(9)]

    registered = RDMAObject.register(samples, min_buffer_bytes=4096)

    _assert_samples_equal(asyncio.run(registered.read()), samples)


def test_start_owner_creates_the_owner_once_or_names_the_missing_backend(
    monkeypatch,
) -> None:
    monkeypatch.setattr(rdma_object, "_owner", None)
    transports = []

    def new_loopback_transport(backend: str) -> LoopbackTransport:
        assert backend == "nixl"
        transports.append(LoopbackTransport())
        return transports[-1]

    monkeypatch.setattr(rdma_object, "new_transport", new_loopback_transport)
    start_owner()
    start_owner()
    # One owner transport, bound before any registration, with nothing registered yet.
    [transport] = transports
    assert rdma_object._owner[:2] == (transport, b"loopback")
    assert not transport.registered

    def no_backend(backend: str) -> LoopbackTransport:
        raise ImportError("No module named 'nixl'")

    monkeypatch.setattr(rdma_object, "_owner", None)
    monkeypatch.setattr(rdma_object, "new_transport", no_backend)
    host = re.escape(socket.gethostname())
    with pytest.raises(
        RDMAError, match=rf"'nixl' is unavailable on {host}: ImportError: No module"
    ):
        start_owner()


def test_owner_pool_merges_freed_ranges_and_grows_without_unregistering(
    monkeypatch,
) -> None:
    monkeypatch.setattr(rdma_object, "_MIN_POOL_CHUNK_BYTES", 64)
    transport = LoopbackTransport()
    pool = rdma_object._OwnerPool(transport)

    allocations = [pool.allocate(32), pool.allocate(32), pool.allocate(16)]
    (chunk, _), _, (grown, _) = allocations
    # The third doesn't fit, so the pool registers a second chunk as large as itself.
    assert [offset for _, offset in allocations] == [0, 32, 0]
    assert grown is not chunk and grown.buffer.numel() == 64
    # A freed range merges with the free range after it.
    chunk.release(32, 32)
    chunk.release(0, 32)
    assert chunk.free == [(0, 64)]
    grown.release(0, 16)
    assert grown.free == [(0, 64)]
    assert pool.allocate(64) == (chunk, 0)
    assert len(transport.registered) == 2


class _Reader(Actor):
    """A trainer DP replica leader in another process, reading a value this process
    registered."""

    @endpoint
    async def read_object_of_rank(
        self, rdma_objects: list[RDMAObject]
    ) -> list[TrainingSample]:
        """`read` of this process's object, `rdma_objects[rank]`, as a trainer DP replica
        leader reads a `get_training_samples` reply."""
        return await rdma_objects[current_rank().rank].read()


def test_readers_in_other_processes_read_their_values_across_dropped_ones(
    monkeypatch,
) -> None:
    """Real NIXL: 4 processes read their samples' values at once while the previous round's
    values are still registered, and a value in the pool ranges of a dropped one reads back as
    itself."""
    # Without UCX's registration cache every registration gets a new key, so registering each
    # value anew, instead of reusing the pool's ranges, would break the reads of round 2. The
    # fresh transports below read the setting.
    monkeypatch.setenv("UCX_RCACHE_ENABLE", "n")
    monkeypatch.setattr(rdma_object, "_owner", None)
    monkeypatch.setattr(rdma_object, "_reader", None)

    async def run() -> list[list[tuple[int, int]]]:
        mesh = this_host().spawn_procs(per_host={"procs": 4})
        pool_ranges = []
        registered_rounds = []
        try:
            readers = mesh.spawn("reader", _Reader)
            for round_index in range(3):
                samples = [
                    [
                        _training_sample(509 + 64 * rank + index, group_id=round_index)
                        for index in range(2)
                    ]
                    for rank in range(4)
                ]
                registered = [
                    RDMAObject.register(rank_samples, min_buffer_bytes=256)
                    for rank_samples in samples
                ]
                registered_rounds.append(registered)
                pool_ranges.append(
                    [
                        (id(chunk), offset)
                        for rdma_object_of_rank in registered
                        for chunk, offset, _ in rdma_object_of_rank.registered
                    ]
                )
                read = list(
                    (await readers.read_object_of_rank.call(registered)).values()
                )
                for rank_read, rank_samples in zip(read, samples, strict=True):
                    _assert_samples_equal(rank_read, rank_samples)
                if round_index > 0:
                    # Drop the previous round once every process has read it.
                    for previous in registered_rounds[round_index - 1]:
                        await previous.drop()
        finally:
            await mesh.stop()
        return pool_ranges

    try:
        pool_ranges = asyncio.run(run())
    finally:
        for transport_state in (rdma_object._owner, rdma_object._reader):
            if transport_state is not None:
                transport_state[0].close()
    # Round 2 took the ranges round 0 dropped; round 1 was still registered then.
    assert pool_ranges[2] == pool_ranges[0]
    assert not set(pool_ranges[1]) & set(pool_ranges[0])
