# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `RDMAObject` (`torchtitan.rl.transport.rdma_object`). Most use
`LoopbackTransport` (`rdma_loopback.py`), an in-process stand-in for this process's owner and
reader transports; the tests marked `requires_nixl` read across processes with the real "nixl"
backend and skip without the `nixl` package (`scripts/install_rl_env.sh` installs it)."""

from __future__ import annotations

import asyncio
import re
import socket

import pytest

from monarch.actor import Actor, endpoint, this_host
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import RDMAError, RDMAObject

from tests.rl.unit_tests.cpu.transport.rdma_loopback import (
    LoopbackTransport,
    requires_nixl,
    use_loopback_rdma,
)


def test_a_value_reads_back_from_its_object_alone(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    data = bytes(range(256)) * 10

    rdma_file = RDMAObject.register(data)
    read = asyncio.run(rdma_file.read())

    assert read == data
    # Only the value's bytes are read, from the owner the object names.
    [remote] = transport.reads
    assert (remote.offset, remote.length) == (0, len(data))
    assert transport.connected_urls == [b"loopback"]


def test_a_dropped_value_returns_its_range_to_the_pool(monkeypatch) -> None:
    """Pool chunks are reused, never unregistered: a NIXL reader keeps the metadata of buffers
    it has read (module docstring)."""
    transport = use_loopback_rdma(monkeypatch)
    first = RDMAObject.register(b"a" * 5000)
    [(chunk, offset, _)] = first.registered
    asyncio.run(first.drop())

    second = RDMAObject.register(b"b" * 6000)

    assert second.registered[0][:2] == (chunk, offset)
    assert asyncio.run(second.read()) == b"b" * 6000
    # Only the pool's chunk stays registered: the read registered a buffer for itself alone.
    assert list(transport.registered.values()) == [chunk.buffer]


def test_a_failed_read_keeps_its_buffer_registered(monkeypatch) -> None:
    """A failed or timed-out transfer may still write into its buffer."""
    transport = use_loopback_rdma(monkeypatch)
    rdma_file = RDMAObject.register(b"x" * 100)
    transport.fail_reads = True
    with pytest.raises(RDMAError, match="peer unreachable"):
        asyncio.run(rdma_file.read())
    transport.fail_reads = False

    assert asyncio.run(rdma_file.read()) == b"x" * 100
    # The pool's chunk and the failed read's buffer; the good read unregistered its own.
    assert len(transport.registered) == 2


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


def test_a_failed_read_names_both_hosts(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    rdma_value = RDMAObject.register(b"x" * 100)
    transport.fail_reads = True

    host = re.escape(socket.gethostname())
    with pytest.raises(
        RDMAError,
        match=rf"{host} could not read an RDMA object from {host}: RuntimeError: ",
    ):
        asyncio.run(rdma_value.read())


class _Reader(Actor):
    """Another process reading values a test process registered."""

    @endpoint
    async def read(self, rdma_objects: list[RDMAObject]) -> list[bytes]:
        return [
            bytes(value)
            for value in await asyncio.gather(*(o.read() for o in rdma_objects))
        ]


def _with_reader(monkeypatch, run):
    # This process owns the registered values, with fresh transports, closed afterwards; the
    # reader runs in a Monarch actor process.
    monkeypatch.setattr(rdma_object, "_owner", None)
    monkeypatch.setattr(rdma_object, "_reader", None)

    async def main():
        mesh = this_host().spawn_procs(per_host={"procs": 1})
        try:
            return await run(mesh.spawn("reader", _Reader))
        finally:
            await mesh.stop()

    try:
        return asyncio.run(main())
    finally:
        for transport_state in (rdma_object._owner, rdma_object._reader):
            if transport_state is not None:
                transport_state[0].close()


@requires_nixl
def test_a_value_reaches_another_process_over_nixl(monkeypatch) -> None:
    data = bytes(range(256)) * 8

    async def run(reader) -> list[bytes]:
        rdma_value = RDMAObject.register(data)
        try:
            return await reader.read.call_one([rdma_value])
        finally:
            await rdma_value.drop()

    assert _with_reader(monkeypatch, run) == [data]


@requires_nixl
def test_a_reader_reads_the_new_value_of_a_reused_registration(monkeypatch) -> None:
    """A NIXL reader keeps the metadata of every buffer it has read, and the owner's unregister
    never reaches it, so the pool reuses its chunks (module docstring): a value in a dropped
    value's range reads back as itself in the process that read the first one."""
    first, second = b"a" * 5000, b"b" * 6000

    async def run(reader) -> list[bytes]:
        first_object = RDMAObject.register(first)
        first_range = first_object.registered[0][:2]
        [read_first] = await reader.read.call_one([first_object])
        await first_object.drop()
        second_object = RDMAObject.register(second)
        assert second_object.registered[0][:2] == first_range
        [read_second] = await reader.read.call_one([second_object])
        return [read_first, read_second]

    assert _with_reader(monkeypatch, run) == [first, second]
