# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `RDMAObject` (`torchtitan.rl.transport.rdma_object`) and for prompt image files a
rollout worker keeps for generator rank 0 to read (`keep_image_files`, `read_image_files`). Most
use `LoopbackTransport` (`rdma_loopback.py`), an in-process stand-in for this process's owner and
reader transports; the tests marked `requires_nixl` read across processes with the real "nixl"
backend and skip without the `nixl` package (`scripts/install_rl_env.sh` installs it)."""

from __future__ import annotations

import asyncio
import dataclasses
import re
import socket

import numpy as np
import pytest

from monarch.actor import Actor, ActorError, endpoint, this_host
from renderers import PlaceholderRange
from torchtitan.rl.rollout.types import Prompt, PromptImage
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import (
    keep_image_files,
    rdma_error,
    RDMAError,
    RDMAObject,
    read_image_files,
)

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

    assert bytes(read) == data and not read.readonly
    # Only the value's bytes are read, from the owner the object names.
    [remote] = transport.reads
    assert (remote.offset, remote.length) == (0, len(data))
    assert transport.connected_urls == [b"loopback"]


def test_allocate_builds_a_value_in_place(monkeypatch) -> None:
    use_loopback_rdma(monkeypatch)

    destination, rdma_file = RDMAObject.allocate(5)
    destination[:] = np.frombuffer(b"hello", dtype=np.uint8)

    assert bytes(asyncio.run(rdma_file.read())) == b"hello"


def test_a_dropped_value_returns_its_range_to_the_pool(monkeypatch) -> None:
    """Pool chunks are reused, never unregistered: a NIXL reader keeps the metadata of buffers
    it has read (module docstring)."""
    transport = use_loopback_rdma(monkeypatch)
    first = RDMAObject.register(b"a" * 5000)
    [(chunk, offset, _)] = first.registered
    asyncio.run(first.drop())

    second = RDMAObject.register(b"b" * 6000)

    assert second.registered[0][:2] == (chunk, offset)
    assert bytes(asyncio.run(second.read())) == b"b" * 6000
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

    assert bytes(asyncio.run(rdma_file.read())) == b"x" * 100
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


def _image(name: str, num_bytes: int) -> PromptImage:
    return PromptImage(
        hash_value=name,
        source_path=f"{name}.png",
        grid_thw=(1, 2, 2),
        data=name.encode()[:1] * num_bytes,
    )


def _image_prompt(*images: PromptImage) -> Prompt:
    return Prompt(
        token_ids=[1, 2, 3],
        images=images,
        image_placeholders=tuple(PlaceholderRange(offset=0, length=1) for _ in images),
    )


def test_keep_image_files_registers_each_large_file_once_per_group(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    image_files: dict[str, RDMAObject] = {}
    large, small = _image("large", 200), _image("small", 1)
    # A sibling renders the same file into a new bytes object; a later turn adds an image.
    sibling_large = dataclasses.replace(large, data=bytes(large.data))
    later_turn = _image_prompt(large, small, _image("new", 300))

    sent = [
        keep_image_files(prompt, image_files, min_bytes=100)
        for prompt in (
            _image_prompt(large, small),
            _image_prompt(sibling_large),
            later_turn,
        )
    ]

    # Each large file is registered once, on the first prompt that shows it; the prompt carries
    # its object in place of the bytes, and small files go by value.
    assert list(image_files) == ["large", "new"]
    assert [transport.value(file) for file in image_files.values()] == [
        large.data,
        later_turn.images[2].data,
    ]
    assert [image.data for image in sent[2].images] == [
        image_files["large"],
        small.data,
        image_files["new"],
    ]
    assert sent[1].images[0].data is image_files["large"]
    read = asyncio.run(read_image_files(sent[2]))
    assert [image.data for image in read.images] == [
        image.data for image in later_turn.images
    ]
    assert read.token_ids == later_turn.token_ids

    kept = [file.registered[0] for file in image_files.values()]
    for file in image_files.values():
        asyncio.run(file.drop())
    # Both files' ranges are free again: two new files of their sizes reuse them.
    reused = [
        RDMAObject.register(b"z" * 200).registered[0],
        RDMAObject.register(b"z" * 300).registered[0],
    ]
    assert reused == kept


def test_keep_image_files_sends_files_by_value_below_the_threshold_or_without_one(
    monkeypatch,
) -> None:
    transport = use_loopback_rdma(monkeypatch)
    prompt = _image_prompt(_image("small", 10))
    image_files: dict[str, RDMAObject] = {}
    assert keep_image_files(prompt, image_files, min_bytes=None) is prompt
    sent = keep_image_files(prompt, image_files, min_bytes=11)
    assert sent.images[0].data == prompt.images[0].data
    assert asyncio.run(read_image_files(sent)) is sent
    assert image_files == {} and transport.registered == {}


def test_a_failed_image_file_read_names_both_hosts_and_the_knob(monkeypatch) -> None:
    """A failed read raises `RDMAError`, which ends the run (`rdma_error`), with the reader's and
    the owner's hosts and the knob that sends image files by value instead."""
    transport = use_loopback_rdma(monkeypatch)
    sent = keep_image_files(_image_prompt(_image("a", 100)), {}, min_bytes=1)
    transport.fail_reads = True

    host = re.escape(socket.gethostname())
    with pytest.raises(
        RDMAError,
        match=rf"{host} could not read an RDMA object from {host}: RuntimeError: .*"
        r"Set BaseRolloutWorker\.Config\.rdma_min_image_bytes=None",
    ):
        asyncio.run(read_image_files(sent))


def test_rdma_error_finds_the_error_inside_an_actor_error_and_a_task_group() -> None:
    error = RDMAError("read failed")

    assert rdma_error(error) is error
    assert rdma_error(ActorError(ExceptionGroup("rollouts", [error]))) is error
    assert rdma_error(ActorError(ValueError("other"))) is None
    assert rdma_error(ExceptionGroup("rollouts", [ValueError("other")])) is None


class _Reader(Actor):
    """Another process (e.g. generator rank 0) reading values a test process registered."""

    @endpoint
    async def read_image_data(self, prompt: Prompt) -> list[bytes]:
        # Only the object crossed from the rollout worker.
        assert all(isinstance(image.data, RDMAObject) for image in prompt.images)
        return [image.file_bytes() for image in (await read_image_files(prompt)).images]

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
def test_image_file_reaches_generator_over_nixl(monkeypatch) -> None:
    image = _image("photo", 2048)
    image_files: dict[str, RDMAObject] = {}

    async def run(reader) -> list[bytes]:
        try:
            return await reader.read_image_data.call_one(
                keep_image_files(_image_prompt(image), image_files, min_bytes=1024)
            )
        finally:
            await image_files["photo"].drop()

    assert _with_reader(monkeypatch, run) == [image.data]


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
