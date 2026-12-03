# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `RDMAObject` (`torchtitan.rl.transport.rdma_object`) and for prompt image files a
rollout worker keeps for generator rank 0 to read (`RDMAImageFiles`). Most use `LoopbackTransport`,
an in-process torch transport backend ("loopback"); the others read across processes with the real
"monarch" backend (`rl/actors/monarch/torch_transport.py`, over Monarch's TCP fallback here) and
the real "nixl" backend, which skips without the `nixl` package (`scripts/install_rl_env.sh`
installs it)."""

from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass, replace

import numpy as np
import pytest
import torch

from monarch.actor import endpoint, this_host
from renderers import PlaceholderRange
from torch.distributed._transport import register_transport
from torch.distributed._transport._api import Transport
from torchtitan.rl.actors.monarch import torch_transport
from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.actors.monarch.torch_transport import register_monarch_transport
from torchtitan.rl.rollout.types import Prompt, PromptImage
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import (
    check_rdma_probes,
    make_rdma_probe,
    RDMAImageFiles,
    RDMAObject,
    RDMAPrompt,
)


@dataclass(frozen=True)
class _LoopbackRemoteBuffer:
    key: int
    offset: int
    length: int

    def slice(self, offset: int, length: int) -> _LoopbackRemoteBuffer:
        assert 0 <= offset and offset + length <= self.length
        return replace(self, offset=self.offset + offset, length=length)


@dataclass(frozen=True)
class _LoopbackView:
    tensor: torch.Tensor
    offset: int
    length: int


class _LoopbackMemory:
    def __init__(self, key: int, tensor: torch.Tensor) -> None:
        self.key = key
        self.tensor = tensor

    def to_remote_buffer(self) -> _LoopbackRemoteBuffer:
        return _LoopbackRemoteBuffer(self.key, 0, self.tensor.numel())

    def to_mutable_view(self, offset: int, length: int) -> _LoopbackView:
        return _LoopbackView(self.tensor, offset, length)


class LoopbackTransport(Transport):
    """In-process stand-in for a torch transport backend: this process reads its own
    registrations, and each call is recorded. `fail_reads` makes every read raise, as a host
    whose RDMA transfers fail."""

    def __init__(self, device: str | None = None) -> None:
        super().__init__(device)
        self.registered: dict[int, torch.Tensor] = {}
        self.reads: list[_LoopbackRemoteBuffer] = []
        self.connected_urls: list[bytes] = []
        self.fail_reads = False

    @staticmethod
    def supported() -> bool:
        return True

    def bind(self, *, timeout=None) -> bytes:
        return b"loopback"

    def connect(self, peer_url: bytes, *, timeout=None) -> int:
        self.connected_urls.append(peer_url)
        return 0

    def connected(self) -> bool:
        return bool(self.connected_urls)

    def write(self, local_buffer, remote_buffer, *, async_op=False, timeout=None):
        raise NotImplementedError

    def read(self, local_buffer, remote_buffer, *, async_op=False, timeout=None):
        raise NotImplementedError

    def close(self, *, timeout=None) -> None:
        pass

    def register_memory(self, tensor: torch.Tensor, *, timeout=None) -> _LoopbackMemory:
        key = len(self.registered)
        self.registered[key] = tensor
        return _LoopbackMemory(key, tensor)

    async def read_async(
        self, local: _LoopbackView, remote: _LoopbackRemoteBuffer, *, timeout=None
    ) -> None:
        assert local.length == remote.length
        if self.fail_reads:
            raise RuntimeError("RDMA read failed: peer unreachable")
        local.tensor[local.offset : local.offset + local.length] = self.registered[
            remote.key
        ][remote.offset : remote.offset + remote.length]
        self.reads.append(remote)

    def value(self, rdma_object: RDMAObject) -> bytes:
        """The bytes `rdma_object` names in its owner (this process)."""
        remote = rdma_object.remote_buffer
        return self.registered[remote.key][: rdma_object.num_bytes].numpy().tobytes()


def _nixl_available() -> bool:
    try:
        from torch.distributed._transport.nixl import NIXLTransport

        return NIXLTransport.supported()
    except ImportError:
        return False


requires_nixl = pytest.mark.skipif(
    not _nixl_available(), reason="needs torch transport with the nixl package"
)


def use_loopback_rdma(monkeypatch) -> LoopbackTransport:
    """Register the "loopback" backend and start this process's endpoints afresh; returns the
    transport `RDMAObject`s with `backend="loopback"` use."""
    register_transport("loopback", LoopbackTransport, replace=True)
    monkeypatch.setattr(rdma_object, "_endpoints", {})
    return rdma_object._endpoint("loopback").transport


def test_a_value_reads_back_from_its_object_alone(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    data = bytes(range(256)) * 10

    rdma_file = RDMAObject.register(data, backend="loopback")
    read = asyncio.run(rdma_file.read())

    assert bytes(read) == data and not read.readonly
    # Only the value's bytes are read, from the owner the object names.
    [remote] = transport.reads
    assert (remote.offset, remote.length) == (0, len(data))
    assert transport.connected_urls == [b"loopback"]


def test_allocate_builds_a_value_in_place(monkeypatch) -> None:
    use_loopback_rdma(monkeypatch)

    destination, rdma_file = RDMAObject.allocate(5, backend="loopback")
    destination[:] = np.frombuffer(b"hello", dtype=np.uint8)

    assert bytes(asyncio.run(rdma_file.read())) == b"hello"


def test_a_dropped_value_returns_its_registration_to_the_pool(monkeypatch) -> None:
    """Registrations are reused, never unregistered: a NIXL reader keeps the metadata of buffers
    it has read (pytorch#206300)."""
    transport = use_loopback_rdma(monkeypatch)
    first = RDMAObject.register(b"a" * 5000, backend="loopback")
    asyncio.run(first.drop())

    second = RDMAObject.register(b"b" * 6000, backend="loopback")

    assert second.buffer_index == first.buffer_index
    assert bytes(asyncio.run(second.read())) == b"b" * 6000
    # The value's registration and the read's staging buffer.
    assert len(transport.registered) == 2


def test_a_failed_read_keeps_its_staging_buffer_out_of_reuse(monkeypatch) -> None:
    """A failed or timed-out transfer may still write into its staging buffer."""
    transport = use_loopback_rdma(monkeypatch)
    rdma_file = RDMAObject.register(b"x" * 100, backend="loopback")
    transport.fail_reads = True
    with pytest.raises(RuntimeError, match="peer unreachable"):
        asyncio.run(rdma_file.read())
    transport.fail_reads = False

    assert bytes(asyncio.run(rdma_file.read())) == b"x" * 100
    # The value's registration and two staging buffers: the failed read's was not reused.
    assert len(transport.registered) == 3


def test_a_read_value_keeps_its_staging_buffer_until_nothing_references_it(
    monkeypatch,
) -> None:
    """A read returns its staging buffer, not a copy: the buffer is reused only once neither the
    value nor a view made from it is referenced."""
    transport = use_loopback_rdma(monkeypatch)
    rdma_file = RDMAObject.register(b"v" * 100, backend="loopback")
    array = np.frombuffer(asyncio.run(rdma_file.read()), dtype=np.uint8)

    # The first value lives on in `array`, so this read registers another staging buffer.
    asyncio.run(rdma_file.read())
    assert len(transport.registered) == 3
    assert array.tobytes() == b"v" * 100

    del array
    # Both staging buffers are free: the next read reuses one.
    asyncio.run(rdma_file.read())
    assert len(transport.registered) == 3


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


def test_image_files_keep_each_large_file_once_and_drop_them(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    image_files = RDMAImageFiles(backend="loopback", min_bytes=100)
    large, small = _image("large", 200), _image("small", 1)
    # A sibling renders the same file into a new bytes object; a later turn adds an image.
    sibling_large = dataclasses.replace(large, data=bytes(large.data))
    later_turn = _image_prompt(large, small, _image("new", 300))

    sent = [
        image_files.register(prompt)
        for prompt in (
            _image_prompt(large, small),
            _image_prompt(sibling_large),
            later_turn,
        )
    ]

    # Each large file is kept once, on the first prompt that carries it.
    assert [
        transport.value(file)
        for file in (sent[0].image_files[0], sent[2].image_files[2])
    ] == [
        large.data,
        later_turn.images[2].data,
    ]
    assert sent[0].image_files[0] is sent[1].image_files[0] is sent[2].image_files[0]
    # Only the object goes with the prompt; small files go by value.
    assert sent[0].prompt.images[0].data == b"" and sent[0].image_files[1] is None
    assert sent[0].prompt.images[1].data == small.data
    read = asyncio.run(sent[2].read())
    assert [image.data for image in read.images] == [
        image.data for image in later_turn.images
    ]
    assert read.token_ids == later_turn.token_ids

    asyncio.run(image_files.drop())
    # Both files' registrations are free again: two new files of their sizes reuse them.
    reused = {
        RDMAObject.register(b"z" * 200, backend="loopback").buffer_index,
        RDMAObject.register(b"z" * 300, backend="loopback").buffer_index,
    }
    assert reused == {
        sent[2].image_files[0].buffer_index,
        sent[2].image_files[2].buffer_index,
    }
    # A sibling still running after the drop can't keep a file nothing would drop.
    with pytest.raises(RuntimeError, match="after drop"):
        image_files.register(_image_prompt(large))
    assert image_files.register(_image_prompt(small)) == RDMAPrompt(
        _image_prompt(small)
    )


def test_image_files_send_the_prompt_whole_below_the_threshold_or_without_one(
    monkeypatch,
) -> None:
    transport = use_loopback_rdma(monkeypatch)
    prompt = _image_prompt(_image("small", 10))
    for image_files in (
        RDMAImageFiles(backend="loopback", min_bytes=11),
        RDMAImageFiles(backend="loopback", min_bytes=None),
    ):
        sent = image_files.register(prompt)
        assert sent == RDMAPrompt(prompt) and sent.prompt is prompt
        assert asyncio.run(sent.read()) is prompt
    assert transport.registered == {}


def test_probes_fail_setup_naming_each_failing_host(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    probes = [
        replace(make_rdma_probe("loopback"), host="worker-a"),
        replace(make_rdma_probe("loopback"), host="worker-b"),
    ]

    def check() -> None:
        asyncio.run(
            check_rdma_probes(
                probes, reader="Generator rank 0", knob="rdma_min_image_bytes"
            )
        )

    check()

    # Worker a's probe holds wrong bytes.
    transport.registered[probes[0].rdma_object.remote_buffer.key][0] ^= 1
    with pytest.raises(
        ValueError,
        match=r"Generator rank 0 on .*from worker-a: wrong bytes\. Set "
        r"BaseRolloutWorker\.Config\.rdma_min_image_bytes=None",
    ):
        check()

    transport.fail_reads = True
    with pytest.raises(
        ValueError,
        match=r"from worker-a: RuntimeError: RDMA read failed.*; from worker-b: RuntimeError",
    ):
        check()


class _Reader(Actor):
    """Another process (e.g. generator rank 0) reading values a test process registered; as a
    torchtitan `Actor`, it registers the "monarch" backend when it starts."""

    @endpoint
    async def read_image_data(self, prompt: RDMAPrompt) -> list[bytes]:
        # Only the object crossed from the rollout worker.
        assert [image.data for image in prompt.prompt.images] == [b""]
        return [image.data for image in (await prompt.read()).images]

    @endpoint
    async def read(self, rdma_objects: list[RDMAObject]) -> list[bytes]:
        return [
            bytes(value)
            for value in await asyncio.gather(*(o.read() for o in rdma_objects))
        ]


_BACKENDS = [pytest.param("nixl", marks=requires_nixl), "monarch"]


def _with_reader(monkeypatch, run):
    # This process owns the registered values; the reader runs in a Monarch actor process. The
    # "monarch" backend uses Monarch's TCP fallback.
    monkeypatch.setenv("MONARCH_RDMA_DISABLE_IBVERBS", "1")
    monkeypatch.setattr(rdma_object, "_endpoints", {})
    register_monarch_transport()

    async def main():
        mesh = this_host().spawn_procs(per_host={"procs": 1})
        try:
            return await run(mesh.spawn("reader", _Reader))
        finally:
            await mesh.stop()

    return asyncio.run(main())


@pytest.mark.parametrize("backend", _BACKENDS)
def test_image_file_reaches_generator(monkeypatch, backend) -> None:
    image = _image("photo", 2048)
    image_files = RDMAImageFiles(backend=backend, min_bytes=1024)

    async def run(reader) -> list[bytes]:
        try:
            return await reader.read_image_data.call_one(
                image_files.register(_image_prompt(image))
            )
        finally:
            await image_files.drop()

    assert _with_reader(monkeypatch, run) == [image.data]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_reader_reads_the_new_value_of_a_reused_registration(
    monkeypatch, backend
) -> None:
    """A NIXL reader keeps the metadata of every buffer it has read, and the owner's unregister
    never reaches it, so the pool reuses registrations (pytorch#206300): a value in a dropped
    value's registration reads back as itself in the process that read the first one."""
    first, second = b"a" * 5000, b"b" * 6000

    async def run(reader) -> list[bytes]:
        first_object = RDMAObject.register(first, backend=backend)
        [read_first] = await reader.read.call_one([first_object])
        await first_object.drop()
        second_object = RDMAObject.register(second, backend=backend)
        assert second_object.buffer_index == first_object.buffer_index
        [read_second] = await reader.read.call_one([second_object])
        return [read_first, read_second]

    assert _with_reader(monkeypatch, run) == [first, second]


def test_a_failed_partial_monarch_read_keeps_its_scratch_buffer(monkeypatch) -> None:
    """A failed or timed-out transfer may still write into the scratch buffer."""

    class TimedOutAction:
        def read_remote(self, local, remote):
            return self

        async def submit(self, **kwargs):
            raise TimeoutError("RDMA read timed out")

    class Registration:
        def size(self) -> int:
            return 1024

    monkeypatch.setattr(torch_transport, "RDMAAction", TimedOutAction)
    monkeypatch.setattr(torch_transport, "_scratch_of_failed_reads", [])
    staging = torch_transport._MonarchMemory(torch.empty(64, dtype=torch.uint8), None)
    remote = torch_transport._MonarchRemoteBuffer(Registration(), offset=0, length=64)

    with pytest.raises(TimeoutError, match="timed out"):
        asyncio.run(
            torch_transport.MonarchTransport().read_async(
                staging.to_mutable_view(0, 64), remote
            )
        )
    [scratch] = torch_transport._scratch_of_failed_reads
    assert scratch.numel() == 1024


def test_the_monarch_backend_reads_whole_and_partial_registrations(monkeypatch) -> None:
    """Monarch reads take no offset: a value that fills its registration lands in place, a
    smaller one through the backend's scratch buffer."""
    whole = bytes(range(256)) * 256  # 64 KiB: exactly the smallest registration
    partial = b"p" * 1000

    async def run(reader) -> list[bytes]:
        return await reader.read.call_one(
            [
                RDMAObject.register(whole, backend="monarch"),
                RDMAObject.register(partial, backend="monarch"),
            ]
        )

    assert _with_reader(monkeypatch, run) == [whole, partial]
