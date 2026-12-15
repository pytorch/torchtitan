# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Test helpers for `RDMAObject` (`torchtitan.rl.transport.rdma_object`): `LoopbackTransport`, an
in-process stand-in for this process's owner and reader transports (`use_loopback_rdma`)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from torchtitan.rl.transport import rdma_object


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

    def to_mutable_view(self) -> _LoopbackView:
        return _LoopbackView(self.tensor, 0, self.tensor.numel())


class _LoopbackWork:
    """A finished transfer, as `torch.distributed._transport.wait_all` awaits it."""

    def __init__(self, error: Exception | None) -> None:
        self._future: torch.futures.Future[None] = torch.futures.Future()
        if error is None:
            self._future.set_result(None)
        else:
            self._future.set_exception(error)

    def get_future(self) -> torch.futures.Future[None]:
        return self._future


class LoopbackTransport:
    """In-process stand-in for a torch transport, as this process's owner and reader transports
    (`use_loopback_rdma`): this process reads its own registrations, and each call is recorded.
    `fail_reads` makes every read fail, as a host whose RDMA transfers fail."""

    def __init__(self) -> None:
        self.registered: dict[int, torch.Tensor] = {}
        """Live registrations by key."""
        self.registered_sizes: list[int] = []
        """The bytes of every `register_memory` call, in order, live or not."""
        self.reads: list[_LoopbackRemoteBuffer] = []
        self.connected_urls: list[bytes] = []
        self.fail_reads = False
        self._next_key = 0

    def bind(self) -> bytes:
        return b"loopback"

    def connect(self, peer_url: bytes) -> int:
        self.connected_urls.append(peer_url)
        return 0

    def register_memory(self, tensor: torch.Tensor) -> _LoopbackMemory:
        key, self._next_key = self._next_key, self._next_key + 1
        self.registered[key] = tensor
        self.registered_sizes.append(tensor.numel())
        return _LoopbackMemory(key, tensor)

    def unregister_memory(self, memory: _LoopbackMemory) -> None:
        del self.registered[memory.key]

    def read(
        self, local: _LoopbackView, remote: _LoopbackRemoteBuffer, *, async_op: bool
    ) -> _LoopbackWork:
        assert async_op and local.length == remote.length
        if self.fail_reads:
            return _LoopbackWork(RuntimeError("RDMA read failed: peer unreachable"))
        local.tensor[local.offset : local.offset + local.length] = self.registered[
            remote.key
        ][remote.offset : remote.offset + remote.length]
        self.reads.append(remote)
        return _LoopbackWork(None)


def use_loopback_rdma(monkeypatch) -> LoopbackTransport:
    """One `LoopbackTransport` as this process's owner and reader transports, with a fresh pool;
    returns it."""
    transport = LoopbackTransport()
    monkeypatch.setattr(
        rdma_object,
        "_owner",
        (transport, transport.bind(), rdma_object._OwnerPool(transport)),
    )
    monkeypatch.setattr(rdma_object, "_reader", (transport, set()))
    return transport
