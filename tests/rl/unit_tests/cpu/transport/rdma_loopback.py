# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Test helpers for `RDMAObject` (`torchtitan.rl.transport.rdma_object`): `LoopbackTransport`, an
in-process stand-in for this process's owner and reader transports (`use_loopback_rdma`), and
`requires_nixl` for tests that read across processes with the real "nixl" backend."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest
import torch

from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import RDMAObject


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


class LoopbackTransport:
    """In-process stand-in for a torch transport, as this process's owner and reader transports
    (`use_loopback_rdma`): this process reads its own registrations, and each call is recorded.
    `fail_reads` makes every read raise, as a host whose RDMA transfers fail."""

    def __init__(self) -> None:
        self.registered: dict[int, torch.Tensor] = {}
        """Live registrations by key."""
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
        return _LoopbackMemory(key, tensor)

    def unregister_memory(self, memory: _LoopbackMemory) -> None:
        del self.registered[memory.key]

    async def read_async(
        self, local: _LoopbackView, remote: _LoopbackRemoteBuffer, *, timeout: float
    ) -> None:
        assert local.length == remote.length
        assert timeout == rdma_object._READ_TIMEOUT_S
        if self.fail_reads:
            raise RuntimeError("RDMA read failed: peer unreachable")
        local.tensor[local.offset : local.offset + local.length] = self.registered[
            remote.key
        ][remote.offset : remote.offset + remote.length]
        self.reads.append(remote)

    def value(self, rdma_object: RDMAObject) -> bytes:
        """The bytes `rdma_object` names in its owner (this process)."""
        remote = rdma_object.remote_buffer
        return (
            self.registered[remote.key][remote.offset : remote.offset + remote.length]
            .numpy()
            .tobytes()
        )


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
