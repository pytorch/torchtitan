# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The torch transport backend "monarch": Monarch RDMA buffers behind torch transport's
interface, so `RDMAObject` (`rl/transport/rdma_object.py`) can move bytes over Monarch RDMA
(`BaseRolloutWorker.Config.rdma_backend = "monarch"`). Every torchtitan Monarch actor registers it
when it starts (`register_monarch_transport`, called by `rl/actors/monarch/actor.py`'s `Actor`).

    register_memory(tensor)        -> RDMABuffer(tensor)
    Memory.to_remote_buffer()      -> the RDMABuffer handle, sent in Monarch messages
    read_async(local, remote)      -> RDMAAction().read_remote(...).submit()
    bind / connect                 -> no-ops: actors already reach each other

Monarch reads take no offset (`RDMABuffer.read_into` reads a whole buffer), so a read of part of a
registration reads all of it into a scratch buffer and copies the range out. `RDMAObject` reads the
start of a pooled registration, which can be any free buffer of at least the value's size class, so
such a read can move many times the value's bytes.
"""

from __future__ import annotations

import builtins
from dataclasses import dataclass, replace
from typing import Literal

import torch
from monarch.rdma import get_rdma_backend, RDMAAction, RDMABuffer

# TODO: torch.distributed._transport is a private upstream API (as in
# `rl/transport/rdma_object.py`), and this backend belongs in Monarch: move it there once Monarch
# registers a torch transport backend. No upstream issue is filed yet.
from torch.distributed._transport import register_transport
from torch.distributed._transport._api import Transport

_scratch_of_failed_reads: list[torch.Tensor] = []
"""Scratch buffers of failed partial reads, never freed (`MonarchTransport.read_async`)."""


@dataclass(frozen=True, slots=True)
class _MonarchRemoteBuffer:
    """Bytes `[offset, offset + length)` of a Monarch RDMA buffer in its owner."""

    buffer: RDMABuffer

    offset: int

    length: int

    def serialize(self) -> bytes:
        raise NotImplementedError(
            "a Monarch RDMA buffer handle travels in Monarch messages; it has no wire format"
        )

    @classmethod
    def deserialize(cls, data: bytes) -> _MonarchRemoteBuffer:
        raise NotImplementedError(
            "a Monarch RDMA buffer handle travels in Monarch messages; it has no wire format"
        )

    def slice(
        self, offset: int | None = None, length: int | None = None
    ) -> _MonarchRemoteBuffer:
        offset, length = _range(self.length, offset, length)
        return replace(self, offset=self.offset + offset, length=length)

    def __getitem__(self, key: builtins.slice) -> _MonarchRemoteBuffer:
        return self.slice(*_slice_range(self.length, key))


@dataclass(frozen=True, slots=True)
class _MonarchMemoryView:
    """Bytes `[offset, offset + length)` of a local registration."""

    memory: _MonarchMemory

    offset: int

    length: int

    def size(self) -> int:
        return self.length

    def slice(
        self, offset: int | None = None, length: int | None = None
    ) -> _MonarchMemoryView:
        offset, length = _range(self.length, offset, length)
        return replace(self, offset=self.offset + offset, length=length)

    def __getitem__(self, key: builtins.slice) -> _MonarchMemoryView:
        return self.slice(*_slice_range(self.length, key))

    @property
    def writable(self) -> Literal[True]:
        return True


@dataclass(frozen=True, slots=True)
class _MonarchMemory:
    tensor: torch.Tensor
    """1-D uint8, contiguous."""

    buffer: RDMABuffer

    def to_view(
        self, offset: int | None = None, length: int | None = None
    ) -> _MonarchMemoryView:
        offset, length = _range(self.tensor.numel(), offset, length)
        return _MonarchMemoryView(self, offset, length)

    def to_mutable_view(
        self, offset: int | None = None, length: int | None = None
    ) -> _MonarchMemoryView:
        return self.to_view(offset, length)

    def to_remote_buffer(self, *, timeout: float | None = None) -> _MonarchRemoteBuffer:
        return _MonarchRemoteBuffer(self.buffer, 0, self.tensor.numel())


def _range(size: int, offset: int | None, length: int | None) -> tuple[int, int]:
    offset = 0 if offset is None else offset
    length = size - offset if length is None else length
    if offset < 0 or length < 0 or offset + length > size:
        raise ValueError(f"range ({offset}, {length}) is outside {size} bytes")
    return offset, length


def _slice_range(size: int, key: builtins.slice) -> tuple[int, int]:
    if not isinstance(key, builtins.slice):
        raise TypeError(f"expected a slice, got {type(key).__name__}")
    start, stop, step = key.indices(size)
    if step != 1:
        raise ValueError(f"expected a step of 1, got {step}")
    return start, max(0, stop - start)


class MonarchTransport(Transport):
    """torch transport over Monarch RDMA buffers (ibverbs, or Monarch's TCP fallback), CPU
    memory only; reads only. Use it from Monarch actor processes."""

    @staticmethod
    def supported() -> bool:
        return get_rdma_backend() != "none"

    def bind(self, *, timeout: float | None = None) -> bytes:
        return b"monarch"

    def connect(self, peer_url: bytes, *, timeout: float | None = None) -> int:
        return 0

    def connected(self) -> bool:
        return True

    def register_memory(
        self, tensor: torch.Tensor, *, timeout: float | None = None
    ) -> _MonarchMemory:
        if (
            tensor.device.type != "cpu"
            or tensor.dtype != torch.uint8
            or tensor.dim() != 1
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "the monarch transport registers 1-D contiguous uint8 CPU tensors, got "
                f"{tensor.dtype} {tuple(tensor.shape)} on {tensor.device}"
            )
        return _MonarchMemory(tensor, RDMABuffer(tensor))

    def unregister_memory(
        self, memory: _MonarchMemory, *, timeout: float | None = None
    ) -> None:
        memory.buffer.drop().get()

    def write(self, local_buffer, remote_buffer, *, async_op=False, timeout=None):
        raise NotImplementedError("the monarch transport only reads")

    def read(self, local_buffer, remote_buffer, *, async_op=False, timeout=None):
        # TODO: return a Work for async_op=True once a caller needs it; RDMAObject awaits
        # read_async.
        raise NotImplementedError("the monarch transport reads with read_async")

    async def read_async(
        self,
        local_buffer: _MonarchMemoryView,
        remote_buffer: _MonarchRemoteBuffer,
        *,
        timeout: float | None = None,
    ) -> None:
        """Read `remote_buffer` into `local_buffer` (equal sizes), yielding to asyncio."""
        if local_buffer.length != remote_buffer.length:
            raise ValueError(
                f"local view of {local_buffer.length} bytes, remote of {remote_buffer.length}"
            )
        submit_kwargs = {} if timeout is None else {"timeout": max(1, int(timeout))}
        registration_bytes = remote_buffer.buffer.size()
        local = local_buffer.memory.tensor[
            local_buffer.offset : local_buffer.offset + local_buffer.length
        ]
        if remote_buffer.offset == 0 and remote_buffer.length == registration_bytes:
            await (
                RDMAAction()
                .read_remote(local, remote_buffer.buffer)
                .submit(**submit_kwargs)
            )
            return
        # TODO: read only the range once Monarch RDMA reads take an offset (no upstream issue
        # filed yet). Until then each such read moves the whole registration into a scratch
        # buffer that lives only for this read, so a reader holds no scratch between reads.
        scratch = torch.empty(registration_bytes, dtype=torch.uint8)
        try:
            await (
                RDMAAction()
                .read_remote(scratch, remote_buffer.buffer)
                .submit(**submit_kwargs)
            )
        except BaseException:
            # A failed or timed-out read may still write into `scratch`: Monarch does not say
            # whether a timeout cancels the transfer. So it is never freed, as `RDMAObject`'s
            # reader keeps a failed read's staging buffer out of reuse.
            _scratch_of_failed_reads.append(scratch)
            raise
        local.copy_(
            scratch[remote_buffer.offset : remote_buffer.offset + remote_buffer.length]
        )

    def close(self, *, timeout: float | None = None) -> None:
        pass


def register_monarch_transport() -> None:
    """Make `new_transport("monarch")` build a `MonarchTransport` in this process."""
    register_transport("monarch", MonarchTransport, replace=True)
