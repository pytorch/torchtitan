# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RDMA for large bytes values sent between services: the process that registers a value (its
owner) keeps it, and the process that receives the value reads it by RDMA instead of getting it in
the message.

    owner --message carrying an RDMAObject--> reader  ==RDMA read==> owner

A service registers bytes as an `RDMAObject`, sends the object in a message, and the receiver
reads it. It moves bytes with torch transport (`torch.distributed._transport`) and its "nixl"
backend, so every owner and reader needs the `nixl` package (`scripts/install_rl_env.sh`). Each
owner and reader process runs NIXL's progress thread, which keeps one CPU core busy (nixl 1.5).

    RDMAObject: register, read, drop; per process, an owner transport with a pool of registered
    chunks and a reader transport
        -> torch transport: register_memory, to_remote_buffer, read_async
          -> backend: "nixl"

Why the pool never unregisters: each NIXL read loads the owner's metadata for the buffer into the
reader, and the owner's unregister never reaches the reader. Once the owner registers a new buffer
over an address range it freed, a reader's lookup can match the freed buffer and fail
(`NIXL_ERR_NOT_FOUND`) or read through a deregistered key. A pool that reuses registrations keeps
every buffer a reader has loaded valid.
"""

from __future__ import annotations

import bisect
import socket
import threading
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import numpy as np
import torch

# TODO: torch.distributed._transport is a private upstream API; switch to a public one once it
# exists (the same TODO as in model_state_dict.py).
from torch.distributed._transport import new_transport

if TYPE_CHECKING:
    from torch.distributed._transport import RemoteBuffer, Transport


class RDMAError(RuntimeError):
    """RDMA cannot move a value: the torch transport backend is unavailable in this process, or
    a read failed (an unreachable owner, a broken fabric, a transfer timeout). Every later read
    would likely fail too, so callers end the run rather than retry."""


# Seconds a reader waits for one read before raising `RDMAError`: far above the slowest read
# measured across 2 GB300 hosts (0.76 s, 32 reads in flight with the reader pinned to one CPU), so
# only a dead owner or a broken fabric reaches it.
_READ_TIMEOUT_S = 60.0

# Smallest owner pool chunk; the pool grows by at least its current size, so it registers few
# chunks.
_MIN_POOL_CHUNK_BYTES = 64 * 2**20


@dataclass(slots=True)
class _PoolChunk:
    """One registered CPU buffer of an `_OwnerPool`; never unregistered."""

    buffer: torch.Tensor

    remote_buffer: RemoteBuffer
    """The `RemoteBuffer` of the whole chunk; values go out as slices of it."""

    free: list[tuple[int, int]]
    """Free (offset, nbytes) ranges, sorted by offset and never adjacent."""

    def allocate(self, nbytes: int) -> int | None:
        for index, (offset, free_nbytes) in enumerate(self.free):
            if free_nbytes < nbytes:
                continue
            if free_nbytes == nbytes:
                del self.free[index]
            else:
                self.free[index] = (offset + nbytes, free_nbytes - nbytes)
            return offset
        return None

    def release(self, offset: int, nbytes: int) -> None:
        inserted = bisect.bisect(self.free, (offset, nbytes))
        self.free.insert(inserted, (offset, nbytes))
        # Merge with the next range, then with the previous one.
        for index in (inserted, inserted - 1):
            if index < 0 or index + 1 >= len(self.free):
                continue
            (start, length), (next_start, next_length) = self.free[index : index + 2]
            if start + length == next_start:
                self.free[index : index + 2] = [(start, length + next_length)]


# TODO: register values directly once a NIXL reader can update a cached key
# (https://github.com/ai-dynamo/nixl/issues/1267), or free idle chunks once torch transport
# invalidates a reader's loaded sections when their owner unregisters them
# (https://github.com/pytorch/pytorch/issues/206300).
class _OwnerPool:
    """Registered CPU memory that the owner copies values into, reused across values and never
    unregistered (module docstring). Costs one copy per value.

    Any process holding one value's object can read its whole chunk while the owner lives.

    Not thread-safe: callers hold `_transports_lock`.
    """

    def __init__(self, transport: Transport) -> None:
        self._transport = transport
        self._chunks: list[_PoolChunk] = []

    def allocate(self, nbytes: int) -> tuple[_PoolChunk, int]:
        """Return a chunk and the offset of `nbytes` free bytes in it."""
        for chunk in self._chunks:
            offset = chunk.allocate(nbytes)
            if offset is not None:
                return chunk, offset
        pool_nbytes = sum(chunk.buffer.numel() for chunk in self._chunks)
        buffer = torch.empty(
            max(nbytes, pool_nbytes, _MIN_POOL_CHUNK_BYTES), dtype=torch.uint8
        )
        memory = self._transport.register_memory(buffer)
        chunk = _PoolChunk(buffer, memory.to_remote_buffer(), [(0, buffer.numel())])
        self._chunks.append(chunk)
        offset = chunk.allocate(nbytes)
        assert offset == 0
        return chunk, offset


_BACKEND = "nixl"
"""The torch transport backend of every RDMA object."""

# Per process: one owner transport with its URL and pool, and one reader transport with the owner
# URLs it connected to. Separate agents, so a process can read what it owns. The lock guards their
# creation, the owner pool and the connected URLs: transports lock internally.
_owner: tuple[Transport, bytes, _OwnerPool] | None = None
_reader: tuple[Transport, set[bytes]] | None = None
_transports_lock = threading.Lock()


def _new_transport(**kwargs: Any) -> Transport:
    try:
        return new_transport(_BACKEND, **kwargs)
    except Exception as error:
        raise RDMAError(
            f"torch transport backend {_BACKEND!r} is unavailable on "
            f"{socket.gethostname()}: {type(error).__name__}: {error}. Install it "
            "(scripts/install_rl_env.sh)."
        ) from error


def _get_owner() -> tuple[Transport, bytes, _OwnerPool]:
    """Callers hold `_transports_lock`."""
    global _owner
    if _owner is None:
        transport = _new_transport()
        # Bound before any registration: NIXL's URL lists every registration live at bind() time,
        # and each remote buffer carries its own.
        _owner = (transport, transport.bind(), _OwnerPool(transport))
    return _owner


def _connected_reader(rdma_object: RDMAObject) -> Transport:
    """This process's reader transport, connected to `rdma_object`'s owner."""
    global _reader
    with _transports_lock:
        if _reader is None:
            _reader = (_new_transport(), set())
        transport, urls = _reader
        # Reads require a connected peer; connect() also reloads the owner's metadata, so once
        # per owner.
        if rdma_object.owner_url not in urls:
            try:
                transport.connect(rdma_object.owner_url)
            except Exception as error:
                raise _read_error(rdma_object, error) from error
            urls.add(rdma_object.owner_url)
        return transport


def _read_error(rdma_object: RDMAObject, error: Exception) -> RDMAError:
    return RDMAError(
        f"{socket.gethostname()} could not read an RDMA object from {rdma_object.owner_host}: "
        f"{type(error).__name__}: {error}"
    )


@dataclass(frozen=True, slots=True, eq=False)
class RDMAObject:
    """A bytes value that stays in its owner, the process that registered it, in memory
    registered with torch transport; a reader reads it by RDMA.

    Example:
        rdma_object = RDMAObject.register(data)  # owner
        data = await rdma_object.read()            # reader, in another process: the bytes
        await rdma_object.drop()                   # owner, after every reader has read it
    """

    owner_url: bytes
    """The owner's `Transport.bind()`; a reader connects to it once."""

    owner_host: str
    """The owner's host name, for errors."""

    remote_buffer: RemoteBuffer
    """The value's range of a chunk of the owner's pool."""

    num_bytes: int

    registered: list[tuple[_PoolChunk, int, int]] = field(
        default_factory=list, compare=False, repr=False
    )
    """Owner only, not pickled or copied: the (chunk, offset, nbytes) pool range holding the
    value, kept until `drop()`."""

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            RDMAObject,
            (self.owner_url, self.owner_host, self.remote_buffer, self.num_bytes),
        )

    @classmethod
    def register(cls, data: bytes | bytearray) -> RDMAObject:
        """`data`, copied into the owner pool."""
        num_bytes = len(data)
        with _transports_lock:
            _, url, pool = _get_owner()
            chunk, offset = pool.allocate(num_bytes)
        chunk.buffer.numpy()[offset : offset + num_bytes] = np.frombuffer(
            data, dtype=np.uint8
        )
        return cls(
            url,
            socket.gethostname(),
            chunk.remote_buffer.slice(offset, num_bytes),
            num_bytes,
            registered=[(chunk, offset, num_bytes)],
        )

    async def read(self) -> bytes:
        """Read the value from its owner into a buffer registered for this read alone, and return
        a copy."""
        transport = _connected_reader(self)
        buffer = torch.empty(self.num_bytes, dtype=torch.uint8)
        memory = transport.register_memory(buffer)
        # On an error the buffer stays registered: the read may still be in flight (a timeout does
        # not cancel it).
        try:
            await transport.read_async(
                memory.to_mutable_view(), self.remote_buffer, timeout=_READ_TIMEOUT_S
            )
        except Exception as error:
            raise _read_error(self, error) from error
        transport.unregister_memory(memory)
        return buffer.numpy().tobytes()

    async def drop(self) -> None:
        """On the owner, after every reader has read it: its range goes back to the pool, still
        registered. A read after `drop()` returns whatever reuses the range, so callers drop only
        once every read has completed."""
        with _transports_lock:
            for chunk, offset, nbytes in self.registered:
                chunk.release(offset, nbytes)
        self.registered.clear()
