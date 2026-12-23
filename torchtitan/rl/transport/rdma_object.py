# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RDMA for large values sent between processes: the process that registers a value (its owner)
keeps it, and the process that receives the value reads it by RDMA instead of getting it in the
message.

    owner --RDMAObject, in a message--> reader
    owner <==RDMA read (the value)====== reader

A process registers a picklable value as an `RDMAObject`, sends the object in a message, and the
receiver reads the value. It moves bytes with torch transport (`torch.distributed._transport`) and
its "nixl" backend, so every owner and reader needs the `nixl` package
(`scripts/install_rl_env.sh`).

    any picklable value
      -> RDMAObject: register, read, drop (pickle protocol 5, large arrays and tensors out of
         band); per process, an owner transport with a pool of registered chunks and a reader
         transport
        -> torch transport: register_memory, to_remote_buffer, read
          -> backend: "nixl"

Why the pool never unregisters: each NIXL read loads the owner's metadata for the buffer into the
reader, and the owner's unregister never reaches the reader. Once the owner registers a new buffer
over an address range it freed, a reader's lookup can match the freed buffer and fail
(`NIXL_ERR_NOT_FOUND`) or read through a deregistered key. A pool that reuses registrations keeps
every buffer a reader has loaded valid.
"""

from __future__ import annotations

import bisect
import dataclasses
import io
import pickle
import socket
import threading
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import numpy as np
import torch

# TODO: torch.distributed._transport is a private upstream API; switch to a public one once it exists (no upstream issue yet).
from torch.distributed._transport import new_transport, wait_all

from torchtitan.tools.utils import round_up

if TYPE_CHECKING:
    from torch.distributed._transport import RemoteBuffer, Transport


class RDMAError(RuntimeError):
    """RDMA cannot move a value: the torch transport backend is unavailable in this process, or
    a read failed (an unreachable owner, a broken fabric, a transfer timeout). Every later read
    would likely fail too, so callers end the run rather than retry."""


# Seconds a reader waits for one read before raising `RDMAError`: far above a healthy read, so
# only a dead owner or a broken fabric reaches it.
_READ_TIMEOUT_S = 60.0

# Smallest owner pool chunk; the pool grows by at least its current size, so it registers few chunks.
_MIN_POOL_CHUNK_BYTES = 64 * 2**20
_ALIGNMENT = 16
"""Every pool range, and every out-of-band buffer of a registered value, starts at a multiple of
this many bytes."""
# Bytes of each field of a registered value's header: little-endian uint64.
_HEADER_FIELD_BYTES = 8


@dataclasses.dataclass(slots=True)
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

# Per process: one owner transport with its URL and pool, and one reader transport with the owner URLs it
# connected to. Separate agents, so a process can read what it owns. The lock guards their creation, the
# owner pool and the connected URLs: transports lock internally.
_owner: tuple[Transport, bytes, _OwnerPool] | None = None
_reader: tuple[Transport, set[bytes]] | None = None
_transports_lock = threading.Lock()


def _new_transport() -> Transport:
    try:
        return new_transport(_BACKEND)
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


def start_owner() -> None:
    """Create this process's owner transport, so a host without the backend fails at its
    service's setup, not at its first value."""
    with _transports_lock:
        _get_owner()


def _connected_reader(rdma_object: RDMAObject) -> Transport:
    """This process's reader transport, connected to `rdma_object`'s owner."""
    global _reader
    with _transports_lock:
        if _reader is None:
            _reader = (_new_transport(), set())
        transport, urls = _reader
        # Reads require a connected peer; connect() also reloads the owner's metadata, so once per owner.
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


def _tensor_from_buffer(
    buffer: memoryview, dtype: torch.dtype, shape: tuple[int, ...]
) -> torch.Tensor:
    """A tensor `_Pickler` put out of band, as a view of its bytes in the read buffer."""
    return torch.frombuffer(buffer, dtype=torch.uint8).view(dtype).view(shape)


class _Pickler(pickle.Pickler):
    """Protocol 5, with plain CPU tensors of at least `min_buffer_bytes` out of band as their
    bytes, rebuilt by `_tensor_from_buffer`: torch pickles a tensor's storage in band otherwise.
    Numpy arrays go out of band on their own (`buffer_callback` decides)."""

    def __init__(
        self,
        file: io.BytesIO,
        *,
        min_buffer_bytes: int,
        buffer_callback: Callable[[pickle.PickleBuffer], bool],
    ) -> None:
        super().__init__(file, protocol=5, buffer_callback=buffer_callback)
        self._min_buffer_bytes = min_buffer_bytes

    def reducer_override(self, obj: Any) -> Any:
        if (
            type(obj) is torch.Tensor
            and obj.device.type == "cpu"
            and obj.layout == torch.strided
            and not obj.requires_grad
            and obj.nbytes >= self._min_buffer_bytes
        ):
            data = obj.contiguous().reshape(-1).view(torch.uint8).numpy()
            return _tensor_from_buffer, (
                pickle.PickleBuffer(data),
                obj.dtype,
                tuple(obj.shape),
            )
        return NotImplemented


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class RDMAObject:
    """A picklable value that stays in its owner, the process that registered it, in memory
    registered with torch transport; a reader reads it by RDMA, in one read.

    Example:
        rdma_object = RDMAObject.register(microbatch, min_buffer_bytes=1024)  # owner
        microbatch = await rdma_object.read()  # reader, in another process
        await rdma_object.drop()  # owner, after every reader has read it
    """

    owner_url: bytes
    """The owner's `Transport.bind()`; a reader connects to it once."""

    owner_host: str
    """The owner's host name, for errors."""

    remote_buffer: RemoteBuffer
    """The value's range of a chunk of the owner's pool."""

    num_bytes: int

    registered: list[tuple[_PoolChunk, int, int]] = dataclasses.field(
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
    def register(cls, value: Any, *, min_buffer_bytes: int) -> RDMAObject:
        """`value` pickled (protocol 5) into one range of the owner pool. Its numpy arrays and
        plain CPU tensors of at least `min_buffer_bytes` go out of band: they follow the pickle
        bytes, each at a 16-byte aligned offset, so that `read` returns them as views of its read
        buffer instead of copies; smaller ones stay in the pickle bytes. A header at the start
        locates both, as uint64s: the pickle bytes' length, the number of buffers, then each
        buffer's offset and length.

            value = [sample]  # token_ids 4000 B, loss_mask 500 B; min_buffer_bytes=1024
            0:       header [n, 1, offset, 4000], 4 uint64s
            32:      pickle bytes, n B, with loss_mask in them
            offset:  token_ids, at round_up(32 + n, 16)
        """
        buffers: list[memoryview] = []

        def put_out_of_band(buffer: pickle.PickleBuffer) -> bool:
            # False puts `buffer` out of band; True keeps it in the pickle bytes.
            if buffer.raw().nbytes < min_buffer_bytes:
                return True
            buffers.append(buffer.raw())
            return False

        file = io.BytesIO()
        _Pickler(
            file, min_buffer_bytes=min_buffer_bytes, buffer_callback=put_out_of_band
        ).dump(value)
        pickle_bytes = file.getbuffer()
        header = [len(pickle_bytes), len(buffers)]
        header_num_bytes = _HEADER_FIELD_BYTES * (2 + 2 * len(buffers))
        num_bytes = header_num_bytes + len(pickle_bytes)
        for buffer in buffers:
            offset = round_up(num_bytes, _ALIGNMENT)
            header += [offset, buffer.nbytes]
            num_bytes = offset + buffer.nbytes
        destination, rdma_object = cls._allocate(num_bytes)
        destination[:header_num_bytes] = np.array(header, dtype="<u8").view(np.uint8)
        destination[
            header_num_bytes : header_num_bytes + len(pickle_bytes)
        ] = np.frombuffer(pickle_bytes, dtype=np.uint8)
        for buffer, offset in zip(buffers, header[2::2], strict=True):
            destination[offset : offset + buffer.nbytes] = np.frombuffer(
                buffer, dtype=np.uint8
            )
        return rdma_object

    @classmethod
    def _allocate(cls, num_bytes: int) -> tuple[np.ndarray, RDMAObject]:
        """A writable uint8 array of `num_bytes` in the owner pool, and the object that reads it
        once `register` has written the value into it."""
        # Every range starts 16-byte aligned, whatever sizes came before it in the chunk.
        pool_nbytes = round_up(num_bytes, _ALIGNMENT)
        with _transports_lock:
            _, url, pool = _get_owner()
            chunk, offset = pool.allocate(pool_nbytes)
        rdma_object = cls(
            url,
            socket.gethostname(),
            chunk.remote_buffer.slice(offset, num_bytes),
            num_bytes,
            registered=[(chunk, offset, pool_nbytes)],
        )
        return chunk.buffer.numpy()[offset : offset + num_bytes], rdma_object

    async def read(self) -> Any:
        """The value, from its owner in one read. Its out-of-band arrays and tensors are views of
        the read buffer, not copies."""
        data = await self._read_bytes()
        pickle_num_bytes, num_buffers = np.frombuffer(
            data, dtype="<u8", count=2
        ).tolist()
        locations = np.frombuffer(
            data, dtype="<u8", count=2 * num_buffers, offset=2 * _HEADER_FIELD_BYTES
        ).tolist()
        pickle_start = _HEADER_FIELD_BYTES * (2 + 2 * num_buffers)
        return pickle.loads(
            data[pickle_start : pickle_start + pickle_num_bytes],
            buffers=[
                data[offset : offset + num_bytes]
                for offset, num_bytes in zip(
                    locations[::2], locations[1::2], strict=True
                )
            ],
        )

    async def _read_bytes(self) -> memoryview:
        """Read the value's bytes from its owner into a buffer registered for this read alone,
        and return that buffer, not a copy: a copy would add most of a read's time again (256
        values of 1.1 MB on one host: ~260 ms to read, ~190 ms more to copy)."""
        transport = _connected_reader(self)
        buffer = torch.empty(self.num_bytes, dtype=torch.uint8)
        memory = transport.register_memory(buffer)
        # On an error the buffer stays registered: the read may still be in flight (a timeout does
        # not cancel it).
        try:
            await wait_all(
                [
                    transport.read(
                        memory.to_mutable_view(), self.remote_buffer, async_op=True
                    )
                ],
                timeout=_READ_TIMEOUT_S,
            )
        except Exception as error:
            raise _read_error(self, error) from error
        transport.unregister_memory(memory)
        return memoryview(buffer.numpy())

    async def drop(self) -> None:
        """On the owner, after every reader has read it: its range goes back to the pool, still
        registered. A read after `drop()` returns whatever reuses the range, so callers drop only
        once every read has completed."""
        with _transports_lock:
            for chunk, offset, nbytes in self.registered:
                chunk.release(offset, nbytes)
        self.registered.clear()
