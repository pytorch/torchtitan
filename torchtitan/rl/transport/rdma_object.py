# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in RDMA path for large bytes values sent between services: the process that registers a
value (its owner) keeps it, and the process that receives the value reads it by RDMA instead of
getting it in the message.

    rollout worker --Prompt--> generator rank 0  ==RDMA read==> rollout worker
                   (PromptImage.data: an RDMAObject per large image file)
    rollout worker --RDMARolloutGroupRef--> trainer DP replica leader
                                            ==RDMA read==> rollout worker (rollouts, image files)

A service registers bytes as an `RDMAObject`, sends the object in a message, and the receiver
reads it. It moves bytes with torch transport (`torch.distributed._transport`) and its "nixl"
backend, so every owner and reader needs the `nixl` package (`scripts/install_rl_env.sh`).

    keep_image_files, read_image_files (below), rollout groups (`rdma_rollout_group.py`)
      -> RDMAObject: register / allocate, read, drop; per process, an owner transport with a pool of
         registered chunks and a reader transport
        -> torch transport: register_memory, to_remote_buffer, read_async
          -> backend: "nixl"

Why the pool never unregisters: each NIXL read loads the owner's metadata for the buffer into the
reader, and the owner's unregister never reaches the reader. Once the owner registers a new buffer
over an address range it freed, a reader's lookup can match the freed buffer and fail
(`NIXL_ERR_NOT_FOUND`) or read through a deregistered key. A pool that reuses registrations keeps
every buffer a reader has loaded valid.
"""

from __future__ import annotations

import asyncio
import bisect
import socket
import threading
from dataclasses import dataclass, field, replace
from typing import Any, TYPE_CHECKING

import numpy as np
import torch

# TODO: torch.distributed._transport is a private upstream API; switch to a public one once it
# exists (the same TODO as in model_state_dict.py).
from torch.distributed._transport import new_transport

from torchtitan.observability import structured_logger as sl

if TYPE_CHECKING:
    from torch.distributed._transport import RemoteBuffer, Transport

    from torchtitan.rl.rollout.types import Prompt


class RDMAError(RuntimeError):
    """RDMA cannot move a value: the torch transport backend is unavailable in this process, or
    a read failed (an unreachable owner, a broken fabric, a transfer timeout). It ends the run:
    every later read would fail too, so no caller counts it as one failed request
    (`rdma_error`)."""


def rdma_error(error: BaseException) -> RDMAError | None:
    """The `RDMAError` that `error` is or carries: itself, a member of an exception group (a
    rollout of `run_group`'s task group), or the remote exception of a failed actor call (the
    actor system raises its own error with it as `exception`, as Monarch's `ActorError` does).

    Example:
        rdma_error(ActorError(ExceptionGroup("", [RDMAError("...")])))  # the RDMAError
        rdma_error(ValueError("..."))                                     # None
    """
    if isinstance(error, RDMAError):
        return error
    if isinstance(error, BaseExceptionGroup):
        return next(
            (found for inner in error.exceptions if (found := rdma_error(inner))), None
        )
    remote = getattr(error, "exception", None)
    return rdma_error(remote) if isinstance(remote, BaseException) else None


# Seconds a reader waits for one read before raising `RDMAError`, which ends the run: far above a
# 10 MB read with 32 in flight across 2 GB300 hosts (787 ms), so only a dead owner or a broken
# fabric reaches it.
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
            "(scripts/install_rl_env.sh), or turn RDMA off (rdma_min_image_bytes and "
            "rdma_min_group_bytes None)."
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
        rdma_file = RDMAObject.register(image.data)  # owner (a rollout worker)
        data = await rdma_file.read()  # reader (generator rank 0): a memoryview it owns
        await rdma_file.drop()         # owner, after every reader has read it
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
    def allocate(cls, num_bytes: int) -> tuple[np.ndarray, RDMAObject]:
        """A writable uint8 array of `num_bytes` in the owner pool, and the object that reads it
        once the caller has written it. For a value built in place, without `register`'s copy."""
        with _transports_lock:
            _, url, pool = _get_owner()
            chunk, offset = pool.allocate(num_bytes)
        rdma_object = cls(
            url,
            socket.gethostname(),
            chunk.remote_buffer.slice(offset, num_bytes),
            num_bytes,
            registered=[(chunk, offset, num_bytes)],
        )
        return chunk.buffer.numpy()[offset : offset + num_bytes], rdma_object

    @classmethod
    def register(cls, data: bytes | bytearray) -> RDMAObject:
        """`data`, copied into the owner pool."""
        destination, rdma_object = cls.allocate(len(data))
        destination[:] = np.frombuffer(data, dtype=np.uint8)
        return rdma_object

    async def read(self) -> memoryview:
        """Read the value from its owner into a buffer registered for this read alone, and return
        that buffer, not a copy: copying cost more than reading (256 values of 1.1 MB on one host:
        ~260 ms to read, ~190 ms more to copy)."""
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
        return memoryview(buffer.numpy())

    async def drop(self) -> None:
        """On the owner, after every reader has read it: its range goes back to the pool, still
        registered. A read after `drop()` returns whatever reuses the range, so callers drop only
        once every read has completed."""
        with _transports_lock:
            for chunk, offset, nbytes in self.registered:
                chunk.release(offset, nbytes)
        self.registered.clear()


def keep_image_files(
    prompt: Prompt, image_files: dict[str, RDMAObject], *, min_bytes: int | None
) -> Prompt:
    """`prompt` with each image file of at least `min_bytes` as an `RDMAObject` that stays in this
    process (a rollout worker) for generator rank 0 to read (`read_image_files`). With `min_bytes`
    None, `prompt` itself.

    `image_files` holds one rollout group's objects by `PromptImage.hash_value`: the siblings show
    the same images, and each turn's prompt shows every earlier image again, so each file is
    registered once, on the first prompt that shows it. The caller drops them after the group's
    last generate call.

    Example:
        image_files = {}
        sent = keep_image_files(prompt, image_files, min_bytes=1 << 20)  # a 5 MB file stays here
        prompt = await read_image_files(sent)  # generator rank 0: one read per kept file
        await asyncio.gather(*(file.drop() for file in image_files.values()))  # rollout worker
    """
    if min_bytes is None:
        return prompt
    images = []
    for image in prompt.images:
        data = image.file_bytes()
        if len(data) >= min_bytes:
            file = image_files.get(image.hash_value)
            if file is None:
                file = image_files[image.hash_value] = RDMAObject.register(data)
            image = replace(image, data=file)
        images.append(image)
    return replace(prompt, images=tuple(images))


async def read_image_files(prompt: Prompt) -> Prompt:
    """`prompt` with every image file as bytes: on generator rank 0, reads each file a rollout
    worker kept (`keep_image_files`), all in flight together.

    Raises:
        RDMAError: a read failed; the message names both hosts and the knob that sends image
            files by value instead.
    """
    kept = [image.data for image in prompt.images if isinstance(image.data, RDMAObject)]
    if not kept:
        return prompt
    with sl.log_trace_span("read_prompt_image_files"):
        try:
            files = iter(await asyncio.gather(*(file.read() for file in kept)))
        except RDMAError as error:
            raise RDMAError(
                f"{error}. Set BaseRolloutWorker.Config.rdma_min_image_bytes=None to send "
                "image files by value."
            ) from error
    return replace(
        prompt,
        images=tuple(
            replace(image, data=bytes(next(files)))
            if isinstance(image.data, RDMAObject)
            else image
            for image in prompt.images
        ),
    )
