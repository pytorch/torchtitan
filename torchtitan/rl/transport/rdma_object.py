# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in RDMA path for large bytes values sent between services: the process that registers a
value (its owner) keeps it, and the process that receives the value reads it by RDMA instead of
getting it in the message.

    rollout worker --RDMAPrompt--> generator rank 0  ==RDMA read==> rollout worker (image files)
    rollout worker --RDMARolloutGroupRef--> trainer DP replica leader
                                            ==RDMA read==> rollout worker (rollouts, image files)

A service registers bytes as an `RDMAObject`, sends the object in a message, and the receiver
reads it. It moves bytes with torch transport (`torch.distributed._transport`), whose backend is
picked by name (`BaseRolloutWorker.Config.rdma_backend`): "nixl" ships with torch, and "monarch"
(Monarch RDMA buffers) is `rl/actors/monarch/torch_transport.py`.

    RDMAImageFiles (below), rollout groups (`rdma_rollout_group.py`)
      -> RDMAObject: register / allocate, read, drop; one registered-memory pool per process and backend
        -> torch transport: register_memory, to_remote_buffer, read_async
          -> backend: "nixl" | "monarch"

Why the pool never unregisters: each NIXL read loads the owner's metadata for the buffer into the
reader, and the owner's unregister never reaches the reader. Once the owner registers a new buffer
over an address range it freed, a reader's lookup can match the freed buffer and fail
(`NIXL_ERR_NOT_FOUND`) or read through a deregistered key. A pool that reuses registrations keeps
every buffer a reader has loaded valid.
"""

from __future__ import annotations

import asyncio
import bisect
import collections
import socket
import threading
import weakref
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from torchtitan.observability import structured_logger as sl

if TYPE_CHECKING:
    # TODO: torch.distributed._transport is a private upstream API; switch to a public one once
    # it exists (the same TODO as in model_state_dict.py).
    from torch.distributed._transport import Memory, RemoteBuffer, Transport

    from torchtitan.rl.rollout.types import Prompt

# The smallest buffer the pool registers; smaller requests share its size.
_MIN_BUFFER_BYTES = 64 * 1024


def _buffer_size_class(num_bytes: int) -> int:
    """The size of the buffer the pool registers for a request of `num_bytes`: the smallest
    `m * 2**e` of at least `num_bytes` with `m` in 4..7, and at least 64 KiB. So a new buffer is
    at most 25% larger than its request, and requests of similar sizes share buffers.

    Example:
        _buffer_size_class(16 << 20)  # 16 MiB
        _buffer_size_class(17 << 20)  # 20 MiB
        _buffer_size_class(1024)      # 64 KiB
    """
    if num_bytes <= _MIN_BUFFER_BYTES:
        return _MIN_BUFFER_BYTES
    # 2**exponent is 1/8 to 1/4 of num_bytes, so the multiple is 5 to 8 (8 * 2**e = 4 * 2**(e + 1)).
    exponent = (num_bytes - 1).bit_length() - 3
    multiple = -(-num_bytes // (1 << exponent))
    return multiple << exponent


@dataclass(frozen=True, slots=True)
class _PooledBuffer:
    tensor: torch.Tensor
    """uint8, `_buffer_size_class` bytes."""

    memory: Memory

    remote_buffer: RemoteBuffer
    """The whole registration, as readers address it."""


# TODO: free idle buffers once torch transport invalidates a reader's loaded sections when their
# owner unregisters them (https://github.com/pytorch/pytorch/issues/206300). Today it does not
# (module docstring), so this pool never unregisters, and its memory never shrinks.
class _RegisteredBufferPool:
    """uint8 CPU buffers registered with one transport, handed out and taken back, and never
    unregistered (module docstring). A request takes the smallest free buffer of at least its
    size class, else registers a buffer of its size class: taking only its own class would hold
    the sum of each class's peak, which grew to 6.4 GB per worker in 24 Terminal-Bench steps with
    at most 1.7 GB in use. Callers serialize access (`_Endpoint`)."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport
        self._buffers: list[_PooledBuffer] = []
        # Released buffers as (size, index), sorted, so a request finds the smallest that fits.
        self._free: list[tuple[int, int]] = []
        self.registered_bytes = 0
        """Bytes of every buffer registered so far (the pool never shrinks)."""

    def acquire(self, num_bytes: int) -> int:
        size = _buffer_size_class(num_bytes)
        position = bisect.bisect_left(self._free, (size, -1))
        if position < len(self._free):
            return self._free.pop(position)[1]
        tensor = torch.empty(size, dtype=torch.uint8)
        memory = self._transport.register_memory(tensor)
        self._buffers.append(
            _PooledBuffer(
                tensor=tensor, memory=memory, remote_buffer=memory.to_remote_buffer()
            )
        )
        self.registered_bytes += size
        return len(self._buffers) - 1

    def release(self, index: int) -> None:
        bisect.insort(self._free, (self._buffers[index].tensor.numel(), index))

    def buffer(self, index: int) -> _PooledBuffer:
        return self._buffers[index]


class _Endpoint:
    """This process's torch transport for one backend: its connection URL, its pool (the values
    it owns and the staging buffers of its reads alike), and the owners it has connected to."""

    def __init__(self, backend: str) -> None:
        from torch.distributed._transport import new_transport

        try:
            self.transport = new_transport(backend, "cpu")
        except Exception as error:
            raise ValueError(
                f"torch transport backend {backend!r} is unavailable on "
                f"{socket.gethostname()}: {type(error).__name__}: {error}. Pick another with "
                "BaseRolloutWorker.Config.rdma_backend, or turn RDMA off "
                "(rdma_min_image_bytes and rdma_min_group_bytes None)."
            ) from error
        self.url = self.transport.bind()
        self._pool = _RegisteredBufferPool(self.transport)
        self._connected_urls: set[bytes] = set()
        # The owner side runs on its actor's event loop; a reader may read from another thread
        # (a trainer leader's prefetch thread).
        self._lock = threading.Lock()
        # Staging buffers of read values that are no longer referenced. A value's finalizer
        # appends here instead of taking `_lock`: garbage collection can run it in a thread that
        # already holds the lock. `allocate` returns them to the pool.
        self._unreferenced_staging: collections.deque[int] = collections.deque()

    def allocate(self, num_bytes: int) -> tuple[int, _PooledBuffer]:
        with self._lock:
            while self._unreferenced_staging:
                self._pool.release(self._unreferenced_staging.popleft())
            index = self._pool.acquire(num_bytes)
            return index, self._pool.buffer(index)

    def release(self, index: int) -> None:
        with self._lock:
            self._pool.release(index)

    async def read(self, rdma_object: RDMAObject) -> memoryview:
        num_bytes = rdma_object.num_bytes
        with self._lock:
            if rdma_object.owner_url not in self._connected_urls:
                self.transport.connect(rdma_object.owner_url)
                self._connected_urls.add(rdma_object.owner_url)
        index, staging = self.allocate(num_bytes)
        # On failure the staging buffer is never released: the transfer may still write into it
        # (a timeout does not cancel it).
        await self.transport.read_async(
            staging.memory.to_mutable_view(0, num_bytes),
            rdma_object.remote_buffer.slice(0, num_bytes),
        )
        # The value is the staging buffer itself, not a copy: copying cost more than reading
        # (256 values of 1.1 MB on one host: ~170 ms to read, ~210 ms more to copy). Once nothing
        # references the value or a view made from it, its finalizer queues the buffer, and the
        # next `allocate` returns it to the pool.
        value = staging.tensor.numpy()[:num_bytes]
        weakref.finalize(value, self._unreferenced_staging.append, index)
        return memoryview(value)


_endpoints: dict[str, _Endpoint] = {}
_endpoints_lock = threading.Lock()


def _endpoint(backend: str) -> _Endpoint:
    """This process's endpoint for `backend`, started on first use."""
    with _endpoints_lock:
        if backend not in _endpoints:
            _endpoints[backend] = _Endpoint(backend)
        return _endpoints[backend]


@dataclass(frozen=True, slots=True)
class RDMAObject:
    """A bytes value that stays in its owner, the process that registered it, in memory
    registered with torch transport; a reader reads it by RDMA.

    Example:
        rdma_file = RDMAObject.register(image.data, backend="nixl")  # owner (a rollout worker)
        data = await rdma_file.read()  # reader (generator rank 0): a memoryview it owns
        await rdma_file.drop()         # owner, after every reader has read it
    """

    backend: str
    """The torch transport backend that registered it, e.g. "nixl" or "monarch"; a reader reads
    it with the same backend."""

    owner_url: bytes
    """The owner's `Transport.bind()`; a reader connects to it once."""

    remote_buffer: RemoteBuffer
    """The owner's pooled registration, with the value at its start."""

    num_bytes: int

    buffer_index: int
    """The registration's index in the owner's pool."""

    @classmethod
    def allocate(cls, num_bytes: int, *, backend: str) -> tuple[np.ndarray, RDMAObject]:
        """A writable uint8 array of `num_bytes` in registered memory, and the object that reads
        it once the caller has written it. For a value built in place, without `register`'s copy."""
        endpoint = _endpoint(backend)
        index, pooled = endpoint.allocate(num_bytes)
        rdma_object = cls(
            backend=backend,
            owner_url=endpoint.url,
            remote_buffer=pooled.remote_buffer,
            num_bytes=num_bytes,
            buffer_index=index,
        )
        return pooled.tensor.numpy()[:num_bytes], rdma_object

    @classmethod
    def register(cls, data: bytes | bytearray, *, backend: str) -> RDMAObject:
        """`data`, copied into registered memory."""
        destination, rdma_object = cls.allocate(len(data), backend=backend)
        destination[:] = np.frombuffer(data, dtype=np.uint8)
        return rdma_object

    async def read(self) -> memoryview:
        """Read the value from its owner into this reader's registered memory. The memory stays
        the caller's while the returned view, or anything made from it, is referenced; then it
        goes back to this reader's pool."""
        return await _endpoint(self.backend).read(self)

    async def drop(self) -> None:
        """On the owner, after every reader has read it: its registration goes back to the pool,
        still registered."""
        _endpoint(self.backend).release(self.buffer_index)


@dataclass(frozen=True, slots=True)
class RDMAPrompt:
    """A prompt as a rollout worker sends it to generator rank 0: the image files that stay in
    the rollout worker, and the rest of the prompt by value. Without them, it is the whole prompt.

    Example:
        image_files = RDMAImageFiles(backend="nixl", min_bytes=1 << 20)
        rdma_prompt = image_files.register(prompt)  # rollout worker: a 5 MB file stays here
        prompt = await rdma_prompt.read()           # generator rank 0: one read per kept file
        await image_files.drop()                    # rollout worker, after the group's last call

        RDMAPrompt(prompt)                          # everything by value
    """

    prompt: Prompt
    """The prompt, with empty `data` in each image whose file is in `image_files`."""

    image_files: tuple[RDMAObject | None, ...] = ()
    """Per image of `prompt.images`, the file kept in the rollout worker, or None when the file
    is in `prompt`. Empty when every file is in `prompt`."""

    async def read(self) -> Prompt:
        """The prompt with every image file, reading the kept ones from the rollout worker."""
        if all(file is None for file in self.image_files):
            return self.prompt
        with sl.log_trace_span("read_prompt_image_files"):
            files = iter(
                await asyncio.gather(
                    *(file.read() for file in self.image_files if file is not None)
                )
            )
        return replace(
            self.prompt,
            images=tuple(
                image if file is None else replace(image, data=bytes(next(files)))
                for image, file in zip(
                    self.prompt.images, self.image_files, strict=True
                )
            ),
        )


class RDMAImageFiles:
    """One rollout group's image files that stay in the rollout worker for RDMA reads.

    A group's siblings carry the same images, and each turn's prompt carries every earlier
    image again, so each file of at least `min_bytes` is registered once, on the first prompt
    that carries it (keyed by `PromptImage.hash_value`), and every later prompt sends the same
    buffer. `drop` frees them all, after the group's last generate call; a file `register`
    would keep after that raises instead, since nothing would drop it.

    With `min_bytes` None, `register` sends every prompt whole.
    """

    def __init__(self, *, backend: str, min_bytes: int | None) -> None:
        self._backend = backend
        self._min_bytes = min_bytes
        self._files: dict[str, RDMAObject] = {}
        self._dropped = False

    def register(self, prompt: Prompt) -> RDMAPrompt:
        """`prompt` as generator rank 0 reads it: its files of at least `min_bytes` stay here."""
        min_bytes = self._min_bytes
        if min_bytes is None or all(
            len(image.data) < min_bytes for image in prompt.images
        ):
            return RDMAPrompt(prompt)
        image_files: list[RDMAObject | None] = []
        for image in prompt.images:
            if len(image.data) < min_bytes:
                image_files.append(None)
                continue
            file = self._files.get(image.hash_value)
            if file is None:
                if self._dropped:
                    raise RuntimeError(
                        "RDMAImageFiles.register after drop(): the group has finished, so "
                        "nothing would drop this file's buffer"
                    )
                file = RDMAObject.register(image.data, backend=self._backend)
                self._files[image.hash_value] = file
            image_files.append(file)
        return RDMAPrompt(
            replace(
                prompt,
                images=tuple(
                    image if file is None else replace(image, data=b"")
                    for image, file in zip(prompt.images, image_files, strict=True)
                ),
            ),
            tuple(image_files),
        )

    async def drop(self) -> None:
        """Free every registered file; after the group's last generate call has returned."""
        self._dropped = True
        files = list(self._files.values())
        self._files.clear()
        await asyncio.gather(*(file.drop() for file in files))


_PROBE_BYTES = bytes(range(256)) * 16


@dataclass(frozen=True, slots=True)
class RDMAProbe:
    """A small object a rollout worker registers at setup, so every process that reads its
    objects can check that it does before the first step (`check_rdma_probes`). It stays
    registered for the run."""

    host: str

    rdma_object: RDMAObject


def make_rdma_probe(backend: str) -> RDMAProbe:
    return RDMAProbe(
        host=socket.gethostname(),
        rdma_object=RDMAObject.register(_PROBE_BYTES, backend=backend),
    )


async def check_rdma_probes(probes: list[RDMAProbe], *, reader: str, knob: str) -> None:
    """Read every probe, all reads in flight together, and check the bytes. This also connects
    this reader to every owner, so the first read of a run pays no connection cost.

    Args:
        probes: One per rollout worker.
        reader: Who reads, for the error (e.g. "Generator rank 0").
        knob: The `BaseRolloutWorker.Config` field that turns this RDMA path off.

    Raises:
        ValueError: a read failed or returned wrong bytes, so the run fails at setup instead of
            mid-run, naming this reader's host and each failing owner's host.
    """
    results = await asyncio.gather(
        *(probe.rdma_object.read() for probe in probes), return_exceptions=True
    )
    failures = []
    for probe, result in zip(probes, results, strict=True):
        if isinstance(result, BaseException):
            failures.append(f"from {probe.host}: {type(result).__name__}: {result}")
        elif bytes(result) != _PROBE_BYTES:
            failures.append(f"from {probe.host}: wrong bytes")
    if failures:
        raise ValueError(
            f"{reader} on {socket.gethostname()} cannot read rollout worker RDMA objects: "
            f"{'; '.join(failures)}. Set BaseRolloutWorker.Config.{knob}=None to send these "
            "values in endpoint calls instead."
        )
