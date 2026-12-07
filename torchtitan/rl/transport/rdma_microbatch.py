# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Default RDMA path for trainer microbatches (`TrainingBatchBuilder.Config.rdma_min_tensor_bytes=None` turns it off): the
process that registers them keeps the large tensors, and each trainer rank reads its own column over NIXL
(`torch.distributed._transport`).
"""

from __future__ import annotations

import asyncio
import bisect
import contextvars
import dataclasses
import math
import threading
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, TYPE_CHECKING

import torch

# TODO: torch.distributed._transport is a private upstream API; switch to a public one once it exists (no upstream issue yet).
from torch.distributed._transport import new_transport, wait_all
from torch.utils import _pytree as pytree

from torchtitan.observability import structured_logger as sl
from torchtitan.tools.utils import round_up

if TYPE_CHECKING:
    from torchtitan.rl.trainer.training_batch_builder import TrainingMicrobatch

# Byte alignment of each tensor in a reader's buffer, so it can be viewed as any dtype.
_ALIGNMENT = 16

# Seconds a trainer rank waits for one microbatch's reads before raising.
_READ_TIMEOUT_S = 60.0

# Smallest owner pool chunk; the pool grows by at least its current size, so it registers few chunks.
_MIN_POOL_CHUNK_BYTES = 64 * 2**20


def _aligned(nbytes: int) -> int:
    return round_up(nbytes, _ALIGNMENT)


@dataclasses.dataclass(slots=True)
class _PoolChunk:
    """One registered CPU buffer of an `_OwnerPool`; never unregistered."""

    buffer: torch.Tensor
    remote_buffer: Any
    """The `RemoteBuffer` of the whole chunk; tensors go out as slices of it."""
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


class _OwnerPool:
    """Registered CPU memory that the owner copies large tensors into, reused across batches.

    Why not register the tensors themselves: a NIXL reader caches each remote registration by address and
    can't update its key (https://github.com/ai-dynamo/nixl/issues/1267). A later batch allocated at a
    freed address gets a new key, and the reader's transfers to that address then fail. Pool chunks are
    registered once and never unregistered, so every address keeps its key. Costs one copy per tensor.
    TODO: register tensors directly once NIXL readers can update a cached key.

    Any job process holding one microbatch's remote buffer can read its whole chunk while the owner lives.

    Not thread-safe: callers hold `_transports_lock`.
    """

    def __init__(self, transport: Any) -> None:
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


# Per process: one owner transport with its URL and pool, and one reader transport with the owner URLs it
# connected to. Separate agents, so a process can read what it owns. The lock guards their creation, the
# owner pool and the connected URLs: transports lock internally.
_owner: tuple[Any, bytes, _OwnerPool] | None = None
_reader: tuple[Any, set[bytes]] | None = None
_transports_lock = threading.Lock()


def _get_owner() -> tuple[Any, bytes, _OwnerPool]:
    """Callers hold `_transports_lock`."""
    global _owner
    if _owner is None:
        transport = new_transport("nixl")
        # Bound before any registration: NIXL's URL lists every registration live at bind() time,
        # and each remote buffer carries its own.
        _owner = (transport, transport.bind(), _OwnerPool(transport))
    return _owner


def _connected_reader(url: bytes) -> Any:
    """This process's reader transport, connected to the owner at `url`."""
    global _reader
    with _transports_lock:
        if _reader is None:
            # A reader progresses its reads by polling them in wait_all; an idle NIXL progress
            # thread would spin a core per trainer rank.
            _reader = (new_transport("nixl", enable_prog_thread=False), set())
        transport, urls = _reader
        # Reads require a connected peer; connect() also reloads the owner's metadata, so once per owner.
        if url not in urls:
            transport.connect(url)
            urls.add(url)
        return transport


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class RDMAMicrobatch:
    """A `TrainingMicrobatch` whose large tensors stay in its owner, the process that registered it.
    Trainer ranks read them over NIXL (`torch.distributed._transport`).

    Example:
        rdma_microbatch = RDMAMicrobatch.register(  # owner
            microbatch, min_bytes=1024, batch_index=0, dp_rank=1, microbatch_index=2
        )
        microbatch = await rdma_microbatch.read()  # trainer rank: one read for all large tensors
        await rdma_microbatch.drop()               # owner, after every rank has read it
    """

    fields: dict[str, Any]
    """The microbatch's fields: tensors of at least `min_bytes` (also inside `model_kwargs`) as
    `_TensorRef`s, the rest by value. Tensors inside a container that pytree can't flatten also go by value."""

    batch_index: int
    """How many batches the owner registered before this one."""

    dp_rank: int
    """The trainer DP rank that should read it."""

    microbatch_index: int
    """Its position in that rank's column."""

    url: bytes
    """The owner's transport address."""

    remote: Any
    """The owner's `RemoteBuffer` holding the large tensors back to back, each at an `_ALIGNMENT`-aligned
    offset in `tree_leaves` order; None without large tensors."""

    registered: list[tuple[_PoolChunk, int, int]] = dataclasses.field(
        default_factory=list, compare=False, repr=False
    )
    """Owner only, not pickled or copied: the (chunk, offset, nbytes) pool range holding the tensors, kept
    until `drop()`."""

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            RDMAMicrobatch,
            (
                self.fields,
                self.batch_index,
                self.dp_rank,
                self.microbatch_index,
                self.url,
                self.remote,
            ),
        )

    @staticmethod
    def start_owner() -> None:
        """Create this process's owner transport, so a missing NIXL fails at startup, not at the first
        `register()`."""
        with _transports_lock:
            _get_owner()

    @classmethod
    def register(
        cls,
        microbatch: TrainingMicrobatch,
        *,
        min_bytes: int,
        batch_index: int,
        dp_rank: int,
        microbatch_index: int,
    ) -> RDMAMicrobatch:
        fields = {
            field.name: getattr(microbatch, field.name)
            for field in dataclasses.fields(microbatch)
        }

        def is_large(leaf: Any) -> bool:
            return isinstance(leaf, torch.Tensor) and leaf.nbytes >= min_bytes

        nbytes = sum(
            _aligned(leaf.nbytes)
            for leaf in pytree.tree_leaves(fields)
            if is_large(leaf)
        )
        with _transports_lock:
            _, url, pool = _get_owner()
            if not nbytes:
                return cls(fields, batch_index, dp_rank, microbatch_index, url, None)
            chunk, start = pool.allocate(nbytes)
        offset = start

        def copy_tensor(tensor: torch.Tensor) -> _TensorRef:
            nonlocal offset
            # Offsets are aligned, so the bytes can be viewed as any dtype.
            chunk.buffer[offset : offset + tensor.nbytes].view(tensor.dtype).view(
                tensor.shape
            ).copy_(tensor)
            offset += _aligned(tensor.nbytes)
            return _TensorRef(tensor.shape, tensor.dtype)

        # tree_map_only visits the large tensors in tree_leaves order.
        fields = pytree.tree_map_only(is_large, copy_tensor, fields)
        return cls(
            fields,
            batch_index,
            dp_rank,
            microbatch_index,
            url,
            chunk.remote_buffer.slice(start, nbytes),
            registered=[(chunk, start, nbytes)],
        )

    async def read(self) -> TrainingMicrobatch:
        # Imported here: the training batch builder imports this module.
        from torchtitan.rl.trainer.training_batch_builder import TrainingMicrobatch

        if self.remote is None:
            return TrainingMicrobatch(**self.fields)
        # TODO: read into a reused, registered pinned pool. With max_num_documents also set, pinned
        # tensors removed the ~4 ms per microbatch in `TrainingEngine._forward_backward_body`'s TODO.
        buffer = torch.empty(self.remote.length, dtype=torch.uint8)
        transport = _connected_reader(self.url)
        memory = transport.register_memory(buffer)
        # On an error the buffer stays registered: reads may still be in flight, and the step fails.
        await wait_all(
            [transport.read(memory.to_mutable_view(), self.remote, async_op=True)],
            timeout=_READ_TIMEOUT_S,
        )
        transport.unregister_memory(memory)
        offset = 0

        def view_tensor(tensor_ref: _TensorRef) -> torch.Tensor:
            nonlocal offset
            tensor = buffer[offset : offset + tensor_ref.nbytes].view(tensor_ref.dtype)
            offset += _aligned(tensor_ref.nbytes)
            return tensor.view(tensor_ref.shape)

        # tree_map_only visits the refs in tree_leaves order, as register() laid them out.
        return TrainingMicrobatch(
            **pytree.tree_map_only(_TensorRef, view_tensor, self.fields)
        )

    async def drop(self) -> None:
        # Freed ranges stay registered and get reused, so a read after drop() returns wrong data
        # instead of failing. Callers must drop only once every rank's read has completed.
        with _transports_lock:
            for chunk, offset, nbytes in self.registered:
                chunk.release(offset, nbytes)
        self.registered.clear()


@dataclasses.dataclass(frozen=True, slots=True)
class _TensorRef:
    """The shape and dtype of a tensor in its `RDMAMicrobatch.remote`."""

    shape: torch.Size
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


# Reads queued behind the one the engine waits on. A rank holds at most 4 microbatches on
# the host: these 2, the one waited on, and the previous one, still in the engine's loop.
_NUM_MICROBATCHES_READ_AHEAD = 2


class RDMAMicrobatchPrefetcher:
    """Yields this rank's microbatches in order, reading the next ones on a background thread.

    Implements only what `TrainingEngine.forward_backward` uses: `len()` and one in-order pass.

    Example:
        prefetcher = RDMAMicrobatchPrefetcher([rdma_microbatch_0, ..., rdma_microbatch_3])
        len(prefetcher)  # 4
        for [microbatch] in prefetcher:
            train(microbatch)

        read thread:  read 0 | read 1, read 2 | read 3  |
        main thread:  wait   | train 0        | train 1 | train 2 | train 3
    """

    def __init__(self, rdma_microbatches: list[RDMAMicrobatch]) -> None:
        self._rdma_microbatches = rdma_microbatches
        # This rank's total read time, hidden or not; final once the pass ends.
        self.read_s = 0.0

    def __len__(self) -> int:
        return len(self._rdma_microbatches)

    def __iter__(self) -> Iterator[list[TrainingMicrobatch]]:
        def wait_for_microbatch(read: Future[TrainingMicrobatch]) -> TrainingMicrobatch:
            # The span is the read time that training did not hide.
            with sl.log_trace_span("wait_for_microbatch"):
                return read.result()

        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="microbatch_read")
        reads: deque[Future[TrainingMicrobatch]] = deque()
        try:
            for rdma_microbatch in self._rdma_microbatches:
                # Copy the actor's context: in a bare thread an actor framework can start a second
                # client (Monarch does).
                # Create the coroutine there too, so a cancelled read doesn't leave one unawaited.
                reads.append(
                    pool.submit(
                        contextvars.copy_context().run, self._read, rdma_microbatch
                    )
                )
                if len(reads) > _NUM_MICROBATCHES_READ_AHEAD:
                    yield [wait_for_microbatch(reads.popleft())]
            while reads:
                yield [wait_for_microbatch(reads.popleft())]
        finally:
            # The pass ended, or the generator was closed or collected (e.g. a failed step). Cancel the queued
            # reads: with the training batch builder gone, each would wait out `_READ_TIMEOUT_S`. The running read finishes.
            pool.shutdown(cancel_futures=True)

    def _read(self, rdma_microbatch: RDMAMicrobatch) -> TrainingMicrobatch:
        start = time.perf_counter()
        microbatch = asyncio.run(rdma_microbatch.read())
        self.read_s += time.perf_counter() - start
        # Preprocess the images here too, so training hides it like the read.
        return microbatch.preprocess_images()
