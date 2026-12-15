# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unified lifetime-scoped GPU memory pool wrapper (`CUDAPluggableAllocator` + `MemPool`).

Purpose and Design Rationale
----------------------------
Wraps the C++20 coalescing slab allocator (`csrc/unified_pool.cpp`) into PyTorch's
``CUDAPluggableAllocator`` and ``torch.cuda.MemPool`` interfaces so all compile-time
planned activations and transient per-block workspaces share one unified GPU slab per
device without static/dynamic pool partitioning overhead.

Pairs with ``torch.autograd.graph.saved_tensors_hooks`` so any tensor saved across an
execution unit's `[t_start, t_end]` lifetime boundary is explicitly marked escaped via
``ep_pool_mark_escaped`` and kept pinned until autograd consumes it.

Public API Overview
-------------------
- ``UnifiedPoolStats``: Typed Python snapshot of live pool occupancy and fragmentation.
- ``UnifiedMemoryPool``: Lifecycle manager for one per-device unified GPU slab.
  - ``use_pool()``: Context manager activating ``torch.cuda.use_mem_pool``.
  - ``scoped_autograd_hooks()``: Context manager tagging autograd-saved tensors.
  - ``enter_scope(op_id)`` / ``exit_scope(op_id, stream)``: Notify allocator of unit scope.
  - ``stats()``: Query exact ``UnifiedPoolStats`` from C++.
  - ``reclaim_ready()``: Reclaim completed deferred CUDA stream frees.
  - ``close()``: Release underlying GPU slab cleanly.

Example
-------
>>> from torchtitan.distributed.execution_plan.runtime.memory_pool import UnifiedPoolStats
>>> s = UnifiedPoolStats(1024, 512, 256, 256, 0, 1, 768, 0, 1, 0, 0.0)
>>> s.fragmentation_ratio
0.0
"""

import ctypes
import gc
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch

from torchtitan.distributed.execution_plan.compiler.native_build import build_unified_pool_so


class _CEpPoolStats(ctypes.Structure):
    _fields_ = [
        ("slab_bytes", ctypes.c_uint64),
        ("planned_reserve_bytes", ctypes.c_uint64),
        ("active_bytes", ctypes.c_uint64),
        ("peak_active_bytes", ctypes.c_uint64),
        ("escaped_bytes", ctypes.c_uint64),
        ("free_block_count", ctypes.c_uint64),
        ("largest_free_block_bytes", ctypes.c_uint64),
        ("deferred_free_count", ctypes.c_uint64),
        ("total_alloc_calls", ctypes.c_uint64),
        ("total_free_calls", ctypes.c_uint64),
        ("fragmentation_ratio", ctypes.c_double),
    ]


@dataclass(frozen=True, slots=True)
class UnifiedPoolStats:
    """Live telemetry snapshot from the unified lifetime-scoped GPU memory pool."""

    slab_bytes: int
    planned_reserve_bytes: int
    active_bytes: int
    peak_active_bytes: int
    escaped_bytes: int
    free_block_count: int
    largest_free_block_bytes: int
    deferred_free_count: int
    total_alloc_calls: int
    total_free_calls: int
    fragmentation_ratio: float


class UnifiedMemoryPool:
    """Manages one per-device unified lifetime-scoped GPU memory slab via CUDAPluggableAllocator."""

    def __init__(
        self,
        *,
        device: int | torch.device,
        slab_bytes: int,
        planned_reserve_bytes: int = 0,
        cache_dir: str | Path = ".execution_plan_artifacts",
        cxx_compiler: str = "g++",
    ) -> None:
        if slab_bytes <= 0:
            raise ValueError(f"slab_bytes must be > 0, got {slab_bytes}.")
        self.device_index = device.index if isinstance(device, torch.device) else int(device)
        if self.device_index is None:
            self.device_index = torch.cuda.current_device()
        self.slab_bytes = int(slab_bytes)
        self.planned_reserve_bytes = int(planned_reserve_bytes)

        self.so_path: Path = build_unified_pool_so(cache_dir=cache_dir, cxx_compiler=cxx_compiler)
        self._lib = ctypes.CDLL(str(self.so_path), mode=ctypes.RTLD_GLOBAL)
        self._configure_ctypes()

        rc = self._lib.ep_pool_init(
            ctypes.c_size_t(self.slab_bytes),
            ctypes.c_size_t(self.planned_reserve_bytes),
            ctypes.c_int(self.device_index),
        )
        if rc != 0:
            raise RuntimeError(
                f"ep_pool_init(slab_bytes={self.slab_bytes}, device={self.device_index}) "
                f"failed with error code {rc}."
            )

        self._pluggable = torch.cuda.memory.CUDAPluggableAllocator(
            str(self.so_path),
            "ep_unified_malloc",
            "ep_unified_free",
        )
        self.mem_pool = torch.cuda.MemPool(allocator=self._pluggable.allocator())
        self._closed = False

    def _configure_ctypes(self) -> None:
        self._lib.ep_pool_init.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
        self._lib.ep_pool_init.restype = ctypes.c_int
        self._lib.ep_pool_enter_scope.argtypes = [ctypes.c_int32]
        self._lib.ep_pool_enter_scope.restype = None
        self._lib.ep_pool_exit_scope.argtypes = [ctypes.c_int32, ctypes.c_void_p]
        self._lib.ep_pool_exit_scope.restype = None
        self._lib.ep_pool_mark_escaped.argtypes = [ctypes.c_void_p]
        self._lib.ep_pool_mark_escaped.restype = None
        self._lib.ep_pool_reclaim_ready.argtypes = []
        self._lib.ep_pool_reclaim_ready.restype = None
        self._lib.ep_pool_get_stats.argtypes = [ctypes.c_int, ctypes.POINTER(_CEpPoolStats)]
        self._lib.ep_pool_get_stats.restype = ctypes.c_int
        self._lib.ep_pool_destroy.argtypes = [ctypes.c_int]
        self._lib.ep_pool_destroy.restype = None

    def use_pool(self) -> AbstractContextManager[None]:
        """Return PyTorch context manager routing CUDA allocations into this unified pool."""
        return torch.cuda.use_mem_pool(self.mem_pool)

    @contextmanager
    def scoped_autograd_hooks(self) -> Iterator[None]:
        """Mark tensors saved across scopes by autograd as escaped inside the unified pool."""

        def _pack(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.is_cuda and tensor.device.index == self.device_index:
                ptr = tensor.data_ptr()
                if ptr != 0:
                    self._lib.ep_pool_mark_escaped(ctypes.c_void_p(ptr))
            return tensor

        def _unpack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            yield

    def enter_scope(self, op_id: int) -> None:
        """Mark entry into execution unit scope `op_id`."""
        self._lib.ep_pool_enter_scope(ctypes.c_int32(op_id))

    def exit_scope(self, op_id: int, stream: torch.cuda.Stream | None = None) -> None:
        """Mark exit from execution unit scope `op_id` on `stream`."""
        stream_ptr = 0 if stream is None else int(stream.cuda_stream)
        self._lib.ep_pool_exit_scope(ctypes.c_int32(op_id), ctypes.c_void_p(stream_ptr))

    def reclaim_ready(self) -> None:
        """Poll deferred CUDA events and coalesce completed frees immediately."""
        self._lib.ep_pool_reclaim_ready()

    def stats(self) -> UnifiedPoolStats:
        """Query exact live occupancy and fragmentation statistics from the C++ slab."""
        raw = _CEpPoolStats()
        rc = self._lib.ep_pool_get_stats(ctypes.c_int(self.device_index), ctypes.byref(raw))
        if rc != 0:
            raise RuntimeError(f"ep_pool_get_stats(device={self.device_index}) failed with rc={rc}.")
        return UnifiedPoolStats(
            slab_bytes=int(raw.slab_bytes),
            planned_reserve_bytes=int(raw.planned_reserve_bytes),
            active_bytes=int(raw.active_bytes),
            peak_active_bytes=int(raw.peak_active_bytes),
            escaped_bytes=int(raw.escaped_bytes),
            free_block_count=int(raw.free_block_count),
            largest_free_block_bytes=int(raw.largest_free_block_bytes),
            deferred_free_count=int(raw.deferred_free_count),
            total_alloc_calls=int(raw.total_alloc_calls),
            total_free_calls=int(raw.total_free_calls),
            fragmentation_ratio=float(raw.fragmentation_ratio),
        )

    def close(self) -> None:
        """Release the underlying GPU slab once all tensors and cached segments are freed."""
        if not self._closed:
            self.mem_pool = None  # type: ignore[assignment]
            self._pluggable = None  # type: ignore[assignment]
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device_index)
            self._lib.ep_pool_destroy(ctypes.c_int(self.device_index))
            self._closed = True
