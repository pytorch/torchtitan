# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Process-global single static unified GPU memory pool (`change_current_allocator`).

Purpose and Design Rationale
----------------------------
Replaces PyTorch's process-global CUDA allocator with our C++20 dual-ended
coalescing slab allocator (`csrc/unified_pool.cpp`) via
``torch.cuda.memory.change_current_allocator``. Every CUDA tensor in the entire
process across all threads (model parameters, gradients, optimizer states,
main-thread forward activations, background-thread C++ autograd backward tensors,
collective communication buffers, and transient workspaces) shares one contiguous pre-allocated
static GPU slab per device -- eliminating both external fragmentation and the
dual-pool HBM partitioning caused by thread-local ``MemPool`` contexts.

Pairs with ``torch.autograd.graph.saved_tensors_hooks`` so any tensor saved
across an execution unit's `[t_start, t_end]` lifetime boundary is explicitly
tagged via ``ep_pool_mark_escaped``.

Public API Overview
-------------------
- ``UnifiedPoolStats``: Typed Python snapshot of live pool occupancy, static-offset
  hits, and fragmentation.
- ``install_global_unified_pool(...)``: Install the process-global single static GPU
  slab allocator before the first CUDA allocation (idempotent).
- ``auto_install_unified_pool_if_ready(...)``: Transparently install the global static
  pool when CUDA is available, not yet initialized, and ``EP_DISABLE_AUTO_POOL != "1"``.
- ``is_global_unified_pool_installed()``: Query whether the global static pool is active.
- ``UnifiedMemoryPool``: Per-device controller handle bound to the active static slab.
  - ``for_device(...)``: Return the active handle for `device` (auto-installing when
    CUDA has not yet initialized its default allocator).
  - ``bind_static_offsets(offsets)`` / ``clear_static_offsets()``: Bind or clear Rust's
    compile-time 2D strip-packed byte offsets inside the static slab.
  - ``scoped_autograd_hooks()``: Context manager tagging autograd-saved tensors.
  - ``enter_scope(op_id)`` / ``exit_scope(op_id, stream)``: Notify allocator of unit scope.
  - ``stats()``: Query exact ``UnifiedPoolStats`` from C++.
  - ``reclaim_ready()``: Reclaim completed deferred CUDA stream frees.
  - ``close()``: Flush deferred frees, clear bound static plan, and release unused slab memory.

Example
-------
>>> from torchtitan.distributed.execution_plan.runtime.memory_pool import UnifiedPoolStats
>>> s = UnifiedPoolStats(1024, 512, 256, 256, 0, 1, 768, 0, 1, 0, 0.0)
>>> s.fragmentation_ratio
0.0
"""

import ctypes
import gc
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from torchtitan.distributed.execution_plan.compiler.native_build import build_unified_pool_so

_POOL_REGION_TO_ID: dict[str, int] = {
    "LowPersistent": 0,
    "HighLongLivedActivation": 1,
    "ScopedDynamicHole": 2,
    "ScopedDynamic": 2,
}


class _CEpStaticOffsetEntry(ctypes.Structure):
    _fields_ = [
        ("offset_bytes", ctypes.c_uint64),
        ("size_bytes", ctypes.c_uint64),
        ("birth_op", ctypes.c_int32),
        ("death_op", ctypes.c_int32),
        ("region", ctypes.c_uint8),
    ]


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
    """Live telemetry snapshot from the process-global single static GPU memory pool."""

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
    static_offset_hits: int = 0


def _configure_pool_lib(lib: ctypes.CDLL) -> None:
    lib.ep_pool_configure_default_fraction.argtypes = [ctypes.c_double]
    lib.ep_pool_configure_default_fraction.restype = None
    lib.ep_pool_init.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
    lib.ep_pool_init.restype = ctypes.c_int
    lib.ep_pool_bind_static_plan.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(_CEpStaticOffsetEntry),
        ctypes.c_size_t,
    ]
    lib.ep_pool_bind_static_plan.restype = ctypes.c_int
    lib.ep_pool_clear_static_plan.argtypes = [ctypes.c_int]
    lib.ep_pool_clear_static_plan.restype = None
    lib.ep_pool_static_offset_hits.argtypes = [ctypes.c_int]
    lib.ep_pool_static_offset_hits.restype = ctypes.c_uint64
    lib.ep_pool_register_stream.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.ep_pool_register_stream.restype = None
    lib.ep_pool_enter_scope.argtypes = [ctypes.c_int32]
    lib.ep_pool_enter_scope.restype = None
    lib.ep_pool_exit_scope.argtypes = [ctypes.c_int32, ctypes.c_void_p]
    lib.ep_pool_exit_scope.restype = None
    lib.ep_pool_mark_escaped.argtypes = [ctypes.c_void_p]
    lib.ep_pool_mark_escaped.restype = None
    lib.ep_pool_reclaim_ready.argtypes = []
    lib.ep_pool_reclaim_ready.restype = None
    lib.ep_pool_reset_peak_stats.argtypes = [ctypes.c_int]
    lib.ep_pool_reset_peak_stats.restype = None
    lib.ep_pool_get_stats.argtypes = [ctypes.c_int, ctypes.POINTER(_CEpPoolStats)]
    lib.ep_pool_get_stats.restype = ctypes.c_int
    lib.ep_pool_destroy.argtypes = [ctypes.c_int]
    lib.ep_pool_destroy.restype = None


_GLOBAL_POOL_INSTALLED: bool = False
_GLOBAL_POOL_SO_PATH: Path | None = None
_GLOBAL_POOL_LIB: ctypes.CDLL | None = None
_GLOBAL_PLUGGABLE_ALLOCATOR: torch.cuda.memory.CUDAPluggableAllocator | None = None


def is_global_unified_pool_installed() -> bool:
    """Return True if the process-global single static GPU pool is installed."""
    return _GLOBAL_POOL_INSTALLED


def register_unified_pool_stream(
    device: int | torch.device,
    stream: torch.cuda.Stream | None,
) -> None:
    """Register an auxiliary CUDA stream (e.g. D2H/H2D/P2P) with the unified pool's fence tracker.

    Because PyTorch's `CUDAPluggableAllocator` ABI does not forward `Tensor.record_stream`
    callbacks, any stream that reads tensors allocated on another stream without itself
    calling `ep_unified_malloc` must be registered so freed extents are fenced against it.
    """
    if not _GLOBAL_POOL_INSTALLED or _GLOBAL_POOL_LIB is None or stream is None:
        return
    _GLOBAL_POOL_LIB.ep_pool_register_stream(
        ctypes.c_int(_resolve_device_index(device)),
        ctypes.c_void_p(int(stream.cuda_stream)),
    )


def _resolve_device_index(device: int | torch.device) -> int:
    idx = device.index if isinstance(device, torch.device) else int(device)
    return torch.cuda.current_device() if idx is None else int(idx)


def reset_peak_memory_stats(device: int | torch.device) -> None:
    """Reset peak allocated bytes on `device` (supports both global static pool and default allocator)."""
    if _GLOBAL_POOL_INSTALLED and _GLOBAL_POOL_LIB is not None:
        _GLOBAL_POOL_LIB.ep_pool_reset_peak_stats(ctypes.c_int(_resolve_device_index(device)))
        return
    torch.cuda.reset_peak_memory_stats(device)


def allocated_memory_bytes(device: int | torch.device) -> int:
    """Return current live allocated bytes on `device`."""
    if _GLOBAL_POOL_INSTALLED and _GLOBAL_POOL_LIB is not None:
        raw = _CEpPoolStats()
        rc = _GLOBAL_POOL_LIB.ep_pool_get_stats(
            ctypes.c_int(_resolve_device_index(device)),
            ctypes.byref(raw),
        )
        return int(raw.active_bytes) if rc == 0 else 0
    return int(torch.cuda.memory_allocated(device))


def peak_memory_bytes(device: int | torch.device) -> int:
    """Return peak live allocated bytes on `device` since the last reset."""
    if _GLOBAL_POOL_INSTALLED and _GLOBAL_POOL_LIB is not None:
        raw = _CEpPoolStats()
        rc = _GLOBAL_POOL_LIB.ep_pool_get_stats(
            ctypes.c_int(_resolve_device_index(device)),
            ctypes.byref(raw),
        )
        return int(raw.peak_active_bytes) if rc == 0 else 0
    return int(torch.cuda.max_memory_allocated(device))


def unified_pool_slab_bytes(device: int | torch.device) -> int:
    """Return total pre-allocated single-slab capacity in bytes on `device`, or 0 if inactive."""
    if _GLOBAL_POOL_INSTALLED and _GLOBAL_POOL_LIB is not None:
        raw = _CEpPoolStats()
        rc = _GLOBAL_POOL_LIB.ep_pool_get_stats(
            ctypes.c_int(_resolve_device_index(device)),
            ctypes.byref(raw),
        )
        return int(raw.slab_bytes) if rc == 0 else 0
    return 0


def install_global_unified_pool(
    *,
    hbm_fraction: float = 0.90,
    cache_dir: str | Path = ".execution_plan_artifacts",
    cxx_compiler: str = "g++",
) -> Path:
    """Install the process-global single static GPU slab allocator before first CUDA allocation.

    Idempotent once installed. Raises ``RuntimeError`` loudly if PyTorch's default
    CUDA caching allocator was already initialized by earlier CUDA allocations.
    """
    global _GLOBAL_POOL_INSTALLED, _GLOBAL_POOL_SO_PATH, _GLOBAL_POOL_LIB, _GLOBAL_PLUGGABLE_ALLOCATOR
    if not (0.10 <= float(hbm_fraction) <= 0.95):
        raise ValueError(f"hbm_fraction must be in [0.10, 0.95], got {hbm_fraction}.")

    if _GLOBAL_POOL_INSTALLED:
        assert _GLOBAL_POOL_SO_PATH is not None and _GLOBAL_POOL_LIB is not None
        _GLOBAL_POOL_LIB.ep_pool_configure_default_fraction(
            ctypes.c_double(float(hbm_fraction))
        )
        return _GLOBAL_POOL_SO_PATH

    preloaded_raw = os.environ.get("EP_UNIFIED_POOL_PRELOADED_SO")
    if preloaded_raw and Path(preloaded_raw).is_file():
        so_path = Path(preloaded_raw)
    else:
        so_path = build_unified_pool_so(cache_dir=cache_dir, cxx_compiler=cxx_compiler)
    lib = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
    _configure_pool_lib(lib)
    lib.ep_pool_configure_default_fraction(ctypes.c_double(float(hbm_fraction)))

    pluggable = torch.cuda.memory.CUDAPluggableAllocator(
        str(so_path),
        "ep_unified_malloc",
        "ep_unified_free",
    )
    torch.cuda.memory.change_current_allocator(pluggable)

    _GLOBAL_POOL_SO_PATH = so_path
    _GLOBAL_POOL_LIB = lib
    _GLOBAL_PLUGGABLE_ALLOCATOR = pluggable
    _GLOBAL_POOL_INSTALLED = True
    return so_path


def auto_install_unified_pool_if_ready(
    *,
    hbm_fraction: float = 0.90,
    cache_dir: str | Path | None = None,
    cxx_compiler: str = "g++",
) -> bool:
    """Install the global static pool transparently when CUDA is ready and uninitialized.

    Returns ``True`` when the global unified pool is active after this call, or ``False``
    when disabled via ``EP_DISABLE_AUTO_POOL=1``, CUDA is unavailable, or PyTorch's
    default CUDA allocator was already initialized.
    """
    if _GLOBAL_POOL_INSTALLED:
        return True
    if os.environ.get("EP_DISABLE_AUTO_POOL") == "1":
        return False
    if not torch.cuda.is_available() or torch.cuda.is_initialized():
        return False
    resolved_cache = (
        cache_dir
        if cache_dir is not None
        else Path(
            os.environ.get(
                "EP_ARTIFACT_CACHE_DIR",
                str(Path(tempfile.gettempdir()) / "torchtitan_ep_artifacts"),
            )
        )
    )
    install_global_unified_pool(
        hbm_fraction=hbm_fraction,
        cache_dir=resolved_cache,
        cxx_compiler=cxx_compiler,
    )
    return True


class UnifiedMemoryPool:
    """Per-device controller bound to the process-global single static GPU memory pool."""

    def __init__(
        self,
        *,
        device: int | torch.device,
        slab_bytes: int | None = None,
        planned_reserve_bytes: int = 0,
        hbm_fraction: float = 0.90,
        cache_dir: str | Path = ".execution_plan_artifacts",
        cxx_compiler: str = "g++",
    ) -> None:
        self.device_index = device.index if isinstance(device, torch.device) else int(device)
        if self.device_index is None:
            self.device_index = torch.cuda.current_device()
        self.planned_reserve_bytes = int(planned_reserve_bytes)

        if not _GLOBAL_POOL_INSTALLED:
            install_global_unified_pool(
                hbm_fraction=hbm_fraction,
                cache_dir=cache_dir,
                cxx_compiler=cxx_compiler,
            )

        assert _GLOBAL_POOL_SO_PATH is not None and _GLOBAL_POOL_LIB is not None
        self.so_path: Path = _GLOBAL_POOL_SO_PATH
        self._lib: ctypes.CDLL = _GLOBAL_POOL_LIB

        if slab_bytes is not None:
            if slab_bytes <= 0:
                raise ValueError(f"slab_bytes must be > 0, got {slab_bytes}.")
            rc = self._lib.ep_pool_init(
                ctypes.c_size_t(int(slab_bytes)),
                ctypes.c_size_t(self.planned_reserve_bytes),
                ctypes.c_int(self.device_index),
            )
            if rc != 0:
                raise RuntimeError(
                    f"ep_pool_init(slab_bytes={slab_bytes}, device={self.device_index}) "
                    f"failed with error code {rc}."
                )

    @classmethod
    def for_device(
        cls,
        *,
        device: torch.device,
        planned_reserve_bytes: int = 0,
        hbm_fraction: float = 0.90,
        cache_dir: str | Path = ".execution_plan_artifacts",
        cxx_compiler: str = "g++",
    ) -> "UnifiedMemoryPool | None":
        """Attach to the active process-global static pool, auto-installing when possible.

        Returns ``None`` only when PyTorch's default CUDA allocator was already
        initialized by external code prior to entering ExecutionPlan (avoiding any
        dual-pool HBM split).
        """
        if device.type != "cuda":
            return None
        if not _GLOBAL_POOL_INSTALLED:
            if torch.cuda.is_initialized():
                return None
            install_global_unified_pool(
                hbm_fraction=hbm_fraction,
                cache_dir=cache_dir,
                cxx_compiler=cxx_compiler,
            )
        return cls(
            device=device,
            slab_bytes=None,
            planned_reserve_bytes=planned_reserve_bytes,
            hbm_fraction=hbm_fraction,
            cache_dir=cache_dir,
            cxx_compiler=cxx_compiler,
        )

    @contextmanager
    def scoped_step(self) -> Iterator[None]:
        """Keep in-step transient allocations in the unified pool scope with zero Python hooks.

        Unlike ``scoped_autograd_hooks()``, avoids PyTorch's Python ``saved_tensors_hooks``
        callback overhead on every autograd-saved tensor as well as Dynamo recompilations and
        unvisited-subgraph retention inside C++ ``saved_tensors_hooks``.
        """
        self.enter_scope(0)
        try:
            yield
        finally:
            self.exit_scope(0)

    @contextmanager
    def scoped_autograd_hooks(self) -> Iterator[None]:
        """Opt-in diagnostic scope tracking autograd-saved escape bytes via saved_tensors_hooks."""

        @torch.compiler.disable
        def _pack(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.is_cuda and tensor.device.index == self.device_index:
                ptr = tensor.data_ptr()
                if ptr != 0:
                    self._lib.ep_pool_mark_escaped(ctypes.c_void_p(ptr))
            return tensor

        @torch.compiler.disable
        def _unpack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        self.enter_scope(0)
        try:
            with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
                yield
        finally:
            self.exit_scope(0)

    def bind_static_offsets(
        self,
        offsets: list[dict[str, Any]],
        *,
        rank: int | None = None,
    ) -> int:
        """Bind Rust's compile-time ``memory_offsets`` table into this device's static slab.

        Entries are filtered by ``rank`` (defaulting to ``self.device_index``) so multi-node
        ranks (e.g. rank 8 on local GPU 0) bind their exact compiled offset table onto their
        local CUDA device. Returns the number of bound static offset entries.
        """
        target_rank = self.device_index if rank is None else int(rank)
        entries: list[_CEpStaticOffsetEntry] = []
        for item in offsets:
            dev_raw = item.get("device")
            if dev_raw is not None and int(dev_raw) != target_rank:
                continue
            size_bytes = int(item.get("size_bytes", 0))
            if size_bytes <= 0:
                continue
            region_raw = item.get("region", 0)
            if isinstance(region_raw, str):
                region_id = _POOL_REGION_TO_ID.get(region_raw, 2)
            else:
                region_id = int(region_raw)
            entries.append(
                _CEpStaticOffsetEntry(
                    offset_bytes=int(item["offset_bytes"]),
                    size_bytes=size_bytes,
                    birth_op=int(item.get("birth_op", -1)),
                    death_op=int(item.get("death_op", -1)),
                    region=region_id,
                )
            )
        count = len(entries)
        if count == 0:
            self._lib.ep_pool_clear_static_plan(ctypes.c_int(self.device_index))
            return 0
        c_arr = (_CEpStaticOffsetEntry * count)(*entries)
        rc = self._lib.ep_pool_bind_static_plan(
            ctypes.c_int(self.device_index),
            c_arr,
            ctypes.c_size_t(count),
        )
        if rc != 0:
            raise RuntimeError(
                f"ep_pool_bind_static_plan(device={self.device_index}, count={count}) "
                f"failed with rc={rc}."
            )
        return count

    def clear_static_offsets(self) -> None:
        """Clear any compile-time static offset table bound on this device."""
        self._lib.ep_pool_clear_static_plan(ctypes.c_int(self.device_index))

    def enter_scope(self, op_id: int) -> None:
        """Notify the allocator that execution unit `op_id` has entered its transient scope."""
        self._lib.ep_pool_enter_scope(ctypes.c_int32(int(op_id)))

    def exit_scope(self, op_id: int, stream: torch.cuda.Stream | None = None) -> None:
        """Notify the allocator that execution unit `op_id` exited its transient scope."""
        stream_ptr = int(stream.cuda_stream) if stream is not None else 0
        self._lib.ep_pool_exit_scope(ctypes.c_int32(int(op_id)), ctypes.c_void_p(stream_ptr))

    def reclaim_ready(self) -> None:
        """Poll deferred CUDA events and coalesce completed cross-stream frees."""
        self._lib.ep_pool_reclaim_ready()

    def stats(self) -> UnifiedPoolStats:
        """Read exact live slab occupancy, static-offset hits, and fragmentation telemetry."""
        raw = _CEpPoolStats()
        rc = self._lib.ep_pool_get_stats(ctypes.c_int(self.device_index), ctypes.byref(raw))
        hits = int(self._lib.ep_pool_static_offset_hits(ctypes.c_int(self.device_index)))
        if rc == -3:
            # Slab has not yet served its first allocation on this device.
            return UnifiedPoolStats(
                0, self.planned_reserve_bytes, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, hits
            )
        if rc != 0:
            raise RuntimeError(
                f"ep_pool_get_stats(device={self.device_index}) failed with rc={rc}."
            )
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
            static_offset_hits=hits,
        )

    def close(self) -> None:
        """Synchronize deferred frees, clear bound static offsets, and release unused slab."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device_index)
        self._lib.ep_pool_clear_static_plan(ctypes.c_int(self.device_index))
        self._lib.ep_pool_reclaim_ready()
        self._lib.ep_pool_destroy(ctypes.c_int(self.device_index))
