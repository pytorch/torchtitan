# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import ctypes
import logging
import mmap
import os
import platform
import sys
import weakref
from contextlib import AbstractContextManager, nullcontext
from functools import cache

import torch
import torch.numa

logger = logging.getLogger(__name__)

_MPOL_BIND = 2
# mbind(2) syscall numbers; glibc has no wrapper.
_NR_MBIND = {"x86_64": 237, "aarch64": 235}
# Bits in an mbind nodemask. The kernel accepts bits past its own node count
# if they are zero.
_NODEMASK_BITS = 1024
_MAP_FAILED = ctypes.c_void_p(-1).value
# Keep 1 GiB of headroom on the local node before forcing MPOL_BIND so
# genuinely oversized allocations spill instead of invoking the OOM killer.
_MIN_LOCAL_HEADROOM_BYTES = 1 << 30
# PCI vendor IDs (NVIDIA, AMD) and class prefixes (VGA, 3D GPU, accelerator)
# used to count physical GPUs per NUMA node while ignoring BMC VGA controllers.
_GPU_PCI_VENDORS = frozenset({"0x10de", "0x1002"})
_GPU_PCI_CLASS_PREFIXES = ("0x0300", "0x0302", "0x1200")


_WARNED_REASONS: set[str] = set()


def _warn_once(reason: str, msg: str, *args: object) -> None:
    if reason not in _WARNED_REASONS:
        _WARNED_REASONS.add(reason)
        logger.warning(msg, *args)


def _os_error(call: str) -> OSError:
    err = ctypes.get_errno()
    return OSError(err, f"{call} failed: {os.strerror(err)}")


class _NumaNodeHostAllocator:
    """Pinned host memory on one NUMA node, whichever thread allocates it.

    Each block is a private anonymous mapping, absent from forked children,
    bound to the node with ``mbind(MPOL_BIND)`` before ``cudaHostRegister``
    faults its pages in, so the kernel reclaims memory on the node (e.g. clean
    page cache) instead of using another node. ``alloc`` and ``free`` are the
    callbacks of ``torch.cuda.HostMemPool.from_py_allocator``.
    """

    def __init__(self, numa_node: int) -> None:
        self.numa_node = numa_node
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.mmap.restype = ctypes.c_void_p
        self._libc.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
        self._libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self._nodemask = (ctypes.c_ulong * (_NODEMASK_BITS // 64))()
        self._nodemask[numa_node // 64] = 1 << (numa_node % 64)

    def _map(self, length: int) -> int:
        ptr = self._libc.mmap(
            None,
            length,
            mmap.PROT_READ | mmap.PROT_WRITE,
            mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            -1,
            0,
        )
        if ptr == _MAP_FAILED:
            raise _os_error("mmap")
        try:
            # Fork would otherwise copy the pinned pages into the child.
            if self._libc.madvise(ptr, length, mmap.MADV_DONTFORK):
                raise _os_error("madvise")
            if self._libc.syscall(
                ctypes.c_long(_NR_MBIND[platform.machine()]),
                ctypes.c_void_p(ptr),
                ctypes.c_ulong(length),
                ctypes.c_int(_MPOL_BIND),
                self._nodemask,
                ctypes.c_ulong(_NODEMASK_BITS + 1),
                ctypes.c_uint(0),  # flags
            ):
                raise _os_error("mbind")
        except BaseException:
            self._libc.munmap(ptr, length)
            raise
        return ptr

    def check(self) -> None:
        """Raise ``OSError`` if this process may not bind memory to the node."""
        self._libc.munmap(self._map(mmap.PAGESIZE), mmap.PAGESIZE)

    def alloc(self, size: int) -> int:
        length = -(-size // mmap.PAGESIZE) * mmap.PAGESIZE
        ptr = self._map(length)
        # Faults the pages in, on the node. 1 is cudaHostRegisterPortable.
        err = int(torch.cuda.cudart().cudaHostRegister(ptr, length, 1))
        if err != 0:
            self._libc.munmap(ptr, length)
            raise RuntimeError(f"cudaHostRegister failed with cudaError {err}")
        return ptr

    def free(self, ptr: int, size: int) -> None:
        torch.cuda.cudart().cudaHostUnregister(ptr)
        self._libc.munmap(ptr, -(-size // mmap.PAGESIZE) * mmap.PAGESIZE)


@cache
def _numa_node_host_allocator(numa_node: int) -> _NumaNodeHostAllocator:
    return _NumaNodeHostAllocator(numa_node)


def _physical_gpus_on_numa_node(
    numa_node: int, pci_devices_dir: str = "/sys/bus/pci/devices"
) -> int:
    """Count NVIDIA/AMD PCI accelerators physically attached to ``numa_node``.

    Reads PCI sysfs directly so co-located processes with partitioned
    ``CUDA_VISIBLE_DEVICES`` masks still see every GPU sharing ``numa_node``.
    """
    count = 0
    try:
        entries = os.listdir(pci_devices_dir)
    except OSError:
        return 0

    for entry in entries:
        dev_dir = os.path.join(pci_devices_dir, entry)
        try:
            with open(os.path.join(dev_dir, "vendor")) as f:
                vendor = f.read().strip().lower()
            if vendor not in _GPU_PCI_VENDORS:
                continue

            with open(os.path.join(dev_dir, "class")) as f:
                pci_class = f.read().strip().lower()
            if not pci_class.startswith(_GPU_PCI_CLASS_PREFIXES):
                continue

            with open(os.path.join(dev_dir, "numa_node")) as f:
                dev_node = int(f.read().strip())
        except (OSError, ValueError):
            continue

        if max(dev_node, 0) == numa_node:
            count += 1

    return count


@cache
def _cached_numa_topology(device_index: int) -> tuple[int, int] | None:
    """Return ``(numa_node, devices_on_node)`` for ``device_index``, or ``None``
    if pinned memory cannot be bound to its NUMA node."""
    try:
        numa_node = torch.numa.get_numa_node(device_index)
        visible_on_node = sum(
            torch.numa.get_numa_node(i) == numa_node
            for i in range(torch.accelerator.device_count())
        )
        physical_on_node = _physical_gpus_on_numa_node(numa_node)
        if physical_on_node < visible_on_node:
            _warn_once(
                f"pci_count:{numa_node}",
                "Skipping MPOL_BIND on NUMA node %d: PCI sysfs counted %d "
                "accelerators, fewer than %d visible devices.",
                numa_node,
                physical_on_node,
                visible_on_node,
            )
            return None

        # Raises e.g. EPERM under Docker's default seccomp profile without
        # CAP_SYS_NICE.
        _numa_node_host_allocator(numa_node).check()
        return numa_node, max(1, physical_on_node)
    except (OSError, RuntimeError) as exc:
        _warn_once(
            f"topology:{device_index}",
            "Skipping MPOL_BIND: failed to resolve local NUMA node (%s).",
            exc,
        )
        return None


def _local_reclaimable_bytes(
    numa_node: int, meminfo_path: str | None = None
) -> int | None:
    """Return free plus clean reclaimable page-cache bytes on ``numa_node``."""
    path = meminfo_path or f"/sys/devices/system/node/node{numa_node}/meminfo"
    try:
        with open(path) as f:
            lines = f.readlines()
    except OSError as exc:
        logger.warning("Cannot read NUMA meminfo %s: %s", path, exc)
        return None
    fields_kb: dict[str, int] = {}
    for line in lines:
        parts = line.split()
        # Format: "Node 0 MemFree: 123456 kB"
        if len(parts) >= 4 and parts[3].isdigit():
            fields_kb[parts[2].rstrip(":")] = int(parts[3])
    if "MemFree" not in fields_kb:
        logger.warning("NUMA meminfo %s missing MemFree field", path)
        return None
    clean_file_kb = max(
        fields_kb.get("FilePages", 0)
        - fields_kb.get("Unevictable", 0)
        - fields_kb.get("Dirty", 0)
        - fields_kb.get("Writeback", 0)
        - fields_kb.get("Shmem", 0),
        0,
    )
    return (fields_kb["MemFree"] + clean_file_kb) * 1024


def _local_numa_node(nbytes: int, device_index: int | None) -> int | None:
    """Return the accelerator's NUMA node if ``nbytes`` should be bound to it.

    CPU affinity alone (``maybe_apply_numa_binding``) is not enough under
    Linux's default ``vm.zone_reclaim_mode = 0``: after checkpoint reads fill
    the local node with file page cache, ``MPOL_DEFAULT`` and ``MPOL_PREFERRED``
    spill new pinned buffers onto a remote NUMA node instead of reclaiming
    clean local page cache. ``MPOL_BIND`` forces local page-cache reclaim.

    Multi-rank OOM guard: ``nbytes`` is multiplied by the number of physical
    accelerators attached to the local NUMA node (read from PCI sysfs so
    co-located roles with partitioned ``CUDA_VISIBLE_DEVICES`` masks are all
    counted), plus 1 GiB headroom, assuming no rank on the node exceeds
    ``nbytes`` simultaneously. If local free plus clean file cache is smaller,
    this returns ``None`` with a warning so oversized allocations spill instead
    of invoking the OOM killer. Also ``None`` outside Linux on x86_64 and
    aarch64, on non-CUDA hosts, or when memory cannot be bound (with a warning).
    """
    if (
        sys.platform != "linux"
        or platform.machine() not in _NR_MBIND
        or not torch.accelerator.is_available()
    ):
        return None
    acc = torch.accelerator.current_accelerator()
    if acc is None or acc.type != "cuda":
        return None

    idx = (
        torch.accelerator.current_device_index()
        if device_index is None
        else device_index
    )
    topo = _cached_numa_topology(idx)
    if topo is None:
        return None
    numa_node, devices_on_node = topo

    reclaimable = _local_reclaimable_bytes(numa_node)
    required = nbytes * devices_on_node + _MIN_LOCAL_HEADROOM_BYTES
    if reclaimable is None or reclaimable < required:
        _warn_once(
            f"oom_guard:{numa_node}",
            "Skipping MPOL_BIND on NUMA node %d for %.2f GiB x %d local devices "
            "(available free + reclaimable file cache: %s).",
            numa_node,
            nbytes / (1 << 30),
            devices_on_node,
            "unknown" if reclaimable is None else f"{reclaimable / (1 << 30):.2f} GiB",
        )
        return None
    return numa_node


@cache
def _numa_host_mem_pool(numa_node: int) -> torch.cuda.HostMemPool:
    allocator = _numa_node_host_allocator(numa_node)
    return torch.cuda.HostMemPool.from_py_allocator(allocator.alloc, allocator.free)


def local_numa_pinned_memory(
    nbytes: int, device_index: int | None = None
) -> AbstractContextManager[object]:
    """Allocate ``pin_memory=True`` tensors on the accelerator's local NUMA node,
    from a ``torch.cuda.HostMemPool`` of ``_NumaNodeHostAllocator`` blocks,
    subject to the guard of ``_local_numa_node``.

    Every multi-GiB ``pin_memory=True`` allocation should use this so pages
    stay local even after large checkpoint reads. The pools live as long as
    the process; their freed blocks stay cached for reuse.
    """
    numa_node = _local_numa_node(nbytes, device_index)
    if numa_node is None:
        return nullcontext()
    return torch.cuda.use_mem_pool(_numa_host_mem_pool(numa_node))


def local_numa_pinned_buffer(
    nbytes: int, device_index: int | None = None
) -> torch.Tensor | None:
    """Return a pinned ``uint8`` CPU tensor of exactly ``nbytes`` on the
    accelerator's local NUMA node, or ``None`` if the guard of
    ``_local_numa_node`` skips binding."""
    numa_node = _local_numa_node(nbytes, device_index)
    if numa_node is None:
        return None
    allocator = _numa_node_host_allocator(numa_node)
    ptr = allocator.alloc(nbytes)
    memory = (ctypes.c_uint8 * nbytes).from_address(ptr)
    buffer = torch.frombuffer(memory, dtype=torch.uint8)
    # On the storage, not the tensor: views of the buffer can outlive it.
    weakref.finalize(buffer.untyped_storage(), allocator.free, ptr, nbytes)
    return buffer


def maybe_apply_numa_binding(device_index: int, device_type: str) -> None:
    """Bind this process's CPU affinity to the NUMA node local to its CUDA device.

    Call this before spawning host threads or allocating pinned CPU memory; for
    multi-GiB pinned allocations, also use ``local_numa_pinned_memory`` (or
    ``local_numa_pinned_buffer``) so clean local page cache does not force
    remote NUMA placement under ``vm.zone_reclaim_mode = 0``. Non-CUDA devices
    are a no-op.
    """
    if device_type != "cuda":
        return

    # TODO: switch to a public torch.numa entry point once one exists; this
    # is the private function torchrun --numa-binding uses.
    from torch.numa.binding import (
        _maybe_apply_numa_binding_to_current_process,
        AffinityMode,
        NumaOptions,
    )

    _maybe_apply_numa_binding_to_current_process(
        device_index=device_index,
        numa_options=NumaOptions(
            affinity_mode=AffinityMode.NODE,
            should_fall_back_if_binding_fails=True,
        ),
    )
    # NODE mode intersects the node's CPUs with the current affinity, so it
    # never widens a narrower launcher binding; on failure (e.g. the launcher
    # bound to another node) torch.numa warns and leaves the affinity as is.
    cpus = os.sched_getaffinity(0)
    logger.info(
        "CPU affinity for GPU %d: %d CPUs in %d-%d",
        device_index,
        len(cpus),
        min(cpus),
        max(cpus),
    )
