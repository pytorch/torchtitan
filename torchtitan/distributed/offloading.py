# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import ctypes
import logging
import os
import platform
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache

import torch

logger = logging.getLogger(__name__)

_MPOL_BIND = 2
# Linux ABI syscall numbers for (get_mempolicy, set_mempolicy).
_MEMPOLICY_SYSCALLS: dict[str, tuple[int, int]] = {
    "x86_64": (239, 238),
    "aarch64": (236, 237),
}
# Keep 1 GiB of headroom on the local node before forcing MPOL_BIND so
# genuinely oversized allocations spill instead of invoking the OOM killer.
_MIN_LOCAL_HEADROOM_BYTES = 1 << 30


@cache
def _get_libc() -> ctypes.CDLL:
    return ctypes.CDLL("libc.so.6", use_errno=True)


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


@contextmanager
def local_numa_memory_policy(
    nbytes: int,
    device_index: int | None = None,
) -> Iterator[None]:
    """Bind page allocation to the accelerator's local NUMA node via ``MPOL_BIND``.

    CPU affinity alone (``maybe_apply_numa_binding``) is not enough under
    Linux's default ``vm.zone_reclaim_mode = 0``: after checkpoint reads fill
    the local node with file page cache, ``MPOL_DEFAULT`` and ``MPOL_PREFERRED``
    spill new pinned buffers onto a remote NUMA node instead of reclaiming
    clean local page cache. ``MPOL_BIND`` forces local page-cache reclaim.

    Multi-rank OOM guard: ``nbytes`` is multiplied by the number of devices on
    the local NUMA node (plus 1 GiB headroom) before checking free plus clean
    file cache, assuming homogeneous per-rank allocations on that node. If
    local reclaimable capacity is smaller, ``MPOL_BIND`` is skipped with a
    warning so oversized allocations spill instead of invoking the OOM killer.

    Every multi-GiB pinned host allocator should wrap its allocation in this
    context manager so pages stay local even after large checkpoint reads.
    No-op outside Linux, on non-CUDA/single-node hosts, or when the OOM guard
    trips.
    """
    syscalls = (
        _MEMPOLICY_SYSCALLS.get(platform.machine()) if sys.platform == "linux" else None
    )
    if syscalls is None or not torch.accelerator.is_available():
        yield
        return
    acc = torch.accelerator.current_accelerator()
    if acc is None or acc.type != "cuda":
        yield
        return

    # TODO: replace private torch.numa.binding helpers and raw Linux mempolicy
    # syscalls once PyTorch exposes a public NUMA memory-binding API in
    # torch.numa (no upstream issue yet).
    from torch.numa.binding import (
        _get_device_indices_for_numa_node,
        _get_numa_node_index_for_device_index,
        _get_systemwide_numa_node_indices,
    )

    try:
        all_nodes = _get_systemwide_numa_node_indices()
        if len(all_nodes) <= 1:
            yield
            return
        idx = (
            torch.accelerator.current_device_index()
            if device_index is None
            else device_index
        )
        numa_node = _get_numa_node_index_for_device_index(device_index=idx)
        devices_on_node = max(
            1, len(_get_device_indices_for_numa_node(numa_node_index=numa_node))
        )
    except (OSError, RuntimeError) as exc:
        logger.warning(
            "Skipping MPOL_BIND: failed to resolve local NUMA node (%s).", exc
        )
        yield
        return

    reclaimable = _local_reclaimable_bytes(numa_node)
    required = nbytes * devices_on_node + _MIN_LOCAL_HEADROOM_BYTES
    if reclaimable is None or reclaimable < required:
        logger.warning(
            "Skipping MPOL_BIND on NUMA node %d for %.2f GiB x %d local devices "
            "(available free + reclaimable file cache: %s).",
            numa_node,
            nbytes / (1 << 30),
            devices_on_node,
            "unknown" if reclaimable is None else f"{reclaimable / (1 << 30):.2f} GiB",
        )
        yield
        return

    get_nr, set_nr = syscalls
    libc = _get_libc()
    max_node_id = max(max(all_nodes), numa_node)
    nwords = (max_node_id // 64) + 1
    maxnode = nwords * 64 + 1
    prev_mode = ctypes.c_int(0)
    prev_mask = (ctypes.c_ulong * nwords)()
    if (
        libc.syscall(
            ctypes.c_long(get_nr),
            ctypes.byref(prev_mode),
            ctypes.byref(prev_mask),
            ctypes.c_ulong(maxnode),
            ctypes.c_void_p(0),
            ctypes.c_ulong(0),
        )
        != 0
    ):
        err = ctypes.get_errno()
        logger.warning(
            "Skipping MPOL_BIND: get_mempolicy failed (errno=%d: %s).",
            err,
            os.strerror(err),
        )
        yield
        return

    bind_mask = (ctypes.c_ulong * nwords)()
    bind_mask[numa_node // 64] = 1 << (numa_node % 64)
    if (
        libc.syscall(
            ctypes.c_long(set_nr),
            ctypes.c_int(_MPOL_BIND),
            ctypes.byref(bind_mask),
            ctypes.c_ulong(maxnode),
        )
        != 0
    ):
        err = ctypes.get_errno()
        logger.warning(
            "Skipping MPOL_BIND on NUMA node %d: set_mempolicy failed (errno=%d: %s).",
            numa_node,
            err,
            os.strerror(err),
        )
        yield
        return

    try:
        yield
    finally:
        if (
            libc.syscall(
                ctypes.c_long(set_nr),
                ctypes.c_int(prev_mode.value),
                ctypes.byref(prev_mask),
                ctypes.c_ulong(maxnode),
            )
            != 0
        ):
            err = ctypes.get_errno()
            raise OSError(
                err,
                f"Failed to restore NUMA memory policy (mode={prev_mode.value}): "
                f"{os.strerror(err)}",
            )


def maybe_apply_numa_binding(device_index: int, device_type: str) -> None:
    """Bind this process's CPU affinity to the NUMA node local to its CUDA device.

    Call this before spawning host threads or allocating pinned CPU memory; for
    multi-GiB pinned allocations, also wrap the allocation in
    ``local_numa_memory_policy`` so clean local page cache does not force remote
    NUMA placement under ``vm.zone_reclaim_mode = 0``. Non-CUDA devices are a no-op.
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
