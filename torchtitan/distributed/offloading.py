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

import torch

logger = logging.getLogger(__name__)

_MPOL_DEFAULT = 0
_MPOL_BIND = 2
# Linux ABI syscall numbers for (get_mempolicy, set_mempolicy).
_MEMPOLICY_SYSCALLS: dict[str, tuple[int, int]] = {
    "x86_64": (239, 238),
    "aarch64": (236, 237),
}
# Keep 1 GiB of headroom on the local node before forcing MPOL_BIND so
# genuinely oversized allocations spill instead of invoking the OOM killer.
_MIN_LOCAL_HEADROOM_BYTES = 1 << 30
_LIBC: ctypes.CDLL | None = None


def _get_libc() -> ctypes.CDLL:
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
    return _LIBC


def _local_reclaimable_bytes(numa_node: int) -> int | None:
    """Return free plus clean reclaimable page-cache bytes on ``numa_node``."""
    path = f"/sys/devices/system/node/node{numa_node}/meminfo"
    try:
        with open(path) as f:
            lines = f.readlines()
    except OSError:
        return None
    fields_kb: dict[str, int] = {}
    for line in lines:
        parts = line.split()
        # Format: "Node 0 MemFree: 123456 kB"
        if len(parts) >= 4 and parts[3].isdigit():
            fields_kb[parts[2].rstrip(":")] = int(parts[3])
    if "MemFree" not in fields_kb:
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


def _set_mempolicy(
    libc: ctypes.CDLL,
    syscall_nr: int,
    mode: int,
    mask: ctypes.Array[ctypes.c_ulong] | None,
    maxnode: int,
) -> int:
    if mask is None:
        return int(
            libc.syscall(
                ctypes.c_long(syscall_nr),
                ctypes.c_int(mode),
                ctypes.c_void_p(0),
                ctypes.c_ulong(0),
            )
        )
    return int(
        libc.syscall(
            ctypes.c_long(syscall_nr),
            ctypes.c_int(mode),
            ctypes.byref(mask),
            ctypes.c_ulong(maxnode),
        )
    )


@contextmanager
def local_numa_memory_policy(
    device_index: int | None = None,
    *,
    nbytes: int = 0,
) -> Iterator[None]:
    """Bind page allocation to the CUDA device's local NUMA node via ``MPOL_BIND``.

    CPU affinity alone (``maybe_apply_numa_binding``) is not enough under
    Linux's default ``vm.zone_reclaim_mode = 0``: after checkpoint reads fill
    the local node with file page cache, ``MPOL_DEFAULT`` and ``MPOL_PREFERRED``
    spill new pinned buffers onto a remote NUMA node instead of reclaiming
    clean local page cache. ``MPOL_BIND`` forces local page-cache reclaim when
    free + clean file-cache memory covers ``nbytes`` plus 1 GiB headroom.

    No-op outside Linux, on non-CUDA/single-node hosts, or when the local node
    lacks reclaimable capacity for ``nbytes``.
    """
    syscalls = (
        _MEMPOLICY_SYSCALLS.get(platform.machine()) if sys.platform == "linux" else None
    )
    if syscalls is None or not torch.cuda.is_available():
        yield
        return

    from torch.numa.binding import (
        _get_numa_node_index_for_device_index,
        _get_systemwide_numa_node_indices,
    )

    try:
        all_nodes = _get_systemwide_numa_node_indices()
        if len(all_nodes) <= 1:
            yield
            return
        idx = torch.cuda.current_device() if device_index is None else device_index
        numa_node = _get_numa_node_index_for_device_index(device_index=idx)
    except (OSError, RuntimeError):
        yield
        return

    reclaimable = _local_reclaimable_bytes(numa_node)
    if (
        nbytes > 0
        and reclaimable is not None
        and reclaimable < nbytes + _MIN_LOCAL_HEADROOM_BYTES
    ):
        logger.warning(
            "Skipping MPOL_BIND on NUMA node %d for %.2f GiB allocation "
            "(only %.2f GiB free + reclaimable file cache).",
            numa_node,
            nbytes / (1 << 30),
            reclaimable / (1 << 30),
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
        yield
        return

    bind_mask = (ctypes.c_ulong * nwords)()
    bind_mask[numa_node // 64] = 1 << (numa_node % 64)
    if _set_mempolicy(libc, set_nr, _MPOL_BIND, bind_mask, maxnode) != 0:
        yield
        return

    try:
        yield
    finally:
        if prev_mode.value == _MPOL_DEFAULT:
            _set_mempolicy(libc, set_nr, _MPOL_DEFAULT, None, 0)
        else:
            _set_mempolicy(libc, set_nr, prev_mode.value, prev_mask, maxnode)


def maybe_apply_numa_binding(device_index: int, device_type: str) -> None:
    """Bind this process to the NUMA node local to its CUDA device.

    Call this before allocating pinned CPU memory so first-touch places the
    allocation on the device-local NUMA node. Non-CUDA devices are a no-op.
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
