# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import ctypes
import logging
import os
import platform
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_MPOL_DEFAULT = 0
_MPOL_BIND = 2
# Syscall numbers of (get_mempolicy, set_mempolicy), which glibc does not wrap.
_MEMPOLICY_SYSCALLS = {"x86_64": (239, 238), "aarch64": (236, 237)}


def maybe_apply_numa_binding(device_index: int, device_type: str) -> None:
    """Bind this process's CPUs and host memory to the NUMA node of its CUDA device.

    Call it once per process, before the process starts threads or allocates host memory:
    the memory policy covers the calling thread and the threads started from it later.
    Non-CUDA devices are a no-op.

    Example: GPU 0 is on node 0, which checkpoint reads filled with page cache.
        only CPUs bound:   a new pinned buffer spills to node 1; its GPU copies cross sockets
        memory bound too:  Linux drops clean page cache on node 0; the buffer stays local

    The process can then use only that node's memory: if it needs more, it runs out of memory
    instead of spilling. To let it spill, launch it under ``numactl --membind=all``: a memory
    policy that is already set is kept.
    """
    if device_type != "cuda":
        return

    # TODO(https://github.com/pytorch/pytorch/issues/210604): switch to a public torch.numa
    # entry point that also binds memory; this private function, which torchrun
    # --numa-binding uses, binds only CPUs.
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

    properties = torch.cuda.get_device_properties(device_index)
    pci_address = (
        f"{properties.pci_domain_id:04x}:{properties.pci_bus_id:02x}"
        f":{properties.pci_device_id:02x}.0"
    )
    numa_node_path = Path(f"/sys/bus/pci/devices/{pci_address}/numa_node")
    numa_node = int(numa_node_path.read_text()) if numa_node_path.exists() else -1
    # Bind only to a node with CPUs. Some VMs report -1 for every GPU, and on Grace a node
    # without CPUs is GPU memory.
    cpulist_path = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
    if not cpulist_path.exists() or not cpulist_path.read_text().strip():
        logger.info(
            "Host memory for GPU %d is not bound: its NUMA node is %d, not a node with CPUs",
            device_index,
            numa_node,
        )
        return

    _bind_memory_to_numa_node(numa_node)


def _bind_memory_to_numa_node(numa_node: int) -> None:
    """Allocate this thread's pages, and those of threads it starts later, on ``numa_node`` only.

    default policy                                 -> bound to ``numa_node``
    policy already set (e.g. by ``numactl``)       -> kept
    syscall denied (e.g. Docker without SYS_NICE)  -> not bound, with a warning
    """
    syscalls = _MEMPOLICY_SYSCALLS.get(platform.machine())
    if syscalls is None:
        logger.warning(
            "Host memory is not bound to NUMA node %d: unsupported architecture %s",
            numa_node,
            platform.machine(),
        )
        return
    get_mempolicy, set_mempolicy = syscalls
    libc = ctypes.CDLL(None, use_errno=True)

    policy = ctypes.c_int(_MPOL_DEFAULT)
    failed = libc.syscall(
        ctypes.c_long(get_mempolicy),
        ctypes.byref(policy),
        None,
        ctypes.c_ulong(0),
        None,
        ctypes.c_ulong(0),
    )
    if failed:
        # Without the current policy, a bind could replace the one the launcher set.
        logger.warning(
            "Host memory is not bound to NUMA node %d: can't read the current memory policy: %s",
            numa_node,
            os.strerror(ctypes.get_errno()),
        )
        return
    if policy.value != _MPOL_DEFAULT:
        logger.info(
            "Keeping the NUMA memory policy that is already set (mode %d)", policy.value
        )
        return

    # One word covers nodes 0-63. The kernel reads one bit less than the size it is given.
    nodemask = ctypes.c_ulong(1 << numa_node)
    failed = libc.syscall(
        ctypes.c_long(set_mempolicy),
        ctypes.c_int(_MPOL_BIND),
        ctypes.byref(nodemask),
        ctypes.c_ulong(65),
    )
    if failed:
        logger.warning(
            "Host memory is not bound to NUMA node %d, so pinned buffers may land on "
            "another node: %s",
            numa_node,
            os.strerror(ctypes.get_errno()),
        )
        return
    logger.info("Host memory bound to NUMA node %d", numa_node)
