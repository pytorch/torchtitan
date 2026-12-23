# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import ctypes
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import torch
from torch.numa.binding import AffinityMode

from torchtitan.distributed import maybe_apply_numa_binding
from torchtitan.distributed.offloading import (
    _cached_numa_topology,
    _local_reclaimable_bytes,
    _numa_host_mem_pool,
    _physical_gpus_on_numa_node,
    _WARNED_REASONS,
    local_numa_pinned_buffer,
    local_numa_pinned_memory,
)


def test_numa_binding_skips_non_cuda_devices() -> None:
    with patch(
        "torch.numa.binding._maybe_apply_numa_binding_to_current_process"
    ) as bind:
        maybe_apply_numa_binding(0, "cpu")

    bind.assert_not_called()


def test_numa_binding_uses_cuda_device_node() -> None:
    with patch(
        "torch.numa.binding._maybe_apply_numa_binding_to_current_process"
    ) as bind:
        maybe_apply_numa_binding(3, "cuda")

    assert bind.call_args.kwargs["device_index"] == 3
    numa_options = bind.call_args.kwargs["numa_options"]
    assert numa_options.affinity_mode == AffinityMode.NODE
    assert numa_options.should_fall_back_if_binding_fails


def test_local_reclaimable_bytes_excludes_unreclaimable_file_pages(tmp_path) -> None:
    meminfo = (
        "Node 0 MemTotal:       746304000 kB\n"
        "Node 0 MemFree:         10000000 kB\n"
        "Node 0 Unevictable:       500000 kB\n"
        "Node 0 Dirty:             100000 kB\n"
        "Node 0 Writeback:          50000 kB\n"
        "Node 0 FilePages:       50000000 kB\n"
        "Node 0 Shmem:             350000 kB\n"
    )
    fake_path = tmp_path / "meminfo"
    fake_path.write_text(meminfo)
    reclaimable = _local_reclaimable_bytes(0, meminfo_path=str(fake_path))
    # 10,000,000 + (50,000,000 - 500,000 - 100,000 - 50,000 - 350,000) = 59,000,000 kB
    assert reclaimable == 59_000_000 * 1024


def test_physical_gpus_on_numa_node_counts_all_pci_accelerators(tmp_path) -> None:
    # Node 0: 1 NVIDIA 3D GPU + 1 AMD processing accelerator (counted),
    # plus 1 ASPEED BMC VGA controller + 1 NIC (ignored).
    # Node 1: 1 NVIDIA 3D GPU (counted).
    for name, vendor, pci_class, node in (
        ("0000:01:00.0", "0x10de", "0x030200", "0"),
        ("0000:02:00.0", "0x1002", "0x120000", "0"),
        ("0000:03:00.0", "0x1a03", "0x030000", "0"),
        ("0000:04:00.0", "0x15b3", "0x020000", "0"),
        ("0000:81:00.0", "0x10de", "0x030200", "1"),
    ):
        dev = tmp_path / name
        dev.mkdir()
        (dev / "vendor").write_text(f"{vendor}\n")
        (dev / "class").write_text(f"{pci_class}\n")
        (dev / "numa_node").write_text(f"{node}\n")

    assert _physical_gpus_on_numa_node(0, pci_devices_dir=str(tmp_path)) == 2
    assert _physical_gpus_on_numa_node(1, pci_devices_dir=str(tmp_path)) == 1


def test_cached_numa_topology_skips_when_pci_count_below_visible() -> None:
    _cached_numa_topology.cache_clear()
    _WARNED_REASONS.clear()

    with (
        patch("torch.numa.get_numa_node", return_value=0),
        patch("torch.accelerator.device_count", return_value=2),
        patch(
            "torchtitan.distributed.offloading._physical_gpus_on_numa_node",
            return_value=0,
        ),
    ):
        assert _cached_numa_topology(0) is None

    _cached_numa_topology.cache_clear()


@contextmanager
def _numa_host(allocator: MagicMock):
    """A host with node 1 holding 4 physical GPUs, 2 of them visible, and
    100 GiB free plus reclaimable; ``allocator`` stands in for the node's
    _NumaNodeHostAllocator."""
    _cached_numa_topology.cache_clear()
    _numa_host_mem_pool.cache_clear()
    _WARNED_REASONS.clear()
    with (
        patch("torchtitan.distributed.offloading.sys.platform", "linux"),
        patch(
            "torchtitan.distributed.offloading.platform.machine",
            return_value="aarch64",
        ),
        patch("torch.accelerator.is_available", return_value=True),
        patch(
            "torch.accelerator.current_accelerator",
            return_value=torch.device("cuda"),
        ),
        patch("torch.accelerator.device_count", return_value=2),
        patch("torch.numa.get_numa_node", return_value=1),
        patch(
            "torchtitan.distributed.offloading._physical_gpus_on_numa_node",
            return_value=4,
        ),
        patch(
            "torchtitan.distributed.offloading._local_reclaimable_bytes",
            return_value=100 << 30,
        ),
        patch(
            "torchtitan.distributed.offloading._numa_node_host_allocator",
            return_value=allocator,
        ) as numa_node_host_allocator,
    ):
        yield numa_node_host_allocator
    _cached_numa_topology.cache_clear()
    _numa_host_mem_pool.cache_clear()


def test_local_numa_pinned_memory_uses_node_pool_and_respects_physical_gpu_guard() -> (
    None
):
    allocator = MagicMock()
    with (
        _numa_host(allocator) as numa_node_host_allocator,
        patch("torch.cuda.HostMemPool.from_py_allocator") as from_py_allocator,
        patch("torch.cuda.use_mem_pool") as use_mem_pool,
    ):
        # 4 physical GPUs x 24 GiB + 1 GiB = 97 GiB <= 100 GiB -> node 1's pool
        with local_numa_pinned_memory(24 << 30, device_index=0):
            pass
        with local_numa_pinned_memory(24 << 30, device_index=0):
            pass
        # 4 physical GPUs x 30 GiB + 1 GiB = 121 GiB > 100 GiB -> no pool even though 2*30 < 100
        with local_numa_pinned_memory(30 << 30, device_index=0):
            pass
    assert all(c.args == (1,) for c in numa_node_host_allocator.call_args_list)
    allocator.check.assert_called_once_with()
    from_py_allocator.assert_called_once_with(allocator.alloc, allocator.free)
    assert use_mem_pool.call_count == 2


def test_local_numa_pinned_buffer_is_exact_size_and_freed_with_storage() -> None:
    memory = (ctypes.c_uint8 * 100)()
    allocator = MagicMock()
    allocator.alloc.return_value = ctypes.addressof(memory)
    with _numa_host(allocator):
        buffer = local_numa_pinned_buffer(100, device_index=0)
        assert buffer is not None
        assert buffer.numel() == 100 and buffer.data_ptr() == ctypes.addressof(memory)
        allocator.alloc.assert_called_once_with(100)
        view = buffer[10:]
        del buffer
        allocator.free.assert_not_called()
        del view
        allocator.free.assert_called_once_with(ctypes.addressof(memory), 100)


def test_numa_topology_skips_when_memory_cannot_be_bound() -> None:
    allocator = MagicMock()
    # e.g. EPERM under seccomp without CAP_SYS_NICE
    allocator.check.side_effect = PermissionError(1, "denied")
    with _numa_host(allocator):
        assert _cached_numa_topology(0) is None
        assert local_numa_pinned_buffer(100, device_index=0) is None
    allocator.alloc.assert_not_called()
