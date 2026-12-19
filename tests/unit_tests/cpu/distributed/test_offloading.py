# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import ctypes
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.numa.binding import AffinityMode

from torchtitan.distributed import maybe_apply_numa_binding
from torchtitan.distributed.offloading import (
    _cached_numa_topology,
    _local_reclaimable_bytes,
    _MPOL_BIND,
    _physical_gpus_on_numa_node,
    _WARNED_REASONS,
    local_numa_memory_policy,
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
        patch(
            "torch.numa.binding._get_systemwide_numa_node_indices",
            return_value=[0, 1],
        ),
        patch(
            "torch.numa.binding._get_numa_node_index_for_device_index",
            return_value=0,
        ),
        patch(
            "torch.numa.binding._get_device_indices_for_numa_node",
            return_value=[0, 1],
        ),
        patch(
            "torchtitan.distributed.offloading._physical_gpus_on_numa_node",
            return_value=0,
        ),
    ):
        assert _cached_numa_topology(0) is None

    _cached_numa_topology.cache_clear()


def test_local_numa_memory_policy_binds_restores_and_respects_physical_gpu_guard() -> (
    None
):
    set_calls: list[tuple[int, int]] = []

    def fake_syscall(nr, *args) -> int:
        if nr.value == 237:  # aarch64 set_mempolicy
            mode = args[0].value
            mask = ctypes.cast(args[1], ctypes.POINTER(ctypes.c_ulong)).contents.value
            set_calls.append((mode, mask))
        return 0

    fake_libc = MagicMock()
    fake_libc.syscall.side_effect = fake_syscall
    _cached_numa_topology.cache_clear()
    _WARNED_REASONS.clear()

    with (
        patch("torchtitan.distributed.offloading.sys.platform", "linux"),
        patch(
            "torchtitan.distributed.offloading.platform.machine",
            return_value="aarch64",
        ),
        patch(
            "torchtitan.distributed.offloading.torch.accelerator.is_available",
            return_value=True,
        ),
        patch(
            "torchtitan.distributed.offloading.torch.accelerator.current_accelerator",
            return_value=torch.device("cuda"),
        ),
        patch(
            "torch.numa.binding._get_systemwide_numa_node_indices",
            return_value=[0, 1],
        ),
        patch(
            "torch.numa.binding._get_numa_node_index_for_device_index",
            return_value=1,
        ),
        # Co-located process sees only 2 visible GPUs, while 4 physical GPUs share node 1.
        patch(
            "torch.numa.binding._get_device_indices_for_numa_node",
            return_value=[0, 1],
        ),
        patch(
            "torchtitan.distributed.offloading._physical_gpus_on_numa_node",
            return_value=4,
        ),
        patch(
            "torchtitan.distributed.offloading._local_reclaimable_bytes",
            return_value=100 << 30,
        ),
        patch("torchtitan.distributed.offloading._get_libc", return_value=fake_libc),
    ):
        # 4 physical GPUs x 24 GiB + 1 GiB = 97 GiB <= 100 GiB -> binds node 1, restores 0
        with pytest.raises(RuntimeError, match="boom"):
            with local_numa_memory_policy(24 << 30, device_index=0):
                raise RuntimeError("boom")
        # 4 physical GPUs x 30 GiB + 1 GiB = 121 GiB > 100 GiB -> skips bind even though 2*30 < 100
        with local_numa_memory_policy(30 << 30, device_index=0):
            pass

    _cached_numa_topology.cache_clear()
    assert set_calls == [(_MPOL_BIND, 1 << 1), (0, 0)]
