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
    _local_reclaimable_bytes,
    _MPOL_BIND,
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


def test_local_numa_memory_policy_binds_and_restores_on_exception() -> None:
    set_calls: list[tuple[int, int]] = []

    def fake_syscall(nr, *args) -> int:
        if nr.value == 237:  # aarch64 set_mempolicy
            mode = args[0].value
            mask = ctypes.cast(args[1], ctypes.POINTER(ctypes.c_ulong)).contents.value
            set_calls.append((mode, mask))
        return 0

    fake_libc = MagicMock()
    fake_libc.syscall.side_effect = fake_syscall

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
        patch(
            "torch.numa.binding._get_device_indices_for_numa_node",
            return_value=[2, 3],
        ),
        patch(
            "torchtitan.distributed.offloading._local_reclaimable_bytes",
            return_value=100 << 30,
        ),
        patch("torchtitan.distributed.offloading._get_libc", return_value=fake_libc),
    ):
        # 2 local devices x 24 GiB + 1 GiB = 49 GiB <= 100 GiB -> binds node 1, restores 0
        with pytest.raises(RuntimeError, match="boom"):
            with local_numa_memory_policy(24 << 30, device_index=2):
                raise RuntimeError("boom")
        # 2 local devices x 60 GiB + 1 GiB = 121 GiB > 100 GiB -> skips bind (OOM guard)
        with local_numa_memory_policy(60 << 30, device_index=2):
            pass

    assert set_calls == [(_MPOL_BIND, 1 << 1), (0, 0)]
