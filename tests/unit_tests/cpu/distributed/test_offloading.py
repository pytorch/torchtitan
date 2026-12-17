# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest.mock import MagicMock, patch

import pytest
from torch.numa.binding import AffinityMode

from torchtitan.distributed import local_numa_memory_policy, maybe_apply_numa_binding
from torchtitan.distributed.offloading import (
    _local_reclaimable_bytes,
    _MPOL_BIND,
    _MPOL_DEFAULT,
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
    with patch("builtins.open", side_effect=lambda *_a, **_kw: fake_path.open()):
        reclaimable = _local_reclaimable_bytes(0)
    # 10,000,000 + (50,000,000 - 500,000 - 100,000 - 50,000 - 350,000) = 59,000,000 kB
    assert reclaimable == 59_000_000 * 1024


def test_local_numa_memory_policy_binds_and_restores_on_exception() -> None:
    calls: list[tuple[int, int]] = []

    def fake_set(_libc, _nr, mode, mask, _maxnode) -> int:
        mask_val = 0 if mask is None else int(mask[0])
        calls.append((mode, mask_val))
        return 0

    fake_libc = MagicMock()
    fake_libc.syscall.return_value = 0

    with (
        patch("torchtitan.distributed.offloading.sys.platform", "linux"),
        patch(
            "torchtitan.distributed.offloading.platform.machine", return_value="aarch64"
        ),
        patch(
            "torchtitan.distributed.offloading.torch.cuda.is_available",
            return_value=True,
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
            "torchtitan.distributed.offloading._local_reclaimable_bytes",
            return_value=100 << 30,
        ),
        patch("torchtitan.distributed.offloading._get_libc", return_value=fake_libc),
        patch("torchtitan.distributed.offloading._set_mempolicy", side_effect=fake_set),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            with local_numa_memory_policy(device_index=2, nbytes=24 << 30):
                raise RuntimeError("boom")

    assert calls == [(_MPOL_BIND, 1 << 1), (_MPOL_DEFAULT, 0)]


def test_local_numa_memory_policy_skips_when_local_reclaimable_is_insufficient() -> None:
    with (
        patch("torchtitan.distributed.offloading.sys.platform", "linux"),
        patch(
            "torchtitan.distributed.offloading.platform.machine", return_value="x86_64"
        ),
        patch(
            "torchtitan.distributed.offloading.torch.cuda.is_available",
            return_value=True,
        ),
        patch(
            "torch.numa.binding._get_systemwide_numa_node_indices",
            return_value=[0, 1],
        ),
        patch(
            "torch.numa.binding._get_numa_node_index_for_device_index",
            return_value=0,
        ),
        patch(
            "torchtitan.distributed.offloading._local_reclaimable_bytes",
            return_value=8 << 30,
        ),
        patch("torchtitan.distributed.offloading._set_mempolicy") as set_pol,
    ):
        with local_numa_memory_policy(device_index=0, nbytes=16 << 30):
            pass

    set_pol.assert_not_called()


def test_local_numa_memory_policy_skips_single_node_host() -> None:
    with (
        patch("torchtitan.distributed.offloading.sys.platform", "linux"),
        patch(
            "torchtitan.distributed.offloading.platform.machine", return_value="x86_64"
        ),
        patch(
            "torchtitan.distributed.offloading.torch.cuda.is_available",
            return_value=True,
        ),
        patch(
            "torch.numa.binding._get_systemwide_numa_node_indices",
            return_value=[0],
        ),
        patch("torchtitan.distributed.offloading._set_mempolicy") as set_pol,
    ):
        with local_numa_memory_policy(device_index=0, nbytes=16 << 30):
            pass

    set_pol.assert_not_called()
