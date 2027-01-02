# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.numa.binding import AffinityMode

from torchtitan.distributed import maybe_apply_numa_binding
from torchtitan.distributed.offloading import _bind_memory_to_numa_node


def test_numa_binding_skips_non_cuda_devices() -> None:
    with patch(
        "torch.numa.binding._maybe_apply_numa_binding_to_current_process"
    ) as bind:
        maybe_apply_numa_binding(0, "cpu")

    bind.assert_not_called()


def test_numa_binding_uses_cuda_device_node() -> None:
    # A PCI address that does not exist, so the GPU's NUMA node is unknown.
    properties = SimpleNamespace(pci_domain_id=0xFFFF, pci_bus_id=0, pci_device_id=0)
    with (
        patch(
            "torch.numa.binding._maybe_apply_numa_binding_to_current_process"
        ) as bind,
        patch.object(torch.cuda, "get_device_properties", return_value=properties),
        patch(
            "torchtitan.distributed.offloading._bind_memory_to_numa_node"
        ) as bind_memory,
    ):
        maybe_apply_numa_binding(3, "cuda")

    assert bind.call_args.kwargs["device_index"] == 3
    numa_options = bind.call_args.kwargs["numa_options"]
    assert numa_options.affinity_mode == AffinityMode.NODE
    assert numa_options.should_fall_back_if_binding_fails
    bind_memory.assert_not_called()


def test_memory_binding_reaches_later_threads_and_keeps_a_set_policy(caplog) -> None:
    policies = {}

    def record_policy(name: str) -> None:
        # The first mapping has no policy of its own, so it shows the thread's.
        numa_maps = Path("/proc/thread-self/numa_maps").read_text()
        policies[name] = numa_maps.split(maxsplit=2)[1]

    def bind_and_record() -> None:
        _bind_memory_to_numa_node(0)
        record_policy("bound thread")
        later_thread = Thread(target=record_policy, args=("later thread",))
        later_thread.start()
        later_thread.join()
        # A second bind keeps the policy that is already set, as it would keep numactl's.
        _bind_memory_to_numa_node(1)
        record_policy("bound again")

    # The policy is per thread: a thread of our own leaves pytest's unbound.
    thread = Thread(target=bind_and_record)
    thread.start()
    thread.join()
    if "Operation not permitted" in caplog.text:
        pytest.skip("this container denies set_mempolicy")

    record_policy("pytest thread")
    assert policies == {
        "bound thread": "bind:0",
        "later thread": "bind:0",
        "bound again": "bind:0",
        "pytest thread": "default",
    }
