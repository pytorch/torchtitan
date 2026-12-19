# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Quorum mode configuration of the TorchFT manager.

torchft is optional and is not installed in this test environment, so the
torchft surface used by the manager is replaced with recording doubles.
"""

import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed import distributed_c10d

from torchtitan.experiments.torchft import manager as manager_module


class RecordingManagedProcessGroup:
    def __init__(self, manager):
        self.manager = manager
        self.registered_names = []

    def register(self, name):
        self.registered_names.append(name)
        return name


@pytest.fixture
def torchft_doubles(monkeypatch):
    doubles = SimpleNamespace(
        Manager=mock.MagicMock(name="Manager"),
        ProcessGroupGloo=mock.MagicMock(name="ProcessGroupGloo"),
        process_group=SimpleNamespace(ManagedProcessGroup=RecordingManagedProcessGroup),
    )
    monkeypatch.setattr(manager_module, "torchft", doubles, raising=False)
    monkeypatch.setattr(manager_module, "has_torchft", True)
    return doubles


def build_manager(**config_overrides):
    return manager_module.TorchFTManager(
        manager_module.TorchFTManager.Config(enable=True, **config_overrides)
    )


def test_default_quorum_runs_asynchronously(torchft_doubles):
    ft_manager = build_manager()

    assert torchft_doubles.Manager.call_args.kwargs["use_async_quorum"] is True
    assert ft_manager.use_async_quorum is True


def test_synchronous_quorum_keeps_cross_replica_synchronization(torchft_doubles):
    """Turning the async quorum off must not turn off replica synchronization.

    Synchronous quorum is the escape hatch for the state export racing with the
    forward pass, so the replicate process group and the loss sync group it
    backs have to stay in place.
    """
    ft_manager = build_manager(use_async_quorum=False)

    assert torchft_doubles.Manager.call_args.kwargs["use_async_quorum"] is False
    assert ft_manager.replicate_pg.registered_names == ["dp_replicate"]
    assert ft_manager.loss_sync_pg is ft_manager.replicate_pg


@pytest.mark.parametrize("semi_sync_method", ["local_sgd", "diloco"])
def test_semi_sync_training_always_uses_synchronous_quorum(
    torchft_doubles, semi_sync_method
):
    """Semi-sync methods synchronize replicas themselves, so they never opt in."""
    ft_manager = build_manager(semi_sync_method=semi_sync_method)

    assert torchft_doubles.Manager.call_args.kwargs["use_async_quorum"] is False
    assert ft_manager.use_async_quorum is False
    assert not hasattr(ft_manager, "replicate_pg")
    assert ft_manager.loss_sync_pg is None


def test_timeout_is_passed_to_manager(torchft_doubles):
    build_manager(timeout_ms=30000)

    assert torchft_doubles.Manager.call_args.kwargs["timeout"] == timedelta(seconds=30)


@pytest.mark.parametrize("init_sync", [None, True, False])
def test_init_sync_is_passed_to_manager(torchft_doubles, init_sync):
    """None builds with the default, which keeps TorchFT's step-0 state sync."""
    build_manager(**({} if init_sync is None else {"init_sync": init_sync}))

    expected = True if init_sync is None else init_sync
    assert torchft_doubles.Manager.call_args.kwargs["init_sync"] is expected


@pytest.fixture
def native_store():
    """(host, port) of a TCPStore listening on loopback only."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    store = dist.TCPStore(
        "127.0.0.1",
        port,
        is_master=True,
        wait_for_workers=False,
        master_listen_fd=sock.detach(),
    )
    yield "127.0.0.1", port
    del store


@pytest.fixture
def local_ranks(monkeypatch):
    """Replica groups of 2 local ranks, without initializing a default group."""
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")

    def set_local_rank(local_rank):
        monkeypatch.setattr(dist, "get_rank", lambda: local_rank)

    return set_local_rank


def native_config(store, backend="gloo"):
    host, port = store
    return manager_module.NativeProcessGroup.Config(
        store_host=host, store_port=port, backend=backend
    )


def test_native_process_group_is_given_to_manager(
    torchft_doubles, native_store, local_ranks
):
    local_ranks(0)
    build_manager(process_group=native_config(native_store), group_size=1)

    pg = torchft_doubles.Manager.call_args.kwargs["pg"]
    try:
        torchft_doubles.ProcessGroupGloo.assert_not_called()
        assert type(pg) is dist.ProcessGroup
        assert pg.supports_reconfigure
    finally:
        pg.shutdown()


@pytest.fixture
def out_of_tree_backend():
    """A backend registered like an out-of-tree one, backed by gloo on CPU."""
    name = "ft_test_plugin"
    if name.upper() not in dist.Backend._plugins:
        dist.Backend.register_backend(
            name,
            distributed_c10d._create_gloo_process_group,
            extended_api=True,
            devices=["cpu"],
        )
    return name


@pytest.mark.parametrize("backend", ["gloo", "out_of_tree"])
def test_native_groups_of_two_replicas_reconfigure_and_reduce(
    native_store, local_ranks, out_of_tree_backend, backend
):
    """Two replica groups of two local ranks each share one store.

    Local rank l of each replica group meets only local rank l of the other
    after reconfigure: each local rank reduces its own values.
    """
    from torch._C._distributed_c10d import ReconfigureOptions

    if backend == "out_of_tree":
        backend = out_of_tree_backend
    timeout = timedelta(seconds=10)
    pgs = {}
    try:
        for local_rank in range(2):
            local_ranks(local_rank)
            for r in range(2):
                pgs[local_rank, r] = manager_module.NativeProcessGroup(
                    native_config(native_store, backend=backend),
                    replica_id=r,
                    group_size=2,
                    timeout=timeout,
                ).pg
        options = pgs[1, 1]._get_backend(torch.device("cpu")).options
        assert options.global_ranks_in_group == [1, 3]
        handles = {
            local_rank: [pgs[local_rank, r].get_reconfigure_handle() for r in range(2)]
            for local_rank in range(2)
        }
        # local rank 0 holds 1 and 2, local rank 1 holds 10 and 20
        tensors = {
            (local_rank, r): torch.tensor([float((r + 1) * 10**local_rank)])
            for local_rank in range(2)
            for r in range(2)
        }

        def run(local_rank, r):
            opts = ReconfigureOptions()
            opts.uuid = 1
            opts.handles = handles[local_rank]
            opts.timeout = timeout
            pgs[local_rank, r].reconfigure(opts).wait()
            pgs[local_rank, r].allreduce([tensors[local_rank, r]]).wait()

        with ThreadPoolExecutor(4) as pool:
            for f in [pool.submit(run, *key) for key in pgs]:
                f.result(timeout=60)
        for (local_rank, _), tensor in tensors.items():
            torch.testing.assert_close(tensor, torch.tensor([3.0 * 10**local_rank]))
    finally:
        for pg in pgs.values():
            pg.shutdown()
