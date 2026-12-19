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

needs_reconfigure = pytest.mark.skipif(
    not hasattr(dist.ProcessGroup, "reconfigure"),
    reason="requires native process group reconfigure (PyTorch 2.14 or newer)",
)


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


@pytest.fixture
def replica_local_rank_0(monkeypatch):
    """Rank 0 of a 1-rank replica group, without initializing a default group."""
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")


@pytest.fixture
def native_store():
    """host:port of a TCPStore listening on loopback only."""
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
    yield f"127.0.0.1:{port}"
    del store


def native_config(store, **overrides):
    # gloo unless a test names another: the default follows the accelerator, and
    # these tests run on CPU tensors on every runner.
    overrides.setdefault("backend", "gloo")
    return manager_module.NativeProcessGroup.Config(store=store, **overrides)


def available_accelerator(built, available=True):
    """A double of torch.accelerator.current_accelerator for a torch built for
    `built`, on a host where that accelerator is `available` or not."""

    def current_accelerator(check_available=False):
        return built if available or not check_available else None

    return current_accelerator


@pytest.mark.parametrize(
    "accelerator, available, backend",
    [
        (None, False, "gloo"),
        (torch.device("cuda"), True, "nccl"),
        (torch.device("xpu"), True, "xccl"),
        # A build for CUDA on a host with no GPU.
        (torch.device("cuda"), False, "gloo"),
    ],
)
def test_default_backend_follows_the_available_accelerator(
    monkeypatch, accelerator, available, backend
):
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        available_accelerator(accelerator, available),
    )
    assert manager_module._default_backend() == backend


@needs_reconfigure
def test_rejected_default_backend_names_the_setting(
    replica_local_rank_0, native_store, monkeypatch
):
    """An error about a backend the user did not name says how to choose one."""
    monkeypatch.setattr(manager_module, "_default_backend", lambda: "ft_test_no_ext")
    monkeypatch.setattr(dist.Backend, "_ensure_backend_registered", lambda name: None)
    config = manager_module.NativeProcessGroup.Config(store=native_store)
    with pytest.raises(
        ValueError, match=r"accelerator's default backend; set .*native_process_group"
    ):
        manager_module.NativeProcessGroup(
            config, replica_id=0, group_size=1, timeout=timedelta(seconds=30)
        )


def test_default_backend_without_one_for_the_accelerator_raises(monkeypatch):
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        available_accelerator(torch.device("cpu")),
    )
    monkeypatch.setattr(dist.Backend, "default_device_backend_map", {})
    with pytest.raises(ValueError, match="native_process_group.backend"):
        manager_module._default_backend()


@needs_reconfigure
def test_native_backend_defaults_to_the_accelerator_backend(
    replica_local_rank_0, native_store, monkeypatch
):
    """With no backend named, the group uses the accelerator's (gloo without one)."""
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", available_accelerator(None, False)
    )
    config = manager_module.NativeProcessGroup.Config(store=native_store)
    assert config.backend is None
    pg = manager_module.NativeProcessGroup(
        config, replica_id=0, group_size=1, timeout=timedelta(seconds=30)
    ).pg
    try:
        assert pg.name() == "gloo"
    finally:
        pg.shutdown()


@needs_reconfigure
def test_native_process_group_is_given_to_manager(
    torchft_doubles, replica_local_rank_0, native_store
):
    build_manager(native_process_group=native_config(native_store), group_size=1)

    pg = torchft_doubles.Manager.call_args.kwargs["pg"]
    try:
        torchft_doubles.ProcessGroupGloo.assert_not_called()
        assert type(pg) is dist.ProcessGroup
        assert pg.supports_reconfigure
        assert pg.group_name == "torchtitan_ft_native_gloo"
    finally:
        pg.shutdown()


@pytest.fixture
def registered_cpu_backend():
    """A backend registered like an out-of-tree one, backed by gloo on CPU."""
    return register_test_backend(
        "ft_test_plugin",
        distributed_c10d._create_gloo_process_group,
        extended_api=True,
    )


@needs_reconfigure
@pytest.mark.parametrize("backend", ["gloo", "registered"])
def test_native_groups_of_two_replicas_reconfigure_and_reduce(
    native_store, registered_cpu_backend, monkeypatch, backend
):
    """Two replica groups of two local ranks each share one store.

    Local rank l of each replica group meets only local rank l of the other
    after reconfigure: each local rank reduces its own values.
    """
    from torch._C._distributed_c10d import ReconfigureOptions

    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    if backend == "registered":
        backend = registered_cpu_backend
    timeout = timedelta(seconds=10)
    pgs = {}
    try:
        for local_rank in range(2):
            monkeypatch.setattr(
                dist, "get_rank", lambda local_rank=local_rank: local_rank
            )
            for r in range(2):
                pgs[local_rank, r] = manager_module.NativeProcessGroup(
                    native_config(native_store, backend=backend),
                    replica_id=r,
                    group_size=2,
                    timeout=timeout,
                ).pg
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


@needs_reconfigure
def test_native_gloo_group_serves_only_the_devices_gloo_takes(
    replica_local_rank_0, native_store
):
    """c10d Gloo takes CPU and CUDA tensors only."""
    pg = manager_module.NativeProcessGroup(
        native_config(native_store, backend="gloo"),
        replica_id=0,
        group_size=1,
        timeout=timedelta(seconds=30),
    ).pg
    try:
        assert {d.type for d in pg._device_types} == {"cpu", "cuda"}
    finally:
        pg.shutdown()


@needs_reconfigure
@pytest.mark.parametrize("backend", ["gloo", "registered"])
def test_native_backend_gets_global_ranks_and_timeout(
    native_store, registered_cpu_backend, monkeypatch, backend
):
    """Local rank 1 of 2-rank replica groups: global ranks 1 and 3 of 2 groups."""
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    store_timeouts = []
    tcp_store = dist.TCPStore

    def recording_tcp_store(*args, **kwargs):
        store_timeouts.append(kwargs["timeout"])
        return tcp_store(*args, **kwargs)

    monkeypatch.setattr(dist, "TCPStore", recording_tcp_store)
    if backend == "registered":
        backend = registered_cpu_backend
    timeout = timedelta(seconds=17)
    pg = manager_module.NativeProcessGroup(
        native_config(native_store, backend=backend),
        replica_id=1,
        group_size=2,
        timeout=timeout,
    ).pg
    try:
        options = pg._get_backend(torch.device("cpu")).options
        assert options.global_ranks_in_group == [1, 3]
        assert options._timeout == timeout
        assert store_timeouts == [timeout]
    finally:
        pg.shutdown()


@pytest.mark.parametrize(
    "store, host_port",
    [("127.0.0.1:29500", ("127.0.0.1", 29500)), ("[::1]:29500", ("::1", 29500))],
)
def test_native_store_is_host_and_port(store, host_port):
    assert manager_module._store_host_port(store) == host_port


@needs_reconfigure
@pytest.mark.parametrize("store", ["no-port", ":1234", "host:port", "[]:1234"])
def test_native_store_must_be_host_and_port(store):
    with pytest.raises(ValueError, match="host:port"):
        native_config(store)


@needs_reconfigure
def test_native_backend_must_be_registered(
    torchft_doubles, replica_local_rank_0, native_store
):
    with pytest.raises(ValueError, match="not a backend registered"):
        build_manager(
            native_process_group=native_config(native_store, backend="not_registered"),
            group_size=1,
        )


@pytest.fixture(autouse=True)
def restore_backend_registry(monkeypatch):
    """Drop the test backends that a test registers with Backend.register_backend."""
    for attr in (
        "_plugins",
        "backend_capability",
        "backend_type_map",
        "default_device_backend_map",
    ):
        monkeypatch.setattr(dist.Backend, attr, dict(getattr(dist.Backend, attr)))
    monkeypatch.setattr(dist.Backend, "backend_list", list(dist.Backend.backend_list))
    names = set(vars(dist.Backend))
    yield
    # register_backend also sets Backend.<NAME>.
    for name in set(vars(dist.Backend)) - names:
        delattr(dist.Backend, name)


def register_test_backend(name, creator_fn, **kwargs):
    dist.Backend.register_backend(name, creator_fn, devices=["cpu"], **kwargs)
    return name


# The backends that the factories below created, in order.
_created_backends = []


def backend_without_reconfigure(opts, backend_options):
    from torch._C._distributed_c10d import FakeProcessGroup

    backend = FakeProcessGroup._create_internal(opts.group_rank, opts.group_size)
    _created_backends.append(backend)
    return backend


def no_backend(opts, backend_options):
    return None


def whole_process_group(opts, backend_options):
    """A ProcessGroup, which Backend.register_backend allows as well."""
    pg = dist.ProcessGroup(opts.store, opts.group_rank, opts.group_size)
    backend = distributed_c10d._create_gloo_process_group(opts, backend_options)
    pg._register_backend(
        torch.device("cpu"), dist.ProcessGroup.BackendType.GLOO, backend
    )
    pg._set_default_backend(dist.ProcessGroup.BackendType.GLOO)
    _created_backends.append(pg)
    return pg


@pytest.fixture
def recorded_shutdowns(monkeypatch):
    """The objects whose shutdown is called: the created test backends (a
    FakeProcessGroup, which holds nothing, or a ProcessGroup, whose shutdown
    still runs)."""
    from torch._C._distributed_c10d import FakeProcessGroup

    _created_backends.clear()
    shut_down = []
    pg_shutdown = dist.ProcessGroup.shutdown

    def recording_pg_shutdown(self):
        shut_down.append(self)
        return pg_shutdown(self)

    monkeypatch.setattr(
        FakeProcessGroup, "shutdown", lambda self: shut_down.append(self)
    )
    monkeypatch.setattr(dist.ProcessGroup, "shutdown", recording_pg_shutdown)
    return shut_down


@needs_reconfigure
@pytest.mark.parametrize(
    "name, creator_fn, kwargs, error",
    [
        (
            "ft_test_legacy_api",
            distributed_c10d._create_gloo_process_group,
            {},
            "not a backend registered with Backend.register_backend",
        ),
        (
            "ft_test_no_reconfigure",
            backend_without_reconfigure,
            {"extended_api": True},
            "'ft_test_no_reconfigure' does not support reconfigure",
        ),
        (
            "ft_test_process_group",
            whole_process_group,
            {"extended_api": True},
            "'ft_test_process_group' returned a ProcessGroup, not a c10d Backend",
        ),
        (
            "ft_test_none",
            no_backend,
            {"extended_api": True},
            "'ft_test_none' returned None",
        ),
    ],
)
def test_native_backend_is_rejected(
    replica_local_rank_0,
    native_store,
    recorded_shutdowns,
    name,
    creator_fn,
    kwargs,
    error,
):
    """A backend that its factory created and that is then rejected is shut
    down: nothing else holds it."""
    backend = register_test_backend(name, creator_fn, **kwargs)
    with pytest.raises(ValueError, match=error) as raised:
        manager_module.NativeProcessGroup(
            native_config(native_store, backend=backend),
            replica_id=0,
            group_size=1,
            timeout=timedelta(seconds=30),
        )
    # The user named this backend: no hint about the accelerator's default.
    assert "accelerator's default backend" not in str(raised.value)
    assert recorded_shutdowns == _created_backends


@needs_reconfigure
def test_empty_native_backend_is_rejected(replica_local_rank_0, native_store):
    """An empty backend is a backend name, not "use the default"."""
    with pytest.raises(ValueError, match="'' is not a backend registered") as raised:
        manager_module.NativeProcessGroup(
            native_config(native_store, backend=""),
            replica_id=0,
            group_size=1,
            timeout=timedelta(seconds=30),
        )
    assert "accelerator's default backend" not in str(raised.value)


@needs_reconfigure
@pytest.mark.parametrize("replica_id, group_size", [(0, 0), (2, 2), (-1, 2)])
def test_native_replica_id_must_be_in_group(replica_id, group_size):
    with pytest.raises(ValueError, match="replica_id < group_size"):
        manager_module.TorchFTManager.Config(
            enable=True,
            native_process_group=native_config("127.0.0.1:1"),
            replica_id=replica_id,
            group_size=group_size,
        )


@needs_reconfigure
def test_native_process_group_rejects_a_torchft_process_group():
    """The native group replaces the torchft one, so a chosen one would be unused."""
    with pytest.raises(ValueError, match="process_group"):
        manager_module.TorchFTManager.Config(
            enable=True,
            process_group="nccl",
            native_process_group=native_config("127.0.0.1:1"),
            group_size=1,
        )


@needs_reconfigure
def test_rejected_default_backend_without_reconfigure_names_the_setting(
    replica_local_rank_0, native_store, recorded_shutdowns, monkeypatch
):
    """Like the legacy "nccl" that PyTorch 2.14 picks on CUDA by default."""
    backend = register_test_backend(
        "ft_test_no_reconfigure", backend_without_reconfigure, extended_api=True
    )
    monkeypatch.setattr(manager_module, "_default_backend", lambda: backend)
    with pytest.raises(
        ValueError,
        match=r"does not support reconfigure \(the current accelerator's default "
        r"backend; set .*native_process_group",
    ):
        manager_module.NativeProcessGroup(
            manager_module.NativeProcessGroup.Config(store=native_store),
            replica_id=0,
            group_size=1,
            timeout=timedelta(seconds=30),
        )
    assert recorded_shutdowns == _created_backends
