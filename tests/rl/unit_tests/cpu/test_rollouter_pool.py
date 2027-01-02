# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for Rollouter's worker pool placement, dispatch, and shutdown."""

import asyncio
import functools
import gc
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cloudpickle
import pytest
from monarch.job import ProcessJob

from torchtitan.observability import structured_logger as sl
from torchtitan.rl.actors.monarch import (
    provisioning,
    rollout_worker as rollout_worker_module,
)
from torchtitan.rl.actors.monarch.launcher.base import Layout
from torchtitan.rl.actors.monarch.rollout_worker import RolloutWorkerActor
from torchtitan.rl.actors.monarch.system import MonarchActorSystem
from torchtitan.rl.observability import metrics as m

from torchtitan.rl.rollout import RolloutGroup
from torchtitan.rl.rollout.rollouter import (
    BaseRolloutWorker,
    MessageEnvRolloutWorker,
    Rollouter,
)


class _ChooseRunGroupEndpoint:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.error: Exception | None = None

    def choose(self, **kwargs) -> asyncio.Future[RolloutGroup]:
        self.calls.append(kwargs)
        self.started.set()
        return asyncio.create_task(self._execute(kwargs))

    async def _execute(self, kwargs) -> RolloutGroup:
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        if self.error is not None:
            raise self.error
        return RolloutGroup(group_id=kwargs["group_id"], rollouts=[])


def test_rollout_worker_actor_inits_its_logger_and_builds_its_worker_at_setup(
    monkeypatch,
) -> None:
    async def run() -> None:
        worker = _LoopBlockingWorker()
        worker_config = SimpleNamespace(build=lambda: worker)
        init_calls = []
        monkeypatch.setattr(
            rollout_worker_module, "current_rank", lambda: SimpleNamespace(rank=2)
        )
        actor = object.__new__(RolloutWorkerActor)

        RolloutWorkerActor.__init__(
            actor,
            worker_config=worker_config,
            num_threads=1,
            # Bound like the controller's; the worker overrides source and rank.
            structured_logger_init_fn=functools.partial(
                lambda **kwargs: init_calls.append(kwargs), source="rl", rank=0
            ),
        )

        assert init_calls == [{"source": "rl_rollout_worker", "rank": 2}]
        # Built in `setup_async`, so a build error reaches the caller as an endpoint error.
        assert actor._worker is None
        setup_async = RolloutWorkerActor.setup_async._method.__wrapped__
        await setup_async(
            actor,
            tokenizer_config=_NO_OP_CONFIG,
            renderer_config=_NO_OP_CONFIG,
            hf_assets_path="",
            max_context_length=4096,
        )
        assert actor._worker is worker
        worker._event_loop_lag.close()
        worker._thread_pool_lag.close()

    try:
        asyncio.run(run())
    finally:
        # Give the frozen objects back to the collector, for the tests that run after this one.
        gc.unfreeze()


# A tokenizer or renderer config for fake workers: the base `setup_async` builds None from it.
_NO_OP_CONFIG = SimpleNamespace(build=lambda **kwargs: None)


class _LoopBlockingWorker(BaseRolloutWorker):
    """Holds its event loop for 0.3 s in setup and for `sample` seconds in each group, as a slow
    tokenizer build or render would. Then holds its one thread for `sample` seconds, as a
    blocking sandbox removal would."""

    def __init__(self) -> None:
        # No rubric or advantage estimator: this worker never scores.
        pass

    async def setup_async(self, **kwargs) -> None:
        # Yield first: a lag tracker started before setup would run now, then record the 0.3 s hold.
        await asyncio.sleep(0.1)
        time.sleep(0.3)
        await super().setup_async(**kwargs)

    async def run_group(
        self, *, sample: float, group_id: int, **kwargs
    ) -> RolloutGroup:
        time.sleep(sample)
        await asyncio.to_thread(time.sleep, sample)
        # Yield, so the lag task wakes up late and records the delay before the group returns.
        await asyncio.sleep(0.1)
        group = RolloutGroup(group_id=group_id, rollouts=[])
        group.metrics += self.flush_process_metrics(group_id)
        return group


def test_rollout_worker_reports_its_metrics() -> None:
    """A training group gets the worker's metrics since its previous training group. A validation
    group gets none:
        setup holds the loop for 0.3 s                    not counted
        training group                                    lag and thread wait < 250 ms
        validation group holds the loop, then the thread,
            for 0.3 s each                                no metrics
        training group                                    lag and thread wait >= 250 ms
    """

    async def run() -> list[RolloutGroup]:
        # One thread, so a group's 0.3 s call in a thread delays the thread-pool lag check.
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=1)
        )
        worker = _LoopBlockingWorker()
        freeze_count_before_setup = gc.get_freeze_count()
        await worker.setup_async(
            tokenizer_config=_NO_OP_CONFIG,
            renderer_config=_NO_OP_CONFIG,
            hf_assets_path="",
            max_context_length=4096,
        )
        # Setup moved the objects built so far out of garbage collection.
        assert gc.get_freeze_count() > freeze_count_before_setup
        kwargs = dict(
            generate_fn=None, release_session_fn=None, group_size=1, sampling=None
        )
        groups = [
            await worker.run_group(sample=0.0, group_id=0, **kwargs),
            await worker.run_group(sample=0.3, group_id=-1, **kwargs),
            await worker.run_group(sample=0.0, group_id=1, **kwargs),
        ]
        worker._event_loop_lag.close()
        worker._thread_pool_lag.close()
        return groups

    try:
        first_training, validation, second_training = asyncio.run(run())
    finally:
        # Give the frozen objects back to the collector, for the tests that run after this one.
        gc.unfreeze()
    assert validation.metrics == []
    first_metrics = m.MetricsProcessor._aggregate_metrics(first_training.metrics)
    second_metrics = m.MetricsProcessor._aggregate_metrics(second_training.metrics)
    lag_mean = next(
        metric.value
        for metric in second_training.metrics
        if metric.key == "rollout_worker/event_loop_lag_ms_per_s"
    )
    # The lag task checks every 0.05 s, so the 0.3 s hold reads at least 0.25 s.
    assert first_metrics["rollout_worker/event_loop_lag_ms/max"] < 250.0
    assert second_metrics["rollout_worker/event_loop_lag_ms/max"] >= 250.0
    # `Mean.value` is the total ms late. The 0.3 s hold adds at least 250 ms.
    assert lag_mean.value >= 250.0
    assert first_metrics["rollout_worker/thread_pool_lag_ms/max"] < 250.0
    # The lag task checks every 0.05 s, so the thread's 0.3 s hold reads at least 0.25 s.
    assert second_metrics["rollout_worker/thread_pool_lag_ms/max"] >= 250.0
    assert second_metrics["rollout_worker/ram_gib/max"] > 0.0
    assert second_metrics["rollout_worker/peak_ram_gib/max"] > 0.0


class _CallEndpoint:
    """An endpoint called on every worker of the mesh with `.call`."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def call(self, **kwargs) -> None:
        self.calls.append(kwargs)


class _WorkerActorMesh:
    def __init__(self) -> None:
        self.setup_async = _CallEndpoint()
        self.run_group = _ChooseRunGroupEndpoint()
        self.close = _CallEndpoint()
        self.stopped = False
        # How many times `close` ran when the workers stopped.
        self.close_calls_at_stop: int | None = None

    async def stop(self) -> None:
        self.stopped = True
        self.close_calls_at_stop = len(self.close.calls)


class _WorkerMesh:
    def __init__(self, actor_mesh: _WorkerActorMesh) -> None:
        self.actor_mesh = actor_mesh
        self.spawn_args = None
        self.stopped = False

    def spawn(self, *args, **kwargs) -> _WorkerActorMesh:
        self.spawn_args = (args, kwargs)
        return self.actor_mesh

    async def stop(self) -> None:
        await self.actor_mesh.stop()
        self.stopped = True


class _ControllerHost:
    def __init__(self, worker_mesh: _WorkerMesh) -> None:
        self.worker_mesh = worker_mesh
        self.spawn_kwargs = None

    def __len__(self) -> int:
        return 1

    def spawn_procs(self, **kwargs) -> _WorkerMesh:
        self.spawn_kwargs = kwargs
        return self.worker_mesh


def _rollouter_without_datasets() -> Rollouter:
    class WorkerConfig:
        _owner = MessageEnvRolloutWorker

    worker_config = WorkerConfig()
    rollouter = object.__new__(Rollouter)
    rollouter._config = SimpleNamespace(
        worker=worker_config,
        rollouts_per_worker=7,
        rollouts_per_thread=4,
        run_group_drain_timeout_s=30.0,
        worker_close_timeout_s=60.0,
        colocate_workers_with=("trainer", "generator"),
        exclude_controller_node=True,
    )
    # 20 training rollouts in flight / 7 per worker -> 3 workers
    rollouter._max_rollouts_in_flight = 20
    rollouter._worker_actors = None
    rollouter._actor_system = None
    rollouter._inflight_run_group_calls = set()
    return rollouter


async def _setup(
    rollouter: Rollouter,
    actor_mesh: _WorkerActorMesh,
    monkeypatch,
) -> _WorkerMesh:
    worker_mesh = _WorkerMesh(actor_mesh)
    host = _ControllerHost(worker_mesh)
    monkeypatch.setattr(provisioning, "this_host", lambda: host)
    await rollouter.setup_async(
        actor_system=MonarchActorSystem(MonarchActorSystem.Config()),
        tokenizer_config="tokenizer_config",
        renderer_config="renderer_config",
        hf_assets_path="hf_assets_path",
        max_context_length=4096,
    )
    return worker_mesh


def test_setup_spawns_worker_pool_on_controller_host(monkeypatch) -> None:
    async def run() -> None:
        worker_mesh = _WorkerMesh(_WorkerActorMesh())
        host = _ControllerHost(worker_mesh)
        monkeypatch.setattr(provisioning, "this_host", lambda: host)
        structured_logger_init_fn = object()
        monkeypatch.setattr(
            sl,
            "get_structured_logger_subprocess_init_fn",
            lambda: structured_logger_init_fn,
        )
        rollouter = _rollouter_without_datasets()

        await rollouter.setup_async(
            actor_system=MonarchActorSystem(MonarchActorSystem.Config()),
            tokenizer_config="tokenizer_config",
            renderer_config="renderer_config",
            hf_assets_path="hf_assets_path",
            max_context_length=4096,
        )

        assert host.spawn_kwargs == {"per_host": {"cpus": 3}}
        args, kwargs = worker_mesh.spawn_args
        assert args[0] == "rollout_worker"
        assert args[1] is RolloutWorkerActor
        # The actor gets the worker's own config, not the whole Rollouter config.
        assert kwargs == {
            "worker_config": rollouter._config.worker,
            "num_threads": 2,
            "structured_logger_init_fn": structured_logger_init_fn,
        }
        assert worker_mesh.actor_mesh.setup_async.calls == [
            {
                "tokenizer_config": "tokenizer_config",
                "renderer_config": "renderer_config",
                "hf_assets_path": "hf_assets_path",
                "max_context_length": 4096,
                "vision_processor_config": None,
            }
        ]
        await rollouter.close()
        # The workers' close ran once, before they stopped.
        assert worker_mesh.actor_mesh.close_calls_at_stop == 1
        assert worker_mesh.stopped

    asyncio.run(run())


def test_rollout_group_dispatch_uses_choose(monkeypatch) -> None:
    async def run() -> None:
        actor_mesh = _WorkerActorMesh()
        rollouter = _rollouter_without_datasets()
        await _setup(rollouter, actor_mesh, monkeypatch)

        dispatch = asyncio.create_task(
            rollouter.run_group_rollouts(
                generate_fn="generate_fn",
                release_session_fn="release_session_fn",
                sample="sample",
                group_id=1,
                group_size=2,
                sampling="sampling",
            )
        )
        await actor_mesh.run_group.started.wait()
        assert actor_mesh.run_group.calls == [
            {
                "generate_fn": "generate_fn",
                "release_session_fn": "release_session_fn",
                "sample": "sample",
                "group_id": 1,
                "group_size": 2,
                "sampling": "sampling",
            }
        ]

        actor_mesh.run_group.release.set()
        assert (await dispatch).group_id == 1
        await rollouter.close()
        assert actor_mesh.stopped

    asyncio.run(run())


async def _dispatch_then_cancel_caller(
    rollouter: Rollouter, actor_mesh: _WorkerActorMesh
) -> None:
    """Start one `run_group` call, then cancel its caller as `Controller.run` does at the end."""
    dispatch = asyncio.create_task(
        rollouter.run_group_rollouts(
            generate_fn="generate_fn",
            release_session_fn="release_session_fn",
            sample="sample",
            group_id=1,
            group_size=2,
            sampling="sampling",
        )
    )
    await actor_mesh.run_group.started.wait()
    dispatch.cancel()
    await asyncio.gather(dispatch, return_exceptions=True)


def test_close_waits_for_run_group_of_cancelled_caller(monkeypatch) -> None:
    async def run() -> None:
        loop_errors: list[str] = []
        asyncio.get_running_loop().set_exception_handler(
            lambda loop, context: loop_errors.append(context["message"])
        )
        actor_mesh = _WorkerActorMesh()
        rollouter = _rollouter_without_datasets()
        worker_mesh = await _setup(rollouter, actor_mesh, monkeypatch)
        await _dispatch_then_cancel_caller(rollouter, actor_mesh)

        close = asyncio.create_task(rollouter.close())
        await asyncio.sleep(0)
        # The worker still runs the group, so the mesh stays up.
        assert not worker_mesh.stopped

        # Each rollout catches its own errors, but scoring can still make run_group raise.
        actor_mesh.run_group.error = RuntimeError("scoring failed")
        actor_mesh.run_group.release.set()
        await close
        assert worker_mesh.stopped
        assert not actor_mesh.run_group.cancelled.is_set()
        # The cancelled caller never reads the error; the done callback must, or asyncio logs it here.
        gc.collect()
        assert loop_errors == []

    asyncio.run(run())


def test_close_stops_waiting_after_drain_timeout(monkeypatch) -> None:
    async def run() -> None:
        actor_mesh = _WorkerActorMesh()
        rollouter = _rollouter_without_datasets()
        rollouter._config.run_group_drain_timeout_s = 0.0
        worker_mesh = await _setup(rollouter, actor_mesh, monkeypatch)
        await _dispatch_then_cancel_caller(rollouter, actor_mesh)

        await rollouter.close()

        assert worker_mesh.stopped
        assert not rollouter._inflight_run_group_calls

    asyncio.run(run())


class _HangingCallEndpoint(_CallEndpoint):
    """Records each `.call(...)`, which then never returns."""

    async def call(self, **kwargs) -> None:
        self.calls.append(kwargs)
        await asyncio.Event().wait()


@pytest.mark.parametrize("close_ends_with", ["return", "hang"])
def test_close_closes_the_workers_then_stops_them(
    close_ends_with, monkeypatch, caplog
) -> None:
    """The workers get `close`. If it hangs, `close` waits `worker_close_timeout_s`, then stops
    the workers anyway."""

    async def run() -> _WorkerMesh:
        actor_mesh = _WorkerActorMesh()
        if close_ends_with == "hang":
            actor_mesh.close = _HangingCallEndpoint()
        rollouter = _rollouter_without_datasets()
        rollouter._config.worker_close_timeout_s = 0.05
        worker_mesh = await _setup(rollouter, actor_mesh, monkeypatch)
        await rollouter.close()
        return worker_mesh

    worker_mesh = asyncio.run(run())
    # The workers stop once, after their close was called.
    assert worker_mesh.actor_mesh.close_calls_at_stop == 1
    assert worker_mesh.stopped
    assert ("still closing after" in caplog.text) == (close_ends_with == "hang")


def test_close_stops_the_pool_of_a_spawn_that_failed() -> None:
    """`spawn_rollout_workers` raised: no worker handle, but the pool still stops."""
    stop_calls = []

    async def stop_rollout_workers() -> None:
        stop_calls.append(True)

    async def run() -> None:
        rollouter = _rollouter_without_datasets()
        rollouter._actor_system = SimpleNamespace(
            stop_rollout_workers=stop_rollout_workers
        )
        await rollouter.close()

    asyncio.run(run())
    assert stop_calls == [True]


class _FakeSliceableHostMesh:
    """Sliceable stand-in for Monarch ``HostMesh`` in host-selection tests."""

    def __init__(self, hosts: tuple[str, ...]) -> None:
        self.hosts = hosts

    def __len__(self) -> int:
        return len(self.hosts)

    def flatten(self, axis: str) -> "_FakeSliceableHostMesh":
        assert axis == "hosts"
        return self

    def slice(self, *, hosts: slice) -> "_FakeSliceableHostMesh":
        return _FakeSliceableHostMesh(self.hosts[hosts])


def _make_host_meshes(
    *, trainer_hosts: tuple[str, ...], generator_hosts: tuple[str, ...]
) -> provisioning.HostMeshes:
    trainer_mesh = _FakeSliceableHostMesh(trainer_hosts)
    gen_meshes = [
        trainer_mesh if (h,) == trainer_hosts else _FakeSliceableHostMesh((h,))
        for h in generator_hosts
    ]
    all_names = tuple(dict.fromkeys([*trainer_hosts, *generator_hosts]))
    return provisioning.HostMeshes(
        by_role={
            "trainer": trainer_mesh,
            **{f"generator_{i}": mesh for i, mesh in enumerate(gen_meshes)},
        },
        gpus_per_node=8,
        all_hosts=_FakeSliceableHostMesh(all_names),
    )


@pytest.mark.parametrize(
    "trainer_hosts, generator_hosts, colocate_with, exclude, num_workers, controller_on_h0, expected, expect_probe",
    [
        # 6-node cluster (h0..h1 trainer, h2..h5 generators, controller on h0)
        (
            ("h0", "h1"),
            ("h2", "h3", "h4", "h5"),
            ("trainer", "generator"),
            True,
            5,
            True,
            ("h1", "h2", "h3", "h4", "h5"),
            False,
        ),
        # 6 workers on 5 eligible hosts (h1..h5): ceil(6/5)=2/host -> last 3 hosts (6 workers, not 10).
        (
            ("h0", "h1"),
            ("h2", "h3", "h4", "h5"),
            ("trainer", "generator"),
            True,
            6,
            True,
            ("h3", "h4", "h5"),
            True,
        ),
        (
            ("h0", "h1"),
            ("h2", "h3", "h4", "h5"),
            ("trainer", "generator"),
            True,
            2,
            True,
            ("h4", "h5"),
            False,
        ),
        (
            ("h0", "h1"),
            ("h2", "h3", "h4", "h5"),
            ("trainer", "generator"),
            False,
            6,
            True,
            ("h0", "h1", "h2", "h3", "h4", "h5"),
            False,
        ),
        # External controller (boot id does not match h0): h0 stays eligible.
        (
            ("h0", "h1"),
            ("h2", "h3", "h4", "h5"),
            ("trainer", "generator"),
            True,
            6,
            False,
            ("h0", "h1", "h2", "h3", "h4", "h5"),
            True,
        ),
        # Generators only on non-packed job: h0 is never in the slice, so boot id is not queried.
        # 5 workers on 4 hosts -> 2/host on last 3 hosts (6 workers, not 8).
        (
            ("h0", "h1"),
            ("h2", "h3", "h4", "h5"),
            ("generator",),
            True,
            5,
            True,
            ("h3", "h4", "h5"),
            False,
        ),
        # Trainer only: skips controller host h0.
        (
            ("h0", "h1"),
            ("h2", "h3", "h4", "h5"),
            ("trainer",),
            True,
            2,
            True,
            ("h1",),
            True,
        ),
        # Packed 2-node job (trainer + g0 + controller on h0, g1..g2 on h1).
        (("h0",), ("h0", "h1"), ("generator",), True, 5, True, ("h1",), True),
        (("h0",), ("h0", "h1"), ("trainer",), False, 5, True, ("h0",), False),
        # Single-node launcher job (e.g. 4+4 or 1+1 GPUs on h0): naturally runs on h0.
        (("h0",), ("h0",), ("trainer", "generator"), True, 3, True, ("h0",), False),
    ],
)
def test_rollout_worker_hosts(
    monkeypatch,
    trainer_hosts,
    generator_hosts,
    colocate_with,
    exclude,
    num_workers,
    controller_on_h0,
    expected,
    expect_probe,
) -> None:
    probed: list[tuple[str, ...]] = []

    async def fake_is_this_machine(host) -> bool:
        probed.append(host.hosts)
        return controller_on_h0

    monkeypatch.setattr(provisioning, "is_this_machine", fake_is_this_machine)
    host_meshes = _make_host_meshes(
        trainer_hosts=trainer_hosts, generator_hosts=generator_hosts
    )

    picked = asyncio.run(
        provisioning.rollout_worker_hosts(
            host_meshes=host_meshes,
            colocate_with=colocate_with,
            exclude_controller_node=exclude,
            num_workers=num_workers,
        )
    )

    assert picked.hosts == expected
    assert probed == ([("h0",)] if expect_probe else [])


def test_rollout_worker_hosts_raises_when_excluding_controller_leaves_no_host(
    monkeypatch,
) -> None:
    """On a multi-node job where a service lives only on the controller's node, excluding
    the controller leaves no host and fails loudly."""

    async def always_this_machine(host) -> bool:
        return True

    monkeypatch.setattr(provisioning, "is_this_machine", always_this_machine)
    host_meshes = _make_host_meshes(trainer_hosts=("h0",), generator_hosts=("h0", "h1"))

    with pytest.raises(ValueError, match="leaves no node"):
        asyncio.run(
            provisioning.rollout_worker_hosts(
                host_meshes=host_meshes,
                colocate_with=("trainer",),
                exclude_controller_node=True,
                num_workers=2,
            )
        )


def test_rollout_worker_hosts_raises_for_roles_with_a_gap() -> None:
    """Hosts: trainer h0 | judge h1 | generator h2. One mesh can't skip the judge's host."""
    host_meshes = provisioning.HostMeshes(
        by_role={
            role: _FakeSliceableHostMesh((host,))
            for role, host in (("trainer", "h0"), ("judge", "h1"), ("generator", "h2"))
        },
        gpus_per_node=8,
        all_hosts=_FakeSliceableHostMesh(("h0", "h1", "h2")),
    )

    for roles, match in ((("trainer", "generator"), r"\[0, 2\]"), (("typo",), r"\[\]")):
        with pytest.raises(ValueError, match=match):
            asyncio.run(
                provisioning.rollout_worker_hosts(
                    host_meshes=host_meshes,
                    colocate_with=roles,
                    exclude_controller_node=False,
                    num_workers=2,
                )
            )


@pytest.mark.parametrize("bad_value", [(), "generator"])
def test_invalid_colocate_workers_with_raises(bad_value) -> None:
    with pytest.raises(ValueError, match="colocate_workers_with"):
        Rollouter.Config(
            training_dataloader=SimpleNamespace(),
            validation_dataset=SimpleNamespace(),
            worker=SimpleNamespace(),
            colocate_workers_with=bad_value,
        )


class _HostProbeWorker(BaseRolloutWorker):
    """Returns its simulated ProcessJob host index in ``RolloutGroup.group_id``."""

    def __init__(self) -> None:
        pass

    async def setup_async(self, **kwargs) -> None:
        pass

    async def run_group(self, *, group_id: int, **kwargs) -> RolloutGroup:
        del group_id
        # TODO: read a public ProcessJob host identifier once Monarch exposes one.
        host_name = os.environ.get("HYPERACTOR_PROCESS_NAME", "unknown")
        return RolloutGroup(
            group_id=int(host_name.rsplit("_", 1)[-1]),
            rollouts=[],
        )

    async def close(self) -> None:
        pass


class _HostProbeWorkerConfig:
    def build(self) -> _HostProbeWorker:
        return _HostProbeWorker()


def test_rollout_workers_spread_across_hosts_as_one_mesh() -> None:
    """Real Monarch ProcessJob (4 simulated hosts): default config checks h0's boot id,
    skips h0, and spawns one ProcMesh across h1..h3; exclude_controller_node=False uses h0..h3.
    """

    async def run() -> None:
        job = ProcessJob({"hosts": 4})
        cloudpickle.register_pickle_by_value(sys.modules[__name__])
        try:
            state = job.state(cached_path=None)
            layout = Layout(
                gpus_per_node=8,
                mesh_nodes={"trainer": 2, "generator_0": 1, "generator_1": 1},
                role_mesh={
                    "trainer": "trainer",
                    "generator_0": "generator_0",
                    "generator_1": "generator_1",
                },
            )
            host_meshes = layout.host_meshes(state.hosts)

            # 5 workers on 4 hosts with exclude_controller_node=True: real boot_id check
            # matches this machine on h0, so workers spawn on h1..h3 (ceil(5/3) = 2 each = 6).
            system = MonarchActorSystem(
                MonarchActorSystem.Config(), host_meshes=host_meshes
            )
            workers = await system.spawn_rollout_workers(
                _HostProbeWorkerConfig(),
                num_workers=5,
                num_threads=1,
                colocate_with=("trainer", "generator"),
                exclude_controller_node=True,
            )
            await workers.setup_async.call(
                tokenizer_config=None, renderer_config=None, hf_assets_path=""
            )
            results = await workers.run_group.call(
                generate_fn=None,
                release_session_fn=None,
                sample=None,
                group_id=0,
                group_size=1,
                sampling=None,
            )
            host_indices = [group.group_id for _, group in results.items()]
            assert len(host_indices) == 6
            assert set(host_indices) == {1, 2, 3}
            await system.stop_rollout_workers()

            # exclude_controller_node=False uses all 4 hosts (1 worker each).
            workers_all = await system.spawn_rollout_workers(
                _HostProbeWorkerConfig(),
                num_workers=4,
                num_threads=1,
                colocate_with=("trainer", "generator"),
                exclude_controller_node=False,
            )
            await workers_all.setup_async.call(
                tokenizer_config=None, renderer_config=None, hf_assets_path=""
            )
            results_all = await workers_all.run_group.call(
                generate_fn=None,
                release_session_fn=None,
                sample=None,
                group_id=1,
                group_size=1,
                sampling=None,
            )
            assert {group.group_id for _, group in results_all.items()} == {0, 1, 2, 3}
            await system.stop_rollout_workers()
        finally:
            cloudpickle.unregister_pickle_by_value(sys.modules[__name__])
            job.kill()

    asyncio.run(run())
