# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import logging
import os
import pathlib
import re
import sys
from types import SimpleNamespace

import cloudpickle
import pytest
import torch

from torchtitan.config import OverrideConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.rl import train
from torchtitan.rl.actors.monarch import (
    generator as monarch_generator,
    provisioning,
    system as monarch_system,
)
from torchtitan.rl.actors.monarch.system import MonarchActorSystem
from torchtitan.rl.actors.system import (
    GeneratorIncarnation,
    ServiceHandle,
    TrainerHandle,
)
from torchtitan.rl.controller.controller import AsyncLoopConfig
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.rollout.recorder import RolloutSampleRecorder
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.rollout.types import RolloutGroup
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.tools.utils import get_visible_devices_env_var


class _FakeController:
    instances = []

    def __init__(self, config=None):
        self.config = config
        self.events = []
        self.actor_system = None
        self.instances.append(self)

    async def setup_async(self):
        self.events.append("setup")
        if getattr(self.config, "fail_setup", False):
            raise RuntimeError("setup failed")

    async def run(self):
        self.events.append("train")
        if getattr(self.config, "fail_train", False):
            raise RuntimeError("train failed")
        if getattr(self.config, "cancel_train", False):
            raise asyncio.CancelledError()

    async def close(self):
        self.events.append("close")


class _FakeDebug:
    enable_structured_logging = False


class _FakeTrainerConfig:
    debug = _FakeDebug()


class _FakeConfig:
    """Fake config whose build() returns a _FakeController."""

    dump_folder = "/tmp/test_rl"
    trainer = _FakeTrainerConfig()
    # main() also reads config.generator.parallelism (same stubbing applies).
    generator = SimpleNamespace(parallelism=None)
    num_generators = 1

    @property
    def __class__(self):
        # main() does `assert isinstance(config, Controller.Config)`. Reporting
        # that type lets this lightweight stand-in pass the check (the
        # unittest.mock `spec` idiom) without constructing a real Config.
        return train.Controller.Config

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def build(self):
        return _FakeController(config=self)


class _FakeConfigLoader:
    config = _FakeConfig()

    def load(self):
        return self.config


def test_async_loop_config_derives_window_and_max_offpolicy_steps() -> None:
    default_loop = AsyncLoopConfig()
    assert default_loop.target_offpolicy_steps == 3
    assert default_loop.windowed_fifo_batches is None

    # P=8, S=3: windowed_fifo_batches=1 -> 8 ids, cap 4; 3 -> 24 ids, cap 6; None -> no window, no cap
    one_batch = AsyncLoopConfig(num_prompts_per_train_step=8, windowed_fifo_batches=1)
    assert (one_batch.window_size, one_batch.max_offpolicy_steps) == (8, 4)
    three_batches = AsyncLoopConfig(
        num_prompts_per_train_step=8, windowed_fifo_batches=3
    )
    assert (three_batches.window_size, three_batches.max_offpolicy_steps) == (24, 6)
    uncapped = AsyncLoopConfig(num_prompts_per_train_step=8, windowed_fifo_batches=None)
    assert (uncapped.window_size, uncapped.max_offpolicy_steps) == (None, None)

    # a window larger than the buffer is allowed: P=8, S=1 (16 slots), 5 batches -> 40 ids, cap 6
    wide = AsyncLoopConfig(
        num_prompts_per_train_step=8, target_offpolicy_steps=1, windowed_fifo_batches=5
    )
    assert (wide.window_size, wide.max_offpolicy_steps) == (40, 6)


def test_async_loop_config_rejects_bad_windowed_fifo_batches() -> None:
    with pytest.raises(ValueError, match="windowed_fifo_batches"):
        AsyncLoopConfig(windowed_fifo_batches=0)
    with pytest.raises(TypeError, match="window_fraction"):
        AsyncLoopConfig(window_fraction=0.3)  # type: ignore[call-arg]


def _make_stub_rl_trainer(tmp_path):
    """Create an Controller with a minimal stub config (no Generator validation)."""
    from torchtitan.rl.observability import metrics as m

    class _StubRollouter:
        def __init__(self, *, max_rollouts_in_flight: int):
            self.max_rollouts_in_flight = max_rollouts_in_flight

        async def close(self):
            pass

    class _StubConfig:
        async_loop = AsyncLoopConfig()
        metrics = m.MetricsProcessor.Config()
        dump_folder = str(tmp_path)
        rollout_recorder = RolloutSampleRecorder.Config()
        hf_assets_path = "./tests/assets/tokenizer"
        # __init__ builds these too; stub them so construction does no real work.
        tokenizer = SimpleNamespace(
            build=lambda *, tokenizer_path: SimpleNamespace(eos_id=0)
        )
        vision_processor = None
        renderer = SimpleNamespace(
            build=lambda *, tokenizer, vision_processor: SimpleNamespace(
                get_stop_token_ids=lambda: []
            )
        )
        # __init__ reads generator.sampling (a dataclass, for asdict) and
        # generator.debug.seed; resolve_overrides is stubbed below.
        trainer = SimpleNamespace(model=None)
        generator = SimpleNamespace(
            model=None, sampling=SamplingConfig(), debug=SimpleNamespace(seed=None)
        )
        override = OverrideConfig()
        rollouter = SimpleNamespace(build=_StubRollouter)
        num_topk_logprobs = 0

        def to_dict(self):
            return {}

        def resolve_overrides(self) -> None:
            pass

        def maybe_log(self) -> None:
            pass

    return train.Controller(_StubConfig())


def test_main_shuts_down_after_success(monkeypatch):
    _FakeConfigLoader.config = _FakeConfig()
    _FakeController.instances = []
    monkeypatch.setattr(train, "ConfigLoader", _FakeConfigLoader)

    asyncio.run(train.main())

    trainer = _FakeController.instances[0]
    assert trainer.events == ["setup", "train", "close"]


def test_main_shuts_down_after_train_failure(monkeypatch):
    _FakeConfigLoader.config = _FakeConfig(fail_train=True)
    _FakeController.instances = []
    monkeypatch.setattr(train, "ConfigLoader", _FakeConfigLoader)

    with pytest.raises(RuntimeError, match="train failed"):
        asyncio.run(train.main())

    assert _FakeController.instances[0].events == ["setup", "train", "close"]


def test_main_shuts_down_after_setup_failure(monkeypatch):
    _FakeConfigLoader.config = _FakeConfig(fail_setup=True)
    _FakeController.instances = []
    monkeypatch.setattr(train, "ConfigLoader", _FakeConfigLoader)

    with pytest.raises(RuntimeError, match="setup failed"):
        asyncio.run(train.main())

    assert _FakeController.instances[0].events == ["setup", "close"]


def test_rl_trainer_shutdown_is_noop_before_meshes_spawn(tmp_path):
    trainer = _make_stub_rl_trainer(tmp_path)

    asyncio.run(trainer.close())

    assert trainer.trainer is None
    assert trainer.generator_router is None
    assert trainer.actor_system is None


def test_controller_builds_rollouter_with_training_rollouts_in_flight(tmp_path):
    controller = _make_stub_rl_trainer(tmp_path)

    # Default AsyncLoopConfig: (3 + 1) x 8 = 32 groups in flight, x 8 rollouts per group
    assert controller._rollouter.max_rollouts_in_flight == 256


def test_main_reraises_cancellation_after_shutdown(monkeypatch):
    """Signal-driven cancellation surfaces as ``CancelledError`` from the
    running task. Monarch delivers unhandled actor faults the same way, so
    ``main`` runs ``close`` and re-raises to exit nonzero."""
    _FakeConfigLoader.config = _FakeConfig(cancel_train=True)
    _FakeController.instances = []
    monkeypatch.setattr(train, "ConfigLoader", _FakeConfigLoader)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(train.main())

    assert _FakeController.instances[0].events == ["setup", "train", "close"]


def test_vllm_generator_does_not_touch_cuda_from_finalizer():
    assert "__del__" not in Generator.__dict__


class _StubEndpoint:
    def __init__(self, name, events, raises=False):
        self._name = name
        self._events = events
        self._raises = raises

    async def call(self):
        self._events.append(self._name)
        if self._raises:
            raise RuntimeError(f"{self._name} failed")


class _RouterCloseEndpoint:
    def __init__(self, router):
        self._router = router

    async def call_one(self):
        await self._router.close_generators()


class _StubRouterHandle:
    """Stands in for the router's actor-mesh handle, whose endpoints take adverbs."""

    def __init__(self, router):
        self.close_generators = _RouterCloseEndpoint(router)


class _StubActor:
    def __init__(self, name, events, raises=False):
        self.close = _StubEndpoint(name, events, raises)


def _service(actor) -> ServiceHandle:
    """A single-rank service: its all-ranks and rank-0 handles are the same actor."""
    return ServiceHandle(all_ranks=actor, rank0=actor)


def _trainer(actor) -> TrainerHandle:
    """A single-rank trainer: every handle is the same actor."""
    return TrainerHandle(all_ranks=actor, rank0=actor, by_dp_rank=[actor])


def _actor_system(
    *mesh_names, events, training_batch_builder_mesh_name=None
) -> MonarchActorSystem:
    """A Monarch actor system holding stub meshes: the router's, the trainer's, then
    one per generator behind its owner, and the training batch builder's if named."""
    actor_system = MonarchActorSystem(MonarchActorSystem.Config())
    meshes = [_StubMesh(name, events) for name in mesh_names]
    actor_system._router_mesh, actor_system._trainer_mesh = meshes[0], meshes[1]
    actor_system._generator_owners = [_StubOwner(mesh) for mesh in meshes[2:]]
    actor_system._generator_names = provisioning.generator_role_names(len(meshes) - 2)
    actor_system._generator_hosts = [None] * (len(meshes) - 2)
    if training_batch_builder_mesh_name is not None:
        actor_system._training_batch_builder_mesh = _StubMesh(
            training_batch_builder_mesh_name, events
        )
    return actor_system


class _StubMesh:
    def __init__(self, name, events):
        self._name = name
        self._events = events

    async def stop(self):
        self._events.append(self._name)


class _StubOwner:
    """Stands in for a `GeneratorOwnerActor`, which stops its generator's procs once."""

    def __init__(self, procs):
        self._procs = procs
        self.stop_procs = SimpleNamespace(call_one=self._stop_procs)

    async def _stop_procs(self):
        procs, self._procs = self._procs, None
        if procs is not None:
            await procs.stop()


def _set_generator_router(rl_trainer, generators):
    rl_trainer.generator_router = _StubRouterHandle(
        InterGeneratorRouter(
            InterGeneratorRouter.Config(),
            generators=[_service(generator) for generator in generators],
        )
    )


def test_shutdown_calls_actor_close_before_mesh_stop(tmp_path):
    events: list[str] = []
    rl_trainer = _make_stub_rl_trainer(tmp_path)
    rl_trainer.trainer = _trainer(_StubActor("trainer.close", events))

    async def close_rollouter():
        events.append("rollouter.close")

    rl_trainer._rollouter = SimpleNamespace(close=close_rollouter)
    _set_generator_router(rl_trainer, [_StubActor("generator.close", events)])
    rl_trainer.actor_system = _actor_system(
        "mesh.stop[router]",
        "mesh.stop[trainer]",
        "mesh.stop[generator]",
        events=events,
        training_batch_builder_mesh_name="mesh.stop[training_batch_builder]",
    )

    asyncio.run(rl_trainer.close())

    # Generators close before the rollouter, so their failed replies reach live workers.
    assert events == [
        "trainer.close",
        "generator.close",
        "rollouter.close",
        "mesh.stop[router]",
        "mesh.stop[training_batch_builder]",
        "mesh.stop[trainer]",
        "mesh.stop[generator]",
    ]
    # A second stop has nothing left to stop.
    asyncio.run(rl_trainer.actor_system.stop())
    assert len(events) == 7


def test_shutdown_closes_all_generators(tmp_path):
    events: list[str] = []
    rl_trainer = _make_stub_rl_trainer(tmp_path)
    rl_trainer.trainer = _trainer(_StubActor("trainer.close", events))
    _set_generator_router(
        rl_trainer,
        [
            _StubActor("generator[0].close", events),
            _StubActor("generator[1].close", events),
        ],
    )
    rl_trainer.actor_system = _actor_system(
        "mesh.stop[0]", "mesh.stop[1]", events=events
    )

    asyncio.run(rl_trainer.close())

    assert events == [
        "trainer.close",
        "generator[0].close",
        "generator[1].close",
        "mesh.stop[0]",
        "mesh.stop[1]",
    ]


def test_shutdown_continues_after_actor_close_failure(tmp_path):
    events: list[str] = []
    rl_trainer = _make_stub_rl_trainer(tmp_path)
    rl_trainer.trainer = _trainer(_StubActor("trainer.close", events, raises=True))
    _set_generator_router(rl_trainer, [_StubActor("generator.close", events)])
    rl_trainer.actor_system = _actor_system(
        "mesh.stop[0]", "mesh.stop[1]", events=events
    )

    asyncio.run(rl_trainer.close())

    # trainer.close raised, but every later step still ran.
    assert events == [
        "trainer.close",
        "generator.close",
        "mesh.stop[0]",
        "mesh.stop[1]",
    ]


def test_shutdown_continues_after_generator_close_failure(tmp_path):
    events: list[str] = []
    rl_trainer = _make_stub_rl_trainer(tmp_path)
    rl_trainer.trainer = _trainer(_StubActor("trainer.close", events))
    _set_generator_router(
        rl_trainer,
        [
            _StubActor("generator[0].close", events, raises=True),
            _StubActor("generator[1].close", events),
        ],
    )
    rl_trainer.actor_system = _actor_system(
        "mesh.stop[0]", "mesh.stop[1]", events=events
    )

    asyncio.run(rl_trainer.close())

    assert events == [
        "trainer.close",
        "generator[0].close",
        "generator[1].close",
        "mesh.stop[0]",
        "mesh.stop[1]",
    ]


class _FakeHostMesh:
    """Records the visible devices of each proc mesh spawned on it."""

    def __init__(self, num_hosts=1):
        self.num_hosts = num_hosts
        self.visible_devices = []

    def __len__(self):
        return self.num_hosts

    def spawn_procs(self, *, per_host, bootstrap, bootstrap_command):
        self.visible_devices.append(bootstrap_command[get_visible_devices_env_var()])


@pytest.fixture
def bootstrap_cmd_returns_env(monkeypatch):
    """`default_bootstrap_cmd().with_env(env)` returns `env` for `_FakeHostMesh`, and owners run in process."""
    for module in (provisioning, monarch_generator):
        monkeypatch.setattr(
            module,
            "default_bootstrap_cmd",
            lambda: SimpleNamespace(with_env=lambda env: env),
        )

    def spawn_in_process(name, actor_class, *args, **kwargs):
        return actor_class(*args, **kwargs)

    monkeypatch.setattr(
        provisioning, "this_proc", lambda: SimpleNamespace(spawn=spawn_in_process)
    )


def test_spawn_proc_mesh_gives_roles_sharing_a_host_mesh_disjoint_gpus(
    bootstrap_cmd_returns_env,
):
    """Roles on one host mesh get disjoint GPUs; another host mesh starts at GPU 0."""
    mesh_a, mesh_b = _FakeHostMesh(), _FakeHostMesh()

    provisioning.spawn_proc_mesh(
        trainer_world_size=2,
        per_generator_world_size=1,
        host_meshes=provisioning.HostMeshes(
            trainer=mesh_a,
            generators=[mesh_a, mesh_a, mesh_b, mesh_b, mesh_b, mesh_b],
            gpus_per_node=4,
        ),
        num_generators=6,
    )

    assert mesh_a.visible_devices == ["0,1", "2", "3"]
    assert mesh_b.visible_devices == ["0", "1", "2", "3"]


@pytest.mark.parametrize(
    "visible, expected",
    [
        (None, ["0,1", "2", "3"]),
        ("4,5,6,7", ["4,5", "6", "7"]),
        # A reordered mask places the trainer on GPUs 0,1,4,5.
        ("0,1,4,5,2,3,6,7", ["0,1", "4", "5"]),
    ],
)
def test_spawn_proc_mesh_on_this_host_follows_the_visible_devices_mask(
    bootstrap_cmd_returns_env, monkeypatch, visible, expected
):
    """Single-node mode hands out the controller's visible devices in their listed order."""
    host = _FakeHostMesh()
    monkeypatch.setattr(provisioning, "this_host", lambda: host)
    if visible is None:
        monkeypatch.delenv(get_visible_devices_env_var(), raising=False)
        monkeypatch.setattr(torch.accelerator, "device_count", lambda: 4)
    else:
        monkeypatch.setenv(get_visible_devices_env_var(), visible)

    provisioning.spawn_proc_mesh(
        trainer_world_size=2, per_generator_world_size=1, num_generators=2
    )

    assert host.visible_devices == expected


@pytest.mark.parametrize(
    "visible, match",
    [
        ("4,5", r"needs 4 GPUs, but only 2 are visible \(.*='4,5'\)"),
        # An empty mask means the controller sees no GPUs, not "use 0 .. n-1".
        ("", r"needs 4 GPUs, but only 0 are visible \(.*=''\)"),
        # No mask on a host that has lost a GPU: 3 exist, not 0 .. 3.
        (None, r"needs 4 GPUs, but only 3 are visible \(.*=None\)"),
    ],
)
def test_spawn_proc_mesh_on_this_host_needs_enough_visible_devices(
    bootstrap_cmd_returns_env, monkeypatch, visible, match
):
    host = _FakeHostMesh()
    monkeypatch.setattr(provisioning, "this_host", lambda: host)
    if visible is None:
        monkeypatch.delenv(get_visible_devices_env_var(), raising=False)
        monkeypatch.setattr(torch.accelerator, "device_count", lambda: 3)
    else:
        monkeypatch.setenv(get_visible_devices_env_var(), visible)

    with pytest.raises(ValueError, match=match):
        provisioning.spawn_proc_mesh(
            trainer_world_size=2, per_generator_world_size=1, num_generators=2
        )
    assert host.visible_devices == []


@pytest.mark.parametrize(
    "num_hosts, layout, match",
    [
        (1, "AAABBB", "need 5 GPUs per host, but gpus_per_node is 4"),
        (2, "AABBBB", r"generator0 world size \(1\) .* host count \(2\)"),
    ],
)
def test_spawn_proc_mesh_checks_gpus_per_host_before_spawning(
    bootstrap_cmd_returns_env, num_hosts, layout, match
):
    """Roles that don't fit their host mesh raise before any proc mesh is spawned."""
    meshes = {"A": _FakeHostMesh(num_hosts), "B": _FakeHostMesh(num_hosts)}

    with pytest.raises(ValueError, match=match):
        provisioning.spawn_proc_mesh(
            trainer_world_size=2,
            per_generator_world_size=1,
            host_meshes=provisioning.HostMeshes(
                trainer=meshes["A"],
                generators=[meshes[name] for name in layout],
                gpus_per_node=4,
            ),
            num_generators=len(layout),
        )

    assert all(mesh.visible_devices == [] for mesh in meshes.values())


class _MarkerWorker(BaseRolloutWorker):
    """Its `close` leaves a file: the test can't read a worker process's memory."""

    def __init__(self, marker_dir: str) -> None:
        # No rubric or advantage estimator: this worker never scores.
        self.marker_dir = marker_dir

    async def setup_async(self, **kwargs) -> None:
        pass

    async def run_group(self, *, group_id: int, **kwargs) -> RolloutGroup:
        return RolloutGroup(group_id=group_id, rollouts=[])

    async def close(self) -> None:
        pathlib.Path(self.marker_dir, f"closed-{os.getpid()}").touch()


class _MarkerWorkerConfig:
    def __init__(self, marker_dir: str) -> None:
        self.marker_dir = marker_dir

    def build(self) -> _MarkerWorker:
        return _MarkerWorker(self.marker_dir)


def test_the_close_endpoint_reaches_each_worker_process(tmp_path):
    """Before `setup_async` builds the workers, as after a failed setup, `close` has nothing to close
    and returns. After it, `close` reaches each worker process."""

    async def run():
        system = MonarchActorSystem(MonarchActorSystem.Config())
        # The worker processes can't import this test module, so ship the fakes by value.
        cloudpickle.register_pickle_by_value(sys.modules[__name__])
        try:
            workers = await system.spawn_rollout_workers(
                _MarkerWorkerConfig(str(tmp_path)),
                num_workers=2,
                num_threads=1,
            )
            await workers.close.call()
            assert list(tmp_path.glob("closed-*")) == []

            await workers.setup_async.call(
                tokenizer_config=None, renderer_config=None, hf_assets_path=""
            )
            await workers.close.call()
            await system.stop_rollout_workers()
        finally:
            cloudpickle.unregister_pickle_by_value(sys.modules[__name__])

    asyncio.run(run())
    assert len(list(tmp_path.glob("closed-*"))) == 2


def test_monarch_actor_system_provisions_meshes_and_owners_first(monkeypatch):
    """`provision` spawns GPU meshes and owners, then CPU procs, then sets up torch elastic on the trainer's mesh."""
    events: list[str] = []

    def spawn_proc_mesh(trainer_world_size, per_generator_world_size, **kwargs):
        events.append(
            f"gpu meshes {trainer_world_size}+"
            f"{kwargs['num_generators']}x{per_generator_world_size} "
            f"on {kwargs['host_meshes']}"
        )
        return "trainer_mesh", ["generator_owner_0", "generator_owner_1"]

    async def setup_torch_elastic_env(mesh):
        events.append(f"torch elastic {mesh}")

    monkeypatch.setattr(monarch_system, "spawn_proc_mesh", spawn_proc_mesh)
    monkeypatch.setattr(
        monarch_system,
        "spawn_cpu_procs",
        lambda num_procs: events.append(f"cpu procs {num_procs}") or "cpu_mesh",
    )
    monkeypatch.setattr(
        monarch_system, "setup_torch_elastic_env", setup_torch_elastic_env
    )
    actor_system = MonarchActorSystem.Config().build(host_meshes="host_meshes")

    asyncio.run(
        actor_system.provision(
            trainer_parallelism=ParallelismConfig(data_parallel_shard_degree=2),
            generator_parallelism=InferenceParallelismConfig(tensor_parallel_degree=2),
            num_generators=2,
        )
    )

    assert events == [
        "gpu meshes 2+2x2 on host_meshes",
        "cpu procs 1",
        "cpu procs 1",
        "torch elastic trainer_mesh",
    ]


class _FakeTrainerRanks:
    """A trainer actor mesh of ranks laid out as (pp, dp, cp_tp); ``get_dp_rank``
    reports ``reported_dp_ranks`` for those ranks."""

    def __init__(self, reported_dp_ranks: list[int], ranks: list[int] | None = None):
        self.reported_dp_ranks = reported_dp_ranks
        self.ranks = list(range(len(reported_dp_ranks))) if ranks is None else ranks
        self.get_dp_rank = SimpleNamespace(call=self._get_dp_rank)

    async def _get_dp_rank(self):
        return {rank: self.reported_dp_ranks[rank] for rank in self.ranks}

    def flatten(self, name):
        return self

    def split(self, *, rank, pp, dp):
        self.pp_degree = pp
        self.dp_degree = dp
        return self

    def slice(self, *, rank=None, dp=None):
        if rank is not None:
            return _FakeTrainerRanks(self.reported_dp_ranks, [self.ranks[rank]])
        num_ranks_per_stage = len(self.ranks) // self.pp_degree
        num_ranks_per_dp_rank = num_ranks_per_stage // self.dp_degree
        ranks_at_dp_rank = []
        for stage in range(self.pp_degree):
            start = stage * num_ranks_per_stage + dp * num_ranks_per_dp_rank
            ranks_at_dp_rank.extend(self.ranks[start : start + num_ranks_per_dp_rank])
        return _FakeTrainerRanks(self.reported_dp_ranks, ranks_at_dp_rank)


def _spawn_trainer(
    trainer_ranks: _FakeTrainerRanks, *, dp_degree: int, pp_degree: int = 1
):
    actor_system = MonarchActorSystem(MonarchActorSystem.Config())
    actor_system._trainer_mesh = SimpleNamespace(
        spawn=lambda name, actor_cls, config, **kwargs: trainer_ranks
    )
    trainer_config = SimpleNamespace(
        parallelism=SimpleNamespace(pipeline_parallel_degree=pp_degree)
    )
    return asyncio.run(actor_system.spawn_trainer(trainer_config, dp_degree=dp_degree))


def test_monarch_actor_system_groups_trainer_ranks_by_dp_rank():
    """DP degree 2, cp * tp = 2: ranks 0, 1 are DP rank 0 and ranks 2, 3 DP rank 1."""
    trainer = _spawn_trainer(_FakeTrainerRanks([0, 0, 1, 1]), dp_degree=2)

    assert [handle.ranks for handle in trainer.by_dp_rank] == [[0, 1], [2, 3]]
    assert trainer.rank0.ranks == [0]


def test_monarch_actor_system_spans_pipeline_stages_per_dp_rank():
    """PP degree 2, DP degree 2, cp * tp = 1: each pipeline stage holds one rank
    per DP rank, so DP rank 0 is ranks 0 and 2."""
    trainer = _spawn_trainer(_FakeTrainerRanks([0, 1, 0, 1]), dp_degree=2, pp_degree=2)

    assert [handle.ranks for handle in trainer.by_dp_rank] == [[0, 2], [1, 3]]


def test_monarch_actor_system_rejects_a_trainer_not_laid_out_as_dp_cp_tp():
    with pytest.raises(RuntimeError, match="DP rank 0 report DP ranks"):
        _spawn_trainer(_FakeTrainerRanks([0, 1, 0, 1]), dp_degree=2)


def _without_times(messages) -> list[str]:
    """``messages`` with each one's first time, such as ``in 0.0s``, as ``<t>``."""
    return [re.sub(r"\d+\.\ds", "<t>", message, count=1) for message in messages]


def test_stop_logs_name_each_gpu_mesh_by_the_rank_0_host_its_setup_returned(
    monkeypatch, caplog
):
    """Each generator's spawn and stop name the host its spawn returned, and the trainer's the host its setup did."""
    events: list[str] = []
    router_mesh = _StubMesh("router", events)
    router_mesh.spawn = lambda *args, **kwargs: None
    cpu_meshes = iter([router_mesh, _StubMesh("training batch builder", events)])
    owners = [_StubOwner(_StubMesh(f"generator[{i}]", events)) for i in range(2)]

    def spawn_on(rank0_host):
        async def spawn_generator(name, *, config):
            return ServiceHandle(all_ranks=name, rank0=name), rank0_host

        return SimpleNamespace(call_one=spawn_generator)

    for index, owner in enumerate(owners):
        owner.spawn_generator = spawn_on(f"host-{index}")

    async def setup_torch_elastic_env(mesh):
        return "host-t"

    monkeypatch.setattr(
        monarch_system,
        "spawn_proc_mesh",
        lambda *args, **kwargs: (_StubMesh("trainer", events), owners),
    )
    monkeypatch.setattr(
        monarch_system, "spawn_cpu_procs", lambda num_procs: next(cpu_meshes)
    )
    monkeypatch.setattr(
        monarch_system, "setup_torch_elastic_env", setup_torch_elastic_env
    )
    actor_system = MonarchActorSystem(MonarchActorSystem.Config())

    async def run():
        await actor_system.provision(
            trainer_parallelism=ParallelismConfig(),
            generator_parallelism=InferenceParallelismConfig(),
            num_generators=2,
        )
        await actor_system.spawn_generator_router(
            InterGeneratorRouter.Config(), generator_config=None
        )
        await actor_system.stop()

    with caplog.at_level(logging.INFO, logger="torchtitan.rl.actors.monarch.system"):
        asyncio.run(asyncio.wait_for(run(), timeout=5))

    assert _without_times(caplog.messages) == [
        "Spawned generator_0 (rank 0 on host-0) in <t>",
        "Spawned generator_1 (rank 0 on host-1) in <t>",
        "Stopped router in <t>",
        "Stopped training batch builder in <t>",
        "Stopped trainer (rank 0 on host-t) in <t>",
        "Stopped generator_0 (rank 0 on host-0) in <t>",
        "Stopped generator_1 (rank 0 on host-1) in <t>",
    ]


def test_stop_stops_everything_at_once_and_logs_each_failure_as_it_happens(caplog):
    """Generator 1's failure logs while the trainer's stop waits on it, and generator 2's cancel ends no other stop."""
    events: list[str] = []
    actor_system = _actor_system(
        "mesh.stop[router]", "mesh.stop[trainer]", events=events
    )
    generator_stop_started = asyncio.Event()
    logged_before_the_trainer_stopped: list[str] = []

    async def trainer_stop():
        await generator_stop_started.wait()
        await asyncio.sleep(0)
        logged_before_the_trainer_stopped.extend(r.getMessage() for r in caplog.records)
        raise RuntimeError("stop failed")

    async def first_stop():
        events.append("generator[0] stopped")

    async def second_stop():
        generator_stop_started.set()
        raise RuntimeError("stop failed")

    async def cancelled_stop():
        raise asyncio.CancelledError

    actor_system._trainer_mesh = SimpleNamespace(stop=trainer_stop)
    actor_system._generator_owners = [
        SimpleNamespace(stop_procs=SimpleNamespace(call_one=stop))
        for stop in (first_stop, second_stop, cancelled_stop)
    ]
    actor_system._generator_names = ["generator_0", "generator_1", "generator_2"]
    actor_system._generator_hosts = [None, None, None]
    # Teardown stops each generator through `stop_generator`, whose timeout bounds it.
    stop_generator, stopped = actor_system.stop_generator, []

    def record_stop(index):
        stopped.append(index)
        return stop_generator(index)

    actor_system.stop_generator = record_stop

    with caplog.at_level(logging.INFO, logger="torchtitan.rl.actors.monarch.system"):
        asyncio.run(asyncio.wait_for(actor_system.stop(), timeout=5))

    assert stopped == [0, 1, 2]
    assert events == ["mesh.stop[router]", "generator[0] stopped"]
    assert _without_times(logged_before_the_trainer_stopped) == [
        "Stopped router in <t>",
        "Stopped generator_0 in <t>",
        "Stopping generator_1 failed after <t>",
        "Stopping generator_2 cancelled after <t>",
    ]
    assert _without_times(caplog.messages) == [
        "Stopped router in <t>",
        "Stopped generator_0 in <t>",
        "Stopping generator_1 failed after <t>",
        "Stopping generator_2 cancelled after <t>",
        "Stopping trainer failed after <t>",
    ]


def test_stop_generator_times_out_a_stop_that_never_returns(monkeypatch, caplog):
    """The stop fails at its bound, 0.01s here, and logs that failure with its time and that bound once."""
    monkeypatch.setattr(monarch_system, "_STOP_TIMEOUT_S", 0.01)
    actor_system = MonarchActorSystem(MonarchActorSystem.Config())

    async def never_returns():
        await asyncio.Event().wait()

    actor_system._generator_owners = [
        SimpleNamespace(stop_procs=SimpleNamespace(call_one=never_returns))
    ]
    actor_system._generator_names, actor_system._generator_hosts = ["generator"], [None]

    async def run():
        stop = asyncio.create_task(actor_system.stop_generator(0))
        await asyncio.wait({stop}, timeout=5)
        assert isinstance(stop.exception(), TimeoutError)

    with caplog.at_level(logging.INFO, logger="torchtitan.rl.actors.monarch.system"):
        asyncio.run(run())
    assert _without_times(caplog.messages) == [
        "Stopping generator failed after <t> (limit 0.0s)"
    ]


class _StubGenerator:
    """One generator's actors: report a layout and record each transport connect."""

    def __init__(self, name, events):
        self._name = name
        self._events = events
        self.model_state_dict_layout = SimpleNamespace(call=self._layout)
        self.connect_model_state_dict_transport = SimpleNamespace(call=self._connect)

    async def _layout(self):
        return {0: "layout"}

    async def _connect(self, config, *, trainer_sources, generator_index):
        self._events.append(
            ("connect", self._name, config, trainer_sources, generator_index)
        )


class _StubSpawningOwner:
    """Stands in for owner `index`, whose `spawn_generator` records the index and what it spawns."""

    def __init__(self, events, index):
        self._events = events
        self._index = index
        self.spawn_generator = SimpleNamespace(call_one=self._spawn_generator)

    async def _spawn_generator(self, name, *, config, **kwargs):
        self._events.append(("spawn", self._index, name, config, kwargs))
        generator = _StubGenerator(name, self._events)
        return (
            ServiceHandle(all_ranks=generator, rank0=generator),
            f"host-{self._index}",
        )


def test_restart_generator_replays_the_generator_config_and_sources_of_setup(
    monkeypatch, caplog
):
    """A restart spawns on its owner with setup's config, connects to setup's sources, and logs its time."""
    events: list[tuple] = []
    actor_system = MonarchActorSystem(MonarchActorSystem.Config())
    actor_system._generator_owners = [
        _StubSpawningOwner(events, index) for index in range(2)
    ]
    actor_system._generator_names = ["generator_0", "generator_1"]
    actor_system._generator_hosts = [None, None]
    actor_system._router_mesh = SimpleNamespace(spawn=lambda *args, **kwargs: None)

    async def register_model_state_dict_source(config, *, generator_rank_layouts):
        return {0: "trainer source"}

    actor_system._trainer = SimpleNamespace(
        register_model_state_dict_source=SimpleNamespace(
            call=register_model_state_dict_source
        )
    )
    monkeypatch.setattr(monarch_system, "shared_rank_layouts", lambda layouts: None)

    async def run():
        await actor_system.spawn_generator_router(
            InterGeneratorRouter.Config(),
            generator_config="generator config",
            max_num_seqs=4,
        )
        await actor_system.initialize_model_state_dict_transport("transport config")
        events.clear()
        return await actor_system.restart_generator(
            GeneratorIncarnation(index=1, incarnation=2)
        )

    with caplog.at_level(logging.INFO, logger="torchtitan.rl.actors.monarch.system"):
        handle = asyncio.run(run())

    restarts = [m for m in caplog.messages if m.startswith("Restart")]
    assert _without_times(restarts) == [
        "Restarted generator_1_r2 (rank 0 on host-1) in <t>"
    ]
    # Setup logs once how long it took, which sizes each restart's limit.
    setups = [m for m in caplog.messages if m.startswith("Generator setup took")]
    assert _without_times(setups) == ["Generator setup took <t>"]
    assert events == [
        ("spawn", 1, "generator_1_r2", "generator config", {"max_num_seqs": 4}),
        ("connect", "generator_1_r2", "transport config", ["trainer source"], 1),
    ]
    assert handle.all_ranks._name == "generator_1_r2"


@pytest.mark.parametrize("stuck_step", ["spawn", "connect"])
def test_restart_generator_times_out_a_restart_that_never_returns(
    stuck_step, monkeypatch, caplog
):
    """A restart whose spawn or transport connect never returns fails at its bound, 0.01s here, and logs it with
    that bound."""
    monkeypatch.setattr(monarch_system, "_MIN_RESTART_TIMEOUT_S", 0.01)
    actor_system = MonarchActorSystem(MonarchActorSystem.Config())
    actor_system._model_state_dict_transport = "transport config"

    async def never_returns(*args, **kwargs):
        await asyncio.Event().wait()

    async def spawn_generator(name, **kwargs):
        if stuck_step == "spawn":
            await never_returns()
        generator = SimpleNamespace(
            connect_model_state_dict_transport=SimpleNamespace(call=never_returns)
        )
        return ServiceHandle(all_ranks=generator, rank0=generator), "host-0"

    actor_system._generator_owners = [
        SimpleNamespace(spawn_generator=SimpleNamespace(call_one=spawn_generator))
    ]
    actor_system._generator_names, actor_system._generator_hosts = ["generator"], [None]

    async def run():
        restart = asyncio.create_task(
            actor_system.restart_generator(GeneratorIncarnation(index=0, incarnation=1))
        )
        await asyncio.wait({restart}, timeout=5)
        assert restart.done()
        assert isinstance(restart.exception(), TimeoutError)

    with caplog.at_level(logging.INFO, logger="torchtitan.rl.actors.monarch.system"):
        asyncio.run(run())
    assert _without_times(caplog.messages) == [
        "Restarting generator_0_r1 failed after <t> (limit 0.0s)"
    ]
