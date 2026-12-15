# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The Monarch actor system: the RL services as Monarch actors on this host."""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import torchstore as ts
from monarch.actor import ProcMesh

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.actors.monarch.errors import is_generator_unavailable
from torchtitan.rl.actors.monarch.provisioning import (
    compute_generator_world_size,
    compute_trainer_world_size,
    generator_role_names,
    HostMeshes,
    shutdown,
    spawn_cpu_procs,
    spawn_proc_mesh,
)
from torchtitan.rl.actors.monarch.rollout_worker import RolloutWorkerActor
from torchtitan.rl.actors.monarch.router import InterGeneratorRouterActor
from torchtitan.rl.actors.monarch.torch_elastic import setup_torch_elastic_env
from torchtitan.rl.actors.monarch.trainer import TrainerActor
from torchtitan.rl.actors.monarch.training_batch_builder import (
    TrainingBatchBuilderActor,
)
from torchtitan.rl.actors.system import (
    ActorSystem,
    GeneratorIncarnation,
    ServiceHandle,
    TrainerHandle,
)
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.transport.model_state_dict import (
    ModelStateDictTransport,
    shared_rank_layouts,
    TrainerSource,
)

logger = logging.getLogger(__name__)

# About 3x the slowest stop measured on 8 GPUs, 21s for a frozen process that Monarch kills after two 10s waits.
_STOP_TIMEOUT_S = 60.0

# A restart repeats its generator's spawn and connect, so it gets 3x setup's time from the generator spawns to the last
# connect, which errs long, and at least 60s, since setup's time leaves out the proc bootstrap a restart repeats.
_RESTART_SETUP_MULTIPLE = 3
_MIN_RESTART_TIMEOUT_S = 60.0


_T = TypeVar("_T")


def _on_rank0_host(name: str, rank0_host: str | None) -> str:
    """How logs name a GPU mesh, ``trainer (rank 0 on host-a)``, or by ``name`` alone until its torch elastic setup
    returns that host."""
    return name if rank0_host is None else f"{name} (rank 0 on {rank0_host})"


async def _logged(
    done: str,
    doing: str,
    name: Callable[[], str],
    call: Awaitable[_T],
    *,
    timeout_s: float | None = None,
) -> _T:
    """Await ``call``, within ``timeout_s`` if set, and log its time and outcome under ``name()``, read once it ends:
    ``Stopped x in 1.0s``, or ``Stopping x failed after 1.0s`` with its traceback and ``(limit 1.0s)`` if it timed
    out, or ``Stopping x cancelled after``."""
    start = time.monotonic()
    try:
        async with asyncio.timeout(timeout_s):
            result = await call
    except asyncio.CancelledError:
        logger.info(
            "%s %s cancelled after %.1fs", doing, name(), time.monotonic() - start
        )
        raise
    except Exception as error:
        limit = (
            f" (limit {timeout_s:.1f}s)"
            if timeout_s is not None and isinstance(error, TimeoutError)
            else ""
        )
        logger.exception(
            "%s %s failed after %.1fs%s", doing, name(), time.monotonic() - start, limit
        )
        raise
    logger.info("%s %s in %.1fs", done, name(), time.monotonic() - start)
    return result


class MonarchActorSystem(ActorSystem):
    """Runs the RL services as Monarch actors on proc meshes.

    The trainer and each generator get their own GPU proc mesh: on this host,
    partitioned with ``CUDA_VISIBLE_DEVICES``, or on the ``host_meshes`` a
    launcher passes in (e.g. ``MonarchControllerWithLauncher`` in
    ``launcher/base.py``, with the hosts of a submitted job). The router, the
    training batch builder and the rollout worker pool get CPU procs on this host.
    Each generator's mesh is spawned and stopped by its own owner actor on this process.

    Example: a ``Controller`` subclass that allocated its hosts as
    ``self.host_meshes``::

        async def _build_actor_system(self) -> MonarchActorSystem:
            return self.config.actor_system.build(host_meshes=self.host_meshes)
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ActorSystem.Config):
        pass

    def __init__(
        self,
        config: Config,
        *,
        host_meshes: HostMeshes | None = None,
    ):
        self.config = config
        self._host_meshes = host_meshes
        self._trainer_mesh: ProcMesh | None = None
        self._generator_owners: list[Any] = []
        self._router_mesh: ProcMesh | None = None
        self._training_batch_builder_mesh: ProcMesh | None = None
        self._rollout_worker_mesh: ProcMesh | None = None
        self._trainer: Any | None = None
        self._generators: list[ServiceHandle] = []
        # How logs name the trainer and each generator slot: its actor name, then rank 0's hostname once torch elastic
        # setup returns it. A restart replaces its slot's name.
        self._trainer_host: str | None = None
        self._generator_names: list[str] = []
        self._generator_hosts: list[str | None] = []
        # What `restart_generator` replays, saved by the setup calls that receive it.
        self._generator_config: Generator.Config | None = None
        self._generator_kwargs: dict[str, Any] = {}
        self._model_state_dict_transport: ModelStateDictTransport.Config | None = None
        self._trainer_sources: list[TrainerSource] = []
        # A restart's bound, 3x setup's time from the start of the generator spawns to the end of the last transport
        # connect, including what the controller sets up in between.
        self._generators_spawned_at_s = 0.0
        self._restart_timeout_s = _MIN_RESTART_TIMEOUT_S

    async def provision(
        self,
        *,
        trainer_parallelism: ParallelismConfig,
        generator_parallelism: InferenceParallelismConfig,
        num_generators: int,
    ) -> None:
        self._trainer_mesh, self._generator_owners = spawn_proc_mesh(
            compute_trainer_world_size(trainer_parallelism),
            compute_generator_world_size(generator_parallelism),
            host_meshes=self._host_meshes,
            num_generators=num_generators,
        )
        self._generator_names = generator_role_names(num_generators)
        self._generator_hosts = [None] * num_generators
        # One process, so the router is a singleton and every caller reaches
        # it with `call_one`. It gets its own mesh rather than sharing the
        # controller's process so routing does not contend with the training
        # loop for the controller's GIL.
        self._router_mesh = spawn_cpu_procs(1)
        # Same for the training batch builder: build + pack would contend for the controller's GIL.
        # It drops its own buffers (maybe_release_oldest_batch): the owner pool lives in that process.
        self._training_batch_builder_mesh = spawn_cpu_procs(1)

        self._trainer_host = await setup_torch_elastic_env(self._trainer_mesh)

    async def spawn_trainer(
        self, config: Trainer.Config, *, dp_degree: int, **kwargs: Any
    ) -> TrainerHandle:
        assert self._trainer_mesh is not None, "provision before spawning"
        trainer = self._trainer_mesh.spawn("trainer", TrainerActor, config, **kwargs)
        self._trainer = trainer
        # Torch ranks follow this mesh's order and the trainer lays them out as
        # (pp, dp, cp, tp), so each DP rank owns cp * tp consecutive ranks in
        # every pipeline stage.
        trainer_pp_dp_cp_tp = trainer.flatten("rank").split(
            rank=("pp", "dp", "cp_tp"),
            pp=config.parallelism.pipeline_parallel_degree,
            dp=dp_degree,
        )
        trainer_by_dp_rank = [
            trainer_pp_dp_cp_tp.slice(dp=dp_rank) for dp_rank in range(dp_degree)
        ]
        # Check that layout once: if it drifts, one TP group's ranks get different columns.
        for dp_rank, trainer_at_dp_rank in enumerate(trainer_by_dp_rank):
            reported_dp_ranks = list(
                (await trainer_at_dp_rank.get_dp_rank.call()).values()
            )
            if set(reported_dp_ranks) != {dp_rank}:
                raise RuntimeError(
                    f"Trainer ranks at DP rank {dp_rank} report DP ranks "
                    f"{reported_dp_ranks}; the actor system assumes the trainer orders "
                    "ranks as (pp, dp, cp, tp)."
                )
        return TrainerHandle(
            all_ranks=trainer,
            rank0=trainer.flatten("rank").slice(rank=0),
            by_dp_rank=trainer_by_dp_rank,
        )

    async def spawn_generator_router(
        self,
        config: InterGeneratorRouter.Config,
        *,
        generator_config: Generator.Config,
        **generator_kwargs: Any,
    ) -> Any:
        assert self._router_mesh is not None, "provision before spawning"
        self._generator_config = generator_config
        self._generator_kwargs = generator_kwargs
        self._generators_spawned_at_s = time.monotonic()

        async def spawn(index: int, owner: Any) -> ServiceHandle:
            handle, rank0_host = await owner.spawn_generator.call_one(
                self._generator_names[index],
                config=generator_config,
                **generator_kwargs,
            )
            self._generator_hosts[index] = rank0_host
            return handle

        self._generators = list(
            await asyncio.gather(
                *(
                    _logged(
                        "Spawned",
                        "Spawning",
                        functools.partial(self._generator_label, index),
                        spawn(index, owner),
                    )
                    for index, owner in enumerate(self._generator_owners)
                )
            )
        )
        return self._router_mesh.spawn(
            "generator_router",
            InterGeneratorRouterActor,
            config,
            generators=self._generators,
        )

    async def spawn_training_batch_builder(
        self, config: TrainingBatchBuilder.Config, **kwargs: Any
    ) -> Any:
        assert (
            self._training_batch_builder_mesh is not None
        ), "provision before spawning"
        return self._training_batch_builder_mesh.spawn(
            "training_batch_builder", TrainingBatchBuilderActor, config, **kwargs
        )

    async def spawn_rollout_workers(
        self,
        config: BaseRolloutWorker.Config,
        *,
        num_workers: int,
        num_threads: int,
    ) -> Any:
        self._rollout_worker_mesh = spawn_cpu_procs(num_workers)
        return self._rollout_worker_mesh.spawn(
            "rollout_worker",
            RolloutWorkerActor,
            worker_config=config,
            num_threads=num_threads,
            structured_logger_init_fn=sl.get_structured_logger_subprocess_init_fn(),
        )

    async def stop_rollout_workers(self) -> None:
        worker_mesh = self._rollout_worker_mesh
        self._rollout_worker_mesh = None
        if worker_mesh is not None:
            await worker_mesh.stop()

    async def initialize_torchstore(self) -> None:
        # StorageVolumes are spawned on the trainer mesh so they are colocated
        # with the weight source for faster data access in the non-RDMA path.
        # https://github.com/meta-pytorch/torchstore
        await ts.initialize(
            mesh=self._trainer_mesh,
            strategy=ts.TorchStoreStrategy(),
            client_type=ts.ClientType.ROUTING,
        )
        # TorchStore clients are cached per process. Initialize every actor
        # rank before the role-less state-dict APIs use that cache.
        assert self._trainer is not None, "spawn the trainer first"
        await asyncio.gather(
            self._trainer.initialize_torchstore_client.call(),
            *(
                generator.all_ranks.initialize_torchstore_client.call(
                    requester_index=requester_index
                )
                for requester_index, generator in enumerate(self._generators)
            ),
        )

    async def initialize_model_state_dict_transport(
        self, config: ModelStateDictTransport.Config
    ) -> None:
        assert self._trainer is not None, "spawn the trainer first"
        results = await asyncio.gather(
            *(
                generator.all_ranks.model_state_dict_layout.call()
                for generator in self._generators
            )
        )
        generator_rank_layouts = shared_rank_layouts(
            [list(r.values()) for r in results]
        )
        self._model_state_dict_transport = config
        self._trainer_sources = list(
            (
                await self._trainer.register_model_state_dict_source.call(
                    config, generator_rank_layouts=generator_rank_layouts
                )
            ).values()
        )
        await asyncio.gather(
            *(
                generator.all_ranks.connect_model_state_dict_transport.call(
                    config,
                    trainer_sources=self._trainer_sources,
                    generator_index=generator_index,
                )
                for generator_index, generator in enumerate(self._generators)
            )
        )
        setup_s = time.monotonic() - self._generators_spawned_at_s
        self._restart_timeout_s = max(
            _MIN_RESTART_TIMEOUT_S, _RESTART_SETUP_MULTIPLE * setup_s
        )
        logger.info("Generator setup took %.1fs", setup_s)

    # The function itself, not a wrapper, so a shipped `GenerateFn` pickles a reference to errors.py.
    is_generator_unavailable = staticmethod(is_generator_unavailable)

    def _generator_label(self, index: int) -> str:
        """How logs name generator ``index``: its slot's current actor name and rank 0's host."""
        return _on_rank0_host(
            self._generator_names[index], self._generator_hosts[index]
        )

    async def stop_generator(self, index: int) -> None:
        await _logged(
            "Stopped",
            "Stopping",
            functools.partial(self._generator_label, index),
            self._generator_owners[index].stop_procs.call_one(),
            timeout_s=_STOP_TIMEOUT_S,
        )

    async def restart_generator(self, generator: GeneratorIncarnation) -> ServiceHandle:
        # Set first, so a stop of whatever this restart spawns names it. It runs on setup's hosts and GPUs.
        self._generator_names[generator.index] = str(generator)

        owner = self._generator_owners[generator.index]

        async def respawn() -> ServiceHandle:
            assert (
                self._model_state_dict_transport is not None
            ), "generator fault tolerance requires model_state_dict_transport"
            handle, _ = await owner.spawn_generator.call_one(
                str(generator), config=self._generator_config, **self._generator_kwargs
            )
            # The same config on the same hosts gives the layout the trainer's sources were built for.
            await handle.all_ranks.connect_model_state_dict_transport.call(
                self._model_state_dict_transport,
                trainer_sources=self._trainer_sources,
                generator_index=generator.index,
            )
            return handle

        return await _logged(
            "Restarted",
            "Restarting",
            functools.partial(self._generator_label, generator.index),
            respawn(),
            timeout_s=self._restart_timeout_s,
        )

    async def stop(self) -> None:
        stops = [
            (functools.partial(_on_rank0_host, name, host), mesh.stop())
            for name, host, mesh in (
                ("router", None, self._router_mesh),
                ("training batch builder", None, self._training_batch_builder_mesh),
                ("trainer", self._trainer_host, self._trainer_mesh),
            )
            if mesh is not None
        ]
        self._router_mesh, self._training_batch_builder_mesh = None, None
        self._trainer_mesh = None
        self._trainer, self._generators = None, []
        self._generator_config, self._generator_kwargs = None, {}
        self._model_state_dict_transport, self._trainer_sources = None, []
        # At once, and safe to repeat: the meshes are cleared above and each owner stops its procs once. A generator
        # stop the scheduler gave up on can still be in flight, and the owner's repeat stop waits on it.
        await asyncio.gather(
            *(_logged("Stopped", "Stopping", name, stop) for name, stop in stops),
            *(
                self.stop_generator(index)
                for index in range(len(self._generator_owners))
            ),
            return_exceptions=True,
        )

    def shutdown(self) -> None:
        shutdown()
