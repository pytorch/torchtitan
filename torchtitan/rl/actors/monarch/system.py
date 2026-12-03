# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The Monarch actor system: the RL services as Monarch actors on this host."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import torchstore as ts
from monarch.actor import (
    ActorError,
    concurrent_endpoint,
    MeshFailure,
    ProcMesh,
    this_proc,
)
from monarch.rdma import get_rdma_backend

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.actors.monarch.batcher import BatcherActor
from torchtitan.rl.actors.monarch.generator import GeneratorActor
from torchtitan.rl.actors.monarch.provisioning import (
    compute_generator_world_size,
    compute_trainer_world_size,
    generator_role_names,
    HostMeshes,
    RolePlacement,
    shutdown,
    spawn_cpu_procs,
    spawn_proc_mesh,
)
from torchtitan.rl.actors.monarch.rollout_worker import RolloutWorkerActor
from torchtitan.rl.actors.monarch.router import InterGeneratorRouterActor
from torchtitan.rl.actors.monarch.torch_elastic import setup_torch_elastic_env
from torchtitan.rl.actors.monarch.trainer import TrainerActor
from torchtitan.rl.actors.system import (
    ActorSystem,
    GeneratorIncarnation,
    ServiceHandle,
    TrainerHandle,
)
from torchtitan.rl.generator.engine_loop import GeneratorUnavailableError
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.trainer.batcher import Batcher
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.transport.model_state_dict import (
    ModelStateDictTransport,
    shared_rank_layouts,
)

logger = logging.getLogger(__name__)


class _GeneratorOwnerActor(Actor):
    """Spawns and stops one generator's procs from the controller's proc, so Monarch reports
    their failures to this actor."""

    def __init__(
        self, placement: RolePlacement, *, generator: GeneratorIncarnation
    ) -> None:
        self._procs = placement.spawn_procs()
        self._generator = generator
        # With fault tolerance on, the router this actor reports the generator's failures to.
        self._router: Any | None = None
        self._stopped = False

    @concurrent_endpoint
    async def set_router(self, router: Any) -> None:
        """Report the generator's failures to ``router`` from now on."""
        self._router = router

    @concurrent_endpoint
    async def spawn_generator(
        self, name: str, config: Generator.Config, **kwargs: Any
    ) -> ServiceHandle:
        """Set up torch elastic on the generator's procs and spawn the generator there as ``name``."""
        await setup_torch_elastic_env(self._procs)
        generator = self._procs.spawn(name, GeneratorActor, config, **kwargs)
        return ServiceHandle(
            all_ranks=generator, rank0=generator.flatten("rank").slice(rank=0)
        )

    @concurrent_endpoint
    async def stop_procs(self) -> None:
        """Stop the generator's procs, even while ``spawn_generator`` waits on them."""
        self._stopped = True
        await self._procs.stop()

    async def __supervise__(self, failure: MeshFailure) -> bool:
        """Report a failure of the generator's procs or actors to the router, which keeps training going
        while enough generators stay healthy. Without a router, the failure goes on to the controller, which exits."""
        if self._router is None:
            return False
        if self._stopped:
            # Stopped on purpose, after leaving routing or at close, when the router may be gone:
            # a proc that died first can still report after the stop.
            return True
        logger.warning(
            "Generator %d failed: %s", self._generator.index, failure.report()
        )
        return await self._router.report_failure.call_one(self._generator)


class MonarchActorSystem(ActorSystem):
    """Runs the RL services as Monarch actors on proc meshes.

    The trainer and each generator get their own GPU proc mesh: on this host,
    partitioned with ``CUDA_VISIBLE_DEVICES``, or on the ``host_meshes`` a
    launcher passes in (e.g. ``MonarchControllerWithLauncher`` in
    ``launcher/base.py``, with the hosts of a submitted job). An owner actor on
    this process spawns and stops each generator's mesh. The router, the
    batcher and the rollout worker pool get CPU procs on this host.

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
        self._generator_owners: dict[GeneratorIncarnation, Any] = {}
        # Each stopped generator's ``stop_procs``, in flight or done, for repeat calls and ``stop`` to await.
        self._generator_stops: dict[GeneratorIncarnation, asyncio.Future[None]] = {}
        # What ``restart_generator`` respawns a generator from, set once by the methods that build each.
        self._generator_placements: list[RolePlacement] = []
        self._generator_config: Generator.Config | None = None
        self._generator_kwargs: dict[str, Any] = {}
        self._router: Any | None = None
        self._model_state_dict_transport: ModelStateDictTransport.Config | None = None
        self._trainer_sources: list[Any] = []
        self._router_mesh: ProcMesh | None = None
        self._batcher_mesh: ProcMesh | None = None
        self._rollout_worker_mesh: ProcMesh | None = None
        self._trainer: Any | None = None
        self._generators: list[ServiceHandle] = []

    async def provision(
        self,
        *,
        trainer_parallelism: ParallelismConfig,
        generator_parallelism: InferenceParallelismConfig,
        num_generators: int,
    ) -> None:
        self._trainer_mesh, self._generator_placements = spawn_proc_mesh(
            compute_trainer_world_size(trainer_parallelism),
            compute_generator_world_size(generator_parallelism),
            host_meshes=self._host_meshes,
            num_generators=num_generators,
        )
        names = generator_role_names(num_generators)
        for index in range(len(self._generator_placements)):
            self._spawn_generator_owner(GeneratorIncarnation(index, 0), names[index])
        # One process, so the router is a singleton and every caller reaches
        # it with `call_one`. It gets its own mesh rather than sharing the
        # controller's process so routing does not contend with the training
        # loop for the controller's GIL.
        self._router_mesh = spawn_cpu_procs(1)
        # Same for the batcher: build + pack would contend for the controller's GIL.
        # It drops its own buffers (maybe_release_oldest_batch): Monarch's drop must run on the owner's host.
        self._batcher_mesh = spawn_cpu_procs(1)

        await setup_torch_elastic_env(self._trainer_mesh)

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
        min_healthy_generators: int | None,
        generator_config: Generator.Config,
        **generator_kwargs: Any,
    ) -> Any:
        assert self._router_mesh is not None, "provision before spawning"
        self._generator_config = generator_config
        self._generator_kwargs = generator_kwargs
        actor_names = generator_role_names(len(self._generator_placements))
        self._generators = list(
            await asyncio.gather(
                *(
                    owner.spawn_generator.call_one(
                        actor_name, generator_config, **generator_kwargs
                    )
                    for actor_name, owner in zip(
                        actor_names, self._generator_owners.values()
                    )
                )
            )
        )
        self._router = self._router_mesh.spawn(
            "generator_router",
            InterGeneratorRouterActor,
            config,
            generators=self._generators,
            min_healthy_generators=min_healthy_generators,
        )
        if min_healthy_generators is not None:
            # A dead generator process takes its generator out of routing instead of ending the run.
            await asyncio.gather(
                *(
                    owner.set_router.call_one(self._router)
                    for owner in self._generator_owners.values()
                )
            )
        return self._router

    async def spawn_batcher(self, config: Batcher.Config, **kwargs: Any) -> Any:
        if config.rdma_min_tensor_bytes is not None and get_rdma_backend() == "none":
            raise ValueError(
                f"async_loop.batcher.rdma_min_tensor_bytes={config.rdma_min_tensor_bytes}, but "
                "Monarch has no RDMA backend (no RDMA bindings, or no ibverbs with TCP fallback "
                "off). Set it to None, or set MONARCH_RDMA_ALLOW_TCP_FALLBACK=1."
            )

        assert self._batcher_mesh is not None, "provision before spawning"
        return self._batcher_mesh.spawn("batcher", BatcherActor, config, **kwargs)

    async def spawn_rollout_workers(
        self,
        config: BaseRolloutWorker.Config,
        *,
        num_workers: int,
        num_threads: int,
        **kwargs: Any,
    ) -> Any:
        self._rollout_worker_mesh = spawn_cpu_procs(num_workers)
        return self._rollout_worker_mesh.spawn(
            "rollout_worker",
            RolloutWorkerActor,
            worker_config=config,
            worker_kwargs=kwargs,
            num_threads=num_threads,
            structured_logger_init_fn=sl.get_structured_logger_subprocess_init_fn(),
        )

    async def stop_rollout_workers(self) -> None:
        worker_mesh = self._rollout_worker_mesh
        self._rollout_worker_mesh = None
        if worker_mesh is not None:
            await worker_mesh.stop()

    def _spawn_generator_owner(self, generator: GeneratorIncarnation, name: str) -> Any:
        """Spawn the owner of ``generator``, named after it, on this process, which spawns its procs on
        its index's placement."""
        owner = this_proc().spawn(
            f"{name}_owner",
            _GeneratorOwnerActor,
            self._generator_placements[generator.index],
            generator=generator,
        )
        self._generator_owners[generator] = owner
        return owner

    async def stop_generator(self, generator: GeneratorIncarnation) -> None:
        if generator not in self._generator_stops:
            self._generator_stops[generator] = asyncio.ensure_future(
                self._generator_owners[generator].stop_procs.call_one()
            )
        # A cancelled caller leaves ``stop_procs`` running for the other callers and ``stop``.
        await asyncio.shield(self._generator_stops[generator])

    async def restart_generator(self, generator: GeneratorIncarnation) -> ServiceHandle:
        assert (
            self._model_state_dict_transport is not None
        ), "restarting a generator requires model_state_dict_transport"
        base_name = generator_role_names(len(self._generator_placements))[
            generator.index
        ]
        name = f"{base_name}_r{generator.incarnation}"
        # Recorded before the awaits below, so ``stop_generator`` and ``stop`` reach a half-spawned incarnation.
        owner = self._spawn_generator_owner(generator, name)
        # Before the spawn, so a failure while it spawns counts against this restart, not the run.
        await owner.set_router.call_one(self._router)
        handle = await owner.spawn_generator.call_one(
            name, self._generator_config, **self._generator_kwargs
        )
        # The same config on the same hosts gives the layout the trainer's sources were built for.
        await handle.all_ranks.connect_model_state_dict_transport.call(
            self._model_state_dict_transport,
            trainer_sources=self._trainer_sources,
            generator_index=generator.index,
        )
        return handle

    @staticmethod
    def is_generator_unavailable(error: Exception) -> bool:
        return isinstance(error, ActorError) and isinstance(
            error.exception, GeneratorUnavailableError
        )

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

    async def stop(self) -> None:
        meshes = [
            mesh
            for mesh in (self._router_mesh, self._batcher_mesh, self._trainer_mesh)
            if mesh is not None
        ]
        self._router_mesh, self._batcher_mesh, self._trainer_mesh = None, None, None
        self._trainer, self._generators = None, []
        self._router, self._trainer_sources = None, []
        for i, mesh in enumerate(meshes):
            try:
                await mesh.stop()
            except Exception:
                logger.exception("mesh.stop[%d] failed", i)
        # A repeat ``stop_generator`` waits for the first one, so this also covers generators stopped earlier.
        for generator in list(self._generator_owners):
            try:
                await self.stop_generator(generator)
            except Exception:
                logger.exception("stop_generator(%s) failed", generator)

    def shutdown(self) -> None:
        shutdown()
