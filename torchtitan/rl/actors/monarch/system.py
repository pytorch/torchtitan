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
from monarch.actor import ProcMesh

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.actors.monarch.generator import GeneratorActor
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
from torchtitan.rl.actors.system import ActorSystem, ServiceHandle, TrainerHandle
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.transport.model_state_dict import (
    ModelStateDictTransport,
    plan_host_shared_buffers,
    shared_rank_layouts,
    SharedHostBuffer,
)

logger = logging.getLogger(__name__)


class MonarchActorSystem(ActorSystem):
    """Runs the RL services as Monarch actors on proc meshes.

    The trainer and each generator get their own GPU proc mesh: on this host,
    partitioned with ``CUDA_VISIBLE_DEVICES``, or on the ``host_meshes`` a
    launcher passes in (e.g. ``MonarchControllerWithLauncher`` in
    ``launcher/base.py``, with the hosts of a submitted job). The router, the
    training batch builder and the rollout worker pool get CPU procs on this host.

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
        self._generator_meshes: list[ProcMesh] = []
        self._router_mesh: ProcMesh | None = None
        self._training_batch_builder_mesh: ProcMesh | None = None
        self._rollout_worker_mesh: ProcMesh | None = None
        self._trainer: Any | None = None
        self._router: Any | None = None
        self._generators: list[ServiceHandle] = []

    async def provision(
        self,
        *,
        trainer_parallelism: ParallelismConfig,
        generator_parallelism: InferenceParallelismConfig,
        num_generators: int,
    ) -> None:
        self._trainer_mesh, self._generator_meshes = spawn_proc_mesh(
            compute_trainer_world_size(trainer_parallelism),
            compute_generator_world_size(generator_parallelism),
            host_meshes=self._host_meshes,
            num_generators=num_generators,
        )
        # One process, so the router is a singleton and every caller reaches
        # it with `call_one`. It gets its own mesh rather than sharing the
        # controller's process so routing does not contend with the training
        # loop for the controller's GIL.
        self._router_mesh = spawn_cpu_procs(1)
        # Same for the training batch builder: build + pack would contend for the controller's GIL.
        # It drops its own buffers (maybe_release_oldest_batch): the owner pool lives in that process.
        self._training_batch_builder_mesh = spawn_cpu_procs(1)

        await setup_torch_elastic_env(self._trainer_mesh)
        for generator_mesh in self._generator_meshes:
            await setup_torch_elastic_env(generator_mesh)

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
        actor_names = generator_role_names(len(self._generator_meshes))
        for actor_name, generator_mesh in zip(actor_names, self._generator_meshes):
            generator = generator_mesh.spawn(
                actor_name, GeneratorActor, generator_config, **generator_kwargs
            )
            self._generators.append(
                ServiceHandle(
                    all_ranks=generator,
                    rank0=generator.flatten("rank").slice(rank=0),
                )
            )
        self._router = self._router_mesh.spawn(
            "generator_router",
            InterGeneratorRouterActor,
            config,
            generators=self._generators,
        )
        return self._router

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
        raw_per_gen = [list(r.values()) for r in results]
        generator_rank_layouts = shared_rank_layouts(
            [[(row.rank, row.shards) for row in rows] for rows in raw_per_gen]
        )
        trainer_sources = list(
            (
                await self._trainer.register_model_state_dict_source.call(
                    config, generator_rank_layouts=generator_rank_layouts
                )
            ).values()
        )
        plan = plan_host_shared_buffers(raw_per_gen, generator_rank_layouts)
        for skipped in plan.skipped_low_shm_groups:
            logger.warning(
                "Skipping host-shared prefetch buffer for generators %s: "
                "insufficient free space in /dev/shm",
                list(skipped),
            )
        followers_by_leader: dict[int, list[int]] = {}
        for follower, leader in plan.prefetch_leaders.items():
            followers_by_leader.setdefault(leader, []).append(follower)
        for leader, followers in followers_by_leader.items():
            logger.info(
                "Sharing host prefetch buffer across generators %s (leader=%d, "
                "saving %dx cross-host reads)",
                [leader, *followers],
                leader,
                len(followers),
            )

        # Wrap both Phase 1 (leader/standalone connect) and Phase 2 (follower attach)
        # in one finally block, awaiting every Phase 1 RPC before raising so any
        # leader that created a /dev/shm file is always unlinked.
        try:
            phase1_items = list(plan.rdma_reader_indices.items())
            phase1_results = await asyncio.gather(
                *(
                    self._generators[
                        gen_idx
                    ].all_ranks.connect_model_state_dict_transport.call(
                        config,
                        trainer_sources=trainer_sources,
                        generator_index=reader_idx,
                        share_on_host=(gen_idx in followers_by_leader),
                    )
                    for gen_idx, reader_idx in phase1_items
                ),
                return_exceptions=True,
            )
            for res in phase1_results:
                if isinstance(res, BaseException):
                    raise res
            leader_buffers: dict[int, dict[int, SharedHostBuffer]] = {}
            for (gen_idx, _reader_idx), res in zip(
                phase1_items, phase1_results, strict=True
            ):
                if gen_idx in followers_by_leader:
                    leader_buffers[gen_idx] = {
                        rank: buf for rank, buf in res.values() if buf is not None
                    }

            if plan.prefetch_leaders:
                await asyncio.gather(
                    *(
                        self._generators[
                            follower
                        ].all_ranks.attach_shared_model_state_dict_buffer.call(
                            config,
                            shared_host_buffers=leader_buffers[leader],
                        )
                        for follower, leader in plan.prefetch_leaders.items()
                    )
                )
        finally:
            if followers_by_leader:
                await asyncio.gather(
                    *(
                        self._generators[
                            leader
                        ].all_ranks.unlink_shared_model_state_dict_buffer.call()
                        for leader in followers_by_leader
                    ),
                    return_exceptions=True,
                )

        if plan.prefetch_leaders:
            assert (
                self._router is not None
            ), "spawn the generator router before initializing transport"
            await self._router.set_prefetch_leaders.call_one(plan.prefetch_leaders)

    async def stop(self) -> None:
        meshes = [
            mesh
            for mesh in (
                self._router_mesh,
                self._training_batch_builder_mesh,
                self._trainer_mesh,
                *self._generator_meshes,
            )
            if mesh is not None
        ]
        self._router_mesh, self._training_batch_builder_mesh = None, None
        self._trainer_mesh, self._generator_meshes = None, []
        self._trainer, self._router, self._generators = None, None, []
        for i, mesh in enumerate(meshes):
            try:
                await mesh.stop()
            except Exception:
                logger.exception("mesh.stop[%d] failed", i)

    def shutdown(self) -> None:
        shutdown()
