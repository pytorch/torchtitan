# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Monarch actor adapter for the standalone generator, and the actor that owns its procs."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Any

from monarch.actor import (
    Channel,
    concurrent_endpoint,
    context,
    current_rank,
    default_bootstrap_cmd,
    Future,
    HostMesh,
    MeshFailure,
    ProcMesh,
)

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.config import PrecisionConfig
from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.actors.monarch.torch_elastic import setup_torch_elastic_env
from torchtitan.rl.actors.system import ServiceHandle
from torchtitan.rl.generator.generator import Generator

from torchtitan.rl.generator.types import RequestSampling
from torchtitan.rl.rollout.types import Completion, Prompt
from torchtitan.rl.transport.model_state_dict import (
    ModelStateDictTransport,
    TensorShard,
    TrainerSource,
)

logger = logging.getLogger(__name__)


class _GeneratorActorEndpoints:
    def __init__(
        self,
        config: Generator.Config,
        *,
        precision: PrecisionConfig,
        model_path: str,
        max_num_seqs: int,
        max_num_topk_logprobs: int,
        output_dir: str,
        vision_processor: VisionProcessor.Config | None = None,
        mooncake_master_address: str | None = None,
        stall_timeout_s: float | None,
    ) -> None:
        super().__init__(
            config,
            precision=precision,
            model_path=model_path,
            max_num_seqs=max_num_seqs,
            max_num_topk_logprobs=max_num_topk_logprobs,
            output_dir=output_dir,
            rank=current_rank().rank,
            generator_name=context().actor_instance.actor_id.actor_name,
            open_result_channel=Channel.open,
            vision_processor=vision_processor,
            mooncake_master_address=mooncake_master_address,
            stall_timeout_s=stall_timeout_s,
        )

    @concurrent_endpoint
    async def initialize_torchstore_client(self, requester_index: int) -> None:
        await super().initialize_torchstore_client(requester_index)

    @concurrent_endpoint
    async def model_state_dict_layout(self) -> tuple[int, dict[str, TensorShard]]:
        return await super().model_state_dict_layout()

    @concurrent_endpoint
    async def connect_model_state_dict_transport(
        self,
        config: ModelStateDictTransport.Config,
        *,
        trainer_sources: list[TrainerSource],
        generator_index: int,
    ) -> None:
        await super().connect_model_state_dict_transport(
            config, trainer_sources=trainer_sources, generator_index=generator_index
        )

    @concurrent_endpoint
    async def sync_log_step(self, step: int, relative_step: int | None = None) -> None:
        await super().sync_log_step(step, relative_step)

    @concurrent_endpoint
    async def start_engine_loop(self) -> None:
        await super().start_engine_loop()

    @concurrent_endpoint
    async def wait_engine_loop(self) -> None:
        await super().wait_engine_loop()

    @concurrent_endpoint
    async def generate(
        self,
        prompt: Prompt,
        *,
        request_id: str,
        group_id: int,
        routing_session_id: str,
        sampling_config: RequestSampling,
    ) -> Completion:
        return await super().generate(
            prompt,
            request_id=request_id,
            group_id=group_id,
            routing_session_id=routing_session_id,
            sampling_config=sampling_config,
        )

    @concurrent_endpoint
    async def release_groups(self, group_ids: list[int]) -> None:
        await super().release_groups(group_ids)

    @concurrent_endpoint
    async def release_sessions(self, session_ids: list[str]) -> None:
        await super().release_sessions(session_ids)

    @concurrent_endpoint
    async def load_model_state_dict(self, version: int, *, drain: bool) -> None:
        await super().load_model_state_dict(version, drain=drain)

    @concurrent_endpoint
    async def prefetch_model_state_dict(self) -> None:
        await super().prefetch_model_state_dict()

    @concurrent_endpoint
    async def close(self) -> None:
        await super().close()


class GeneratorActor(Actor, _GeneratorActorEndpoints, Generator):
    """Expose a standalone :class:`Generator` through Monarch endpoints."""


class GeneratorOwnerActor(Actor):
    """Spawns one generator's procs and every actor on them, so Monarch sends any report of their failure to
    this actor. Provisioning spawns one on the controller's proc per generator."""

    def __init__(
        self,
        host_mesh: HostMesh,
        *,
        per_host: dict[str, int],
        env: dict[str, str],
        bootstrap: Callable[[], None],
    ) -> None:
        # Kept so a restart respawns the procs on the same hosts and GPUs.
        self._spawn_procs = functools.partial(
            host_mesh.spawn_procs,
            per_host=per_host,
            bootstrap=bootstrap,
            bootstrap_command=default_bootstrap_cmd().with_env(env),
        )
        self._procs: ProcMesh | None = self._spawn_procs()
        self._stop: Future[None] | None = None
        # The incarnation `_procs` and `_stop` belong to: 0 at setup, then each restart's.
        self._incarnation = 0

    @concurrent_endpoint
    async def spawn_generator(
        self, name: str, *, incarnation: int, config: Generator.Config, **kwargs: Any
    ) -> ServiceHandle:
        """Set up torch elastic on the procs of ``incarnation``, spawned anew for a restart, and spawn the generator
        there as ``name``. Raises if those procs are stopped or replaced before it spawns on them."""
        if incarnation > self._incarnation:
            # A restart, which follows the stop of its predecessor's procs.
            self._incarnation, self._procs = incarnation, self._spawn_procs()
            self._stop = None
        procs = self._procs
        if incarnation != self._incarnation or procs is None:
            raise RuntimeError(
                f"Generator {name} was stopped or replaced before it spawned"
            )
        await setup_torch_elastic_env(procs)
        if self._procs is not procs:
            raise RuntimeError(
                f"Generator {name} was stopped or replaced while it spawned"
            )
        generator = procs.spawn(name, GeneratorActor, config, **kwargs)
        return ServiceHandle(
            all_ranks=generator, rank0=generator.flatten("rank").slice(rank=0)
        )

    @concurrent_endpoint
    async def stop_procs(self, incarnation: int | None) -> bool:
        """Stop the procs, even while ``spawn_generator`` waits on them, and return True, or False at once if a restart
        newer than ``incarnation`` owns them. None stops whichever run. A repeat call shares the first stop's outcome."""
        if incarnation is not None and incarnation < self._incarnation:
            return False
        if self._procs is not None:
            self._stop = self._procs.stop()
            self._procs = None
        assert self._stop is not None
        # A Monarch future gives every await its one outcome.
        await self._stop
        return True

    def __supervise__(self, failure: MeshFailure) -> bool:
        """Monarch calls this with any report that the generator's procs or an actor on them failed, which came 25s to
        29s after a death in some of our 8-GPU runs. Absorbs it, since the router's watch and callers see it too."""
        logger.warning("Generator failure absorbed by its owner: %s", failure.report())
        return True
