# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stops RL generators that leave routing and restarts them in place."""

import asyncio
import dataclasses
import logging
from dataclasses import dataclass
from typing import Any

from torchtitan.config import Configurable
from torchtitan.rl.actors.system import ActorSystem, GeneratorIncarnation

logger = logging.getLogger(__name__)


class GeneratorFaultTolerance(Configurable):
    """Stops each generator that leaves routing, so training goes on with the others, and restarts it in
    place while it has restarts left."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        min_healthy_generators: int
        """Fewest healthy generators to keep training with: a failed generator leaves routing until a
        restart rejoins, and the run fails once fewer remain."""

        max_restarts_per_generator: int = 0
        """How many times each generator may restart on its own hosts over the run, each costing one engine
        startup: the failures per generator that training recovers from. 0 keeps failed generators out."""

    def __init__(
        self, config: Config, *, generator_router: Any, actor_system: ActorSystem
    ):
        self.config = config
        self._generator_router = generator_router
        self._actor_system = actor_system

    async def run(self) -> None:
        """Stop and restart each generator as it leaves routing. Raises an engine loop crash that leaves too
        few healthy generators, in an `ExceptionGroup` like a failed stop."""
        async with asyncio.TaskGroup() as tasks:
            while True:
                generator = (
                    await self._generator_router.next_failed_generator.call_one()
                )
                tasks.create_task(self._stop_and_restart(generator))

    async def _stop_and_restart(self, generator: GeneratorIncarnation) -> None:
        """Stop `generator`, then restart it in place until a restart joins routing or none are left. Only a
        failed stop of `generator` raises: a failed restart never pulled, so failing to stop it is logged."""
        index = generator.index
        logger.info(f"Stopping generator {index}, which left routing")
        await self._actor_system.stop_generator(generator)
        max_restarts = self.config.max_restarts_per_generator
        # Each restart is the next incarnation, so an incarnation counts its generator's restarts.
        while generator.incarnation < max_restarts:
            generator = dataclasses.replace(
                generator, incarnation=generator.incarnation + 1
            )
            restart = f"restart {generator.incarnation} of {max_restarts}"
            logger.info(f"Generator {index}: {restart}")
            try:
                handle = await self._actor_system.restart_generator(generator)
                await self._generator_router.join_generator.call_one(generator, handle)
                return
            except Exception:
                logger.exception(f"Generator {index}: {restart} failed")
                try:
                    await self._actor_system.stop_generator(generator)
                except Exception:
                    logger.exception(f"Generator {index}: stopping {restart} failed")
