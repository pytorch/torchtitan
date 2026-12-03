# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stops RL generators that leave routing."""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from torchtitan.config import Configurable
from torchtitan.rl.actors.system import ActorSystem

logger = logging.getLogger(__name__)


class GeneratorFaultTolerance(Configurable):
    """Stops each generator that leaves routing, so training goes on with the others."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        min_healthy_generators: int
        """Fewest healthy generators to keep training with: a failed generator leaves routing for good
        and the run fails once fewer remain."""

    def __init__(
        self, config: Config, *, generator_router: Any, actor_system: ActorSystem
    ):
        self.config = config
        self._generator_router = generator_router
        self._actor_system = actor_system

    async def run(self) -> None:
        """Stop each generator as it leaves routing, so its turns rerun and its stuck ranks stop at once. Raises
        an engine loop crash that leaves too few healthy generators, in an `ExceptionGroup` like a failed stop."""
        async with asyncio.TaskGroup() as stops:
            while True:
                index = await self._generator_router.next_failed_generator.call_one()
                logger.info(f"Stopping generator {index}, which left routing")
                stops.create_task(self._actor_system.stop_generator(index))
