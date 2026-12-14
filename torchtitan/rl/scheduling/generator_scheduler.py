# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generator scheduling."""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from torchtitan.config import Configurable
from torchtitan.rl.actors.system import ActorSystem, GeneratorIncarnation

logger = logging.getLogger(__name__)

# A scan of the router's record is one cheap call. Each periodic scan starts 1s after the last one returns, and the
# controller also scans when training ends and when the validation after training ends.
_GENERATOR_POLL_INTERVAL_S = 1.0

# In CPU freeze probes Monarch failed calls to a frozen process in about 11s on torchmonarch 0.8.0 and 21s on 0.8.1.
# A reservation still recorded after this grace can be a turn that has not finished, which ends the run.
_TURN_GRACE_S = 30.0


class GeneratorScheduler(Configurable):
    """Ends the run at the first generator failure, or with a minimum set stops each failed generator off the training
    path and ends the run once fewer than the minimum are healthy."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        min_healthy_generators: int | None = None
        """Fewest healthy generators (taking turns) the run trains with,
        below ``num_generators``. Unset (the default), no generator may fail, so the first failure ends the run."""

        def __post_init__(self) -> None:
            if (
                self.min_healthy_generators is not None
                and self.min_healthy_generators < 1
            ):
                raise ValueError(
                    "generator_scheduler.min_healthy_generators must be at least 1, "
                    f"got {self.min_healthy_generators}"
                )

    def __init__(
        self,
        config: Config,
        *,
        generator_router: Any,
        actor_system: ActorSystem,
    ):
        self._config = config
        self._generator_router = generator_router
        self._actor_system = actor_system
        # The scan lists a failure on every poll, so this keeps the one stop each failed generator gets.
        self._stops: dict[int, asyncio.Task[None]] = {}

    async def run(self) -> None:
        """Run ``check`` with 1s between scans of the router's record, and cancel the stops still running when the
        loop ends."""
        try:
            while True:
                await self.check()
                await asyncio.sleep(_GENERATOR_POLL_INTERVAL_S)
        finally:
            for stop in self._stops.values():
                stop.cancel()
            await asyncio.gather(*self._stops.values(), return_exceptions=True)

    async def check(self) -> None:
        """Scan the router's record and raise if a failure there or a finished stop's error ends the run, else stop
        each newly failed generator in a task of its own."""
        health = await self._generator_router.generator_health.call_one()
        failures = {
            g.generator.index: g.failure for g in health if g.failure is not None
        }
        minimum = (
            len(health)
            if self._config.min_healthy_generators is None
            else self._config.min_healthy_generators
        )
        num_healthy = sum(g.healthy for g in health)
        if num_healthy < minimum:
            # A joining restart is unhealthy without a failure of its own, so the error names only the failures.
            raise RuntimeError(
                f"Generators {sorted(failures)} failed, leaving {num_healthy} of "
                f"{len(health)} healthy where {minimum} are required"
            ) from failures[min(failures)]
        for stop in self._stops.values():
            if stop.done() and not stop.cancelled():
                if (error := stop.exception()) is not None:
                    raise error
        for g in health:
            if g.failure is not None and g.generator.index not in self._stops:
                self._stops[g.generator.index] = asyncio.create_task(
                    self._stop_generator(g.generator)
                )

    async def _stop_generator(self, generator: GeneratorIncarnation) -> None:
        """Stop ``generator``, which left routing. A stop that fails or times out raises, which ends the run,
        if a reservation on it is still recorded ``_TURN_GRACE_S`` later, as that could be an unfinished turn."""
        logger.info(f"Stopping generator {generator}, which left routing")
        try:
            await self._actor_system.stop_generator(generator.index)
        except Exception as error:
            logger.exception(f"Stopping generator {generator} failed")
            await asyncio.sleep(_TURN_GRACE_S)
            if await self._generator_router.has_reservations.call_one(generator):
                raise RuntimeError(
                    f"Stopping generator {generator} failed while a reservation on it is still recorded"
                ) from error
