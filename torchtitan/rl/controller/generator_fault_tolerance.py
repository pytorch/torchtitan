# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stops RL generators that leave routing, and ends the run once too few are healthy."""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from torchtitan.config import Configurable
from torchtitan.rl.actors.system import ActorSystem, GeneratorIncarnation
from torchtitan.rl.routing.inter_generator import GeneratorHealth

logger = logging.getLogger(__name__)

# A scan is one cheap router call, and the next starts 1s after the last returns, so a failure's stop or the
# end of the run waits for that next scan.
GENERATOR_POLL_INTERVAL_S = 1.0

# After a failed stop, this gives Monarch time to fail the turns' calls to a dead or frozen process (0.8.1 defaults
# `actor_monitor_request_timeout` to 20s). A healthy router applies a turn's one-way release well inside it, so a
# reservation still recorded after it belongs to a turn that has not finished.
_TURN_GRACE_S = 30.0


class GeneratorFaultTolerance(Configurable):
    """Acts on the router's record of failed generators: stops each one off the training path
    and ends the run once fewer than the minimum are healthy."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        min_healthy_generators: int
        """Fewest healthy generators (in routing and holding the trainer's weights) the run trains with,
        below `num_generators`. Required, since it trades rollout throughput for staying alive."""

        def __post_init__(self) -> None:
            if self.min_healthy_generators < 1:
                raise ValueError(
                    "generator_fault_tolerance.min_healthy_generators must be at least 1, "
                    f"got {self.min_healthy_generators}"
                )

    def __init__(
        self,
        config: Config,
        *,
        generator_router: Any,
        actor_system: ActorSystem,
    ):
        self._min_healthy_generators = config.min_healthy_generators
        self._generator_router = generator_router
        self._actor_system = actor_system
        # The scan lists a failure on every poll, so this keeps the one stop each failed generator gets.
        self._stops: dict[int, asyncio.Task[None]] = {}

    def handle_scan(self, health: list[GeneratorHealth]) -> None:
        """Raise once fewer than the minimum generators are healthy or a stop raised, else stop each newly
        failed generator in a task of its own."""
        unhealthy = [g.generator.index for g in health if not g.healthy]
        num_healthy = len(health) - len(unhealthy)
        if num_healthy < self._min_healthy_generators:
            # A joining restart has no failure of its own, so chain from the lowest-numbered failure.
            failures = {
                g.generator.index: g.failure for g in health if g.failure is not None
            }
            raise RuntimeError(
                f"Generators {sorted(unhealthy)} are unhealthy, leaving {num_healthy} of "
                f"{len(health)} healthy where {self._min_healthy_generators} are required"
            ) from failures[min(failures)]
        for stop in self._stops.values():
            if stop.done() and not stop.cancelled():
                if (error := stop.exception()) is not None:
                    raise error
        for g in health:
            if g.failure is not None and g.generator.index not in self._stops:
                self._stops[g.generator.index] = asyncio.create_task(
                    self._stop_generator(g.generator.index)
                )

    async def close(self) -> None:
        """Cancel and await every stop still running."""
        for stop in self._stops.values():
            stop.cancel()
        await asyncio.gather(*self._stops.values(), return_exceptions=True)

    async def _stop_generator(self, index: int) -> None:
        """Stop generator `index`, which left routing. A stop that fails or times out raises, which ends the run, if
        a reservation on that generator is still recorded `_TURN_GRACE_S` later, as its turn may wait forever."""
        logger.info(f"Stopping generator {index}, which left routing")
        generator = GeneratorIncarnation(index=index, incarnation=0)
        try:
            await self._actor_system.stop_generator(generator)
        except Exception as error:
            logger.exception(f"Stopping generator {index} failed")
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _TURN_GRACE_S
            while await self._generator_router.has_reservations.call_one(generator):
                if loop.time() >= deadline:
                    raise RuntimeError(
                        f"Stopping generator {index} failed while a turn still waits on it"
                    ) from error
                await asyncio.sleep(GENERATOR_POLL_INTERVAL_S)
