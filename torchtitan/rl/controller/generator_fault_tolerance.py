# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stops and restarts RL generators that leave routing, and ends the run once too few are healthy."""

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
    """Acts on the router's record of unhealthy generators: stops each failed one off the training path,
    restarts it in place while restarts are left, and ends the run once fewer than the minimum are healthy."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        min_healthy_generators: int
        """Fewest healthy generators (in routing and holding the trainer's weights) the run trains with,
        below `num_generators`. Required, since it trades rollout throughput for staying alive."""

        max_restarts_per_generator: int = 0
        """How many times each generator restarts in place over the run, each costing one engine startup on its
        GPUs. Set it to the failures per generator the run should outlast, or 0 to keep failed generators out."""

        def __post_init__(self) -> None:
            if self.min_healthy_generators < 1:
                raise ValueError(
                    "generator_fault_tolerance.min_healthy_generators must be at least 1, "
                    f"got {self.min_healthy_generators}"
                )
            if self.max_restarts_per_generator < 0:
                raise ValueError(
                    "generator_fault_tolerance.max_restarts_per_generator must be at least 0, "
                    f"got {self.max_restarts_per_generator}"
                )

    def __init__(
        self,
        config: Config,
        *,
        generator_router: Any,
        actor_system: ActorSystem,
    ):
        self._min_healthy_generators = config.min_healthy_generators
        self._max_restarts_per_generator = config.max_restarts_per_generator
        self._generator_router = generator_router
        self._actor_system = actor_system
        # Per generator slot, the failed incarnation its latest recovery started from and that recovery, until the
        # slot's next failure replaces both, so a failure the scan lists on every poll is recovered once.
        self._recoveries: dict[
            int, tuple[GeneratorIncarnation, asyncio.Task[None]]
        ] = {}

    def handle_scan(self, health: list[GeneratorHealth]) -> None:
        """Raise once fewer than the minimum generators are healthy or a recovery raised, else recover each newly
        failed generator unless a recovery of its slot still runs."""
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
        for _, recovery in self._recoveries.values():
            if recovery.done() and not recovery.cancelled():
                if (error := recovery.exception()) is not None:
                    raise error
        for g in health:
            started, recovery = self._recoveries.get(g.generator.index, (None, None))
            running = recovery is not None and not recovery.done()
            if g.failure is not None and g.generator != started and not running:
                recovery = asyncio.create_task(self._recover(g.generator))
                self._recoveries[g.generator.index] = g.generator, recovery

    async def close(self) -> None:
        """Cancel and await every recovery still running."""
        recoveries = [recovery for _, recovery in self._recoveries.values()]
        for recovery in recoveries:
            recovery.cancel()
        await asyncio.gather(*recoveries, return_exceptions=True)

    async def _recover(self, generator: GeneratorIncarnation) -> None:
        """Stop `generator`, which failed, then restart it in place until a restart joins routing or none
        are left. A generator whose stop failed stays out, since its procs may still hold its GPUs."""
        while True:
            if not await self._stop(generator):
                return
            # Each restart is the next incarnation, so an incarnation counts its generator's restarts.
            if generator.incarnation >= self._max_restarts_per_generator:
                return
            generator = GeneratorIncarnation(
                index=generator.index, incarnation=generator.incarnation + 1
            )
            logger.info(f"Restarting generator {generator}")
            try:
                handle = await self._actor_system.restart_generator(generator)
            except Exception:
                logger.exception(f"Restarting generator {generator} failed")
                continue
            # A join that raises ends the recovery with its error, so the next scan ends the run. The router refuses
            # this one only once close began, and the actor system's stop at close stops the refused restart.
            await self._generator_router.join_generator.call_one(
                generator, handle=handle
            )
            return

    async def _stop(self, generator: GeneratorIncarnation) -> bool:
        """Stop `generator` and return whether that worked. A stop that fails or times out raises, which ends the run,
        if a reservation on `generator` is still recorded `_TURN_GRACE_S` later, as its turn may wait forever."""
        logger.info(f"Stopping generator {generator}")
        try:
            stopped = await self._actor_system.stop_generator(generator)
        except Exception as error:
            logger.exception(f"Stopping generator {generator} failed")
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _TURN_GRACE_S
            while await self._generator_router.has_reservations.call_one(generator):
                if loop.time() >= deadline:
                    raise RuntimeError(
                        f"Stopping generator {generator} failed while a turn still waits on it"
                    ) from error
                await asyncio.sleep(GENERATOR_POLL_INTERVAL_S)
            return False
        return stopped
