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
    path, restarts it in place while restarts are left, and ends the run once fewer than the minimum are healthy."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        min_healthy_generators: int | None = None
        """Fewest healthy generators (taking turns) the run trains with,
        below ``num_generators``. Unset (the default), no generator may fail, so the first failure ends the run."""

        max_restarts_per_generator: int = 0
        """How many times each generator restarts in place over the run, each costing one engine startup on its
        GPUs. Set it to the failures per generator the run should outlast, or 0 to keep failed generators out."""

        def __post_init__(self) -> None:
            if (
                self.min_healthy_generators is not None
                and self.min_healthy_generators < 1
            ):
                raise ValueError(
                    "generator_scheduler.min_healthy_generators must be at least 1, "
                    f"got {self.min_healthy_generators}"
                )
            if self.max_restarts_per_generator < 0:
                raise ValueError(
                    "generator_scheduler.max_restarts_per_generator must be at least 0, "
                    f"got {self.max_restarts_per_generator}"
                )
            if (
                self.max_restarts_per_generator > 0
                and self.min_healthy_generators is None
            ):
                raise ValueError(
                    "generator_scheduler.max_restarts_per_generator requires "
                    "generator_scheduler.min_healthy_generators, since without a minimum "
                    "the first generator failure ends the run."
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
        # Per generator slot, the failed incarnation its latest recovery started from and that recovery, until the
        # slot's next failure replaces both, so a failure the scan lists on every poll is recovered once.
        self._recoveries: dict[
            int, tuple[GeneratorIncarnation, asyncio.Task[None]]
        ] = {}

    async def run(self) -> None:
        """Run ``check`` with 1s between scans of the router's record, and cancel the recoveries still running when
        the loop ends."""
        try:
            while True:
                await self.check()
                await asyncio.sleep(_GENERATOR_POLL_INTERVAL_S)
        finally:
            recoveries = [recovery for _, recovery in self._recoveries.values()]
            for recovery in recoveries:
                recovery.cancel()
            await asyncio.gather(*recoveries, return_exceptions=True)

    async def check(self) -> None:
        """Scan the router's record and raise if a failure there or a finished recovery's error ends the run, else
        recover each newly failed generator unless a recovery of its slot still runs."""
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

    async def _recover(self, generator: GeneratorIncarnation) -> None:
        """Stop ``generator``, which failed, then restart it in place until a restart joins routing or none
        are left. A generator whose stop failed stays out, since its procs may still hold its GPUs."""
        while True:
            if not await self._stop(generator):
                return
            # Each restart is the next incarnation, so an incarnation counts its generator's restarts.
            if generator.incarnation >= self._config.max_restarts_per_generator:
                logger.info(
                    f"Generator {generator} has no restarts left and stays out for the rest of the run"
                )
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
        """Stop ``generator`` and return whether that worked. A stop that fails or times out raises, ending the run,
        if a reservation on it is still recorded ``_TURN_GRACE_S`` later, as that could be an unfinished turn."""
        logger.info(f"Stopping generator {generator}")
        try:
            await self._actor_system.stop_generator(generator.index)
        except Exception as error:
            logger.exception(f"Stopping generator {generator} failed")
            await asyncio.sleep(_TURN_GRACE_S)
            if await self._generator_router.has_reservations.call_one(generator):
                raise RuntimeError(
                    f"Stopping generator {generator} failed while a reservation on it is still recorded"
                ) from error
            return False
        return True
