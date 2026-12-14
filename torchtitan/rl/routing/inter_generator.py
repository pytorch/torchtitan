# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generator routing."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from typing import Any

from torchtitan.config import Configurable
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.actors.system import GeneratorIncarnation, ServiceHandle
from torchtitan.rl.routing.strategies import (
    RoutingStrategy,
    StickySessionRoutingStrategy,
)
from torchtitan.rl.routing.types import RoutingCandidate, RoutingContext

logger = logging.getLogger(__name__)

# A healthy close ends in seconds and one behind a stuck engine step waits for that step, so past
# this the close gives up and leaves that generator to the actor system's stop.
_CLOSE_TIMEOUT_S = 60.0

# Starting only schedules the engine loop. The router stops waiting if any rank has not replied after 60s.
_START_TIMEOUT_S = 60.0


@dataclass(frozen=True, kw_only=True, slots=True)
class GeneratorHealth:
    """One generator's entry in ``InterGeneratorRouter.generator_health``."""

    generator: GeneratorIncarnation
    """Which generator this is."""

    failure: BaseException | None
    """The failure that took it out of routing, or None while it is in routing."""

    joining: bool
    """True while it is a restart waiting for its first successful pull."""

    @property
    def healthy(self) -> bool:
        """Has no recorded failure and, if it is a restart, has finished its first pull, so it takes turns."""
        return self.failure is None and not self.joining


@dataclass(kw_only=True, slots=True)
class _GeneratorHandle(RoutingCandidate):
    """Router-side metadata for one generator mesh."""

    generator: GeneratorIncarnation
    """Which generator slot and process lifetime this handle reaches, in logs and in ``generator_health``."""

    actor: Any
    """Actor handle for the full generator mesh. Used for fan-out calls that every
    rank must run."""

    rank0_actor: Any
    """Rank-0 handle of the same generator. Used for calls that only rank 0 needs
    to run."""

    reserved_load: int = 0
    """Number of in-flight generate calls reserved on this generator."""

    draining: bool = False
    """True while the generator drains for a model state dict load (hot_swap=False only)."""

    failure: BaseException | None = None
    """The first failure recorded for this generator, which takes this handle out of routing for good."""

    failed: asyncio.Event = field(default_factory=asyncio.Event)
    """Set with ``failure``, which ends the router's waits on this generator, though not a turn's."""

    joining: bool = False
    """True from ``join_generator`` until this restart's first successful pull: it gets the router's calls
    but no turns."""

    watch: asyncio.Task[bool] | None = None
    """Keeps ``wait_engine_loop`` in flight on every rank from a successful start until close or a failure."""

    @property
    def health(self) -> GeneratorHealth:
        """This generator's entry in ``generator_health``."""
        return GeneratorHealth(
            generator=self.generator, failure=self.failure, joining=self.joining
        )


def _mark_failed(h: _GeneratorHandle, *, what: str, error: BaseException) -> None:
    """Take ``h`` out of routing for good for failing ``what``. Only its first failure is kept and
    logged with a traceback."""
    if h.failure is None:
        logger.error(f"Generator {h.generator} failed {what}", exc_info=error)
        h.failure = error
        h.failed.set()
    else:
        logger.info(
            f"Generator {h.generator} failed {what} after leaving routing: {error!r}"
        )


async def _call(h: _GeneratorHandle, *, action: str, call: Awaitable[object]) -> bool:
    """Await ``call`` on generator ``h``, record its error as ``h``'s failure, and return whether it succeeded.
    Stop waiting once ``h``'s failure is recorded, since a call to a failed generator can wait forever."""
    pending = asyncio.ensure_future(call)
    failed = asyncio.ensure_future(h.failed.wait())
    try:
        await asyncio.wait({pending, failed}, return_when=asyncio.FIRST_COMPLETED)
        if not pending.done():
            return False
        pending.result()
    except Exception as error:
        _mark_failed(h, what=f"to {action}", error=error)
        return False
    finally:
        pending.cancel()
        failed.cancel()
    return True


async def _wait_engine_loop(h: _GeneratorHandle) -> None:
    """Wait for ``h``'s engine loop on every rank, raising the first error a rank replies with. ``stream()``
    yields each rank's reply as it arrives, so one rank's error raises while its TP peers stay blocked."""
    for reply in h.actor.wait_engine_loop.stream():
        await reply
    raise RuntimeError(f"Generator {h.generator}'s engine loop exited before close")


async def _start_engine_loop(h: _GeneratorHandle) -> bool:
    """Start ``h``'s engine loop on every rank and return whether it started."""
    return await _call(
        h,
        action="start its engine loop",
        call=asyncio.wait_for(h.actor.start_engine_loop.call(), _START_TIMEOUT_S),
    )


def _watch_engine_loop(h: _GeneratorHandle) -> None:
    """Watch ``h``'s engine loop until close or its failure."""
    # Whatever ends the wait before close, a bug included, is recorded as h's failure.
    h.watch = asyncio.create_task(
        _call(h, action="run its engine loop", call=_wait_engine_loop(h))
    )


class InterGeneratorRouter(Configurable):
    """Routes generation calls across generator meshes and pulls model's state dict.

    This is layer 1 of the two-layer routing design: it routes each call across
    generator *meshes* (replicas). Within the chosen mesh, ``IntraGeneratorRouter``
    then routes the request across that mesh's data-parallel ranks.

    Look-aside routing:
        The router never sees a generate call's payload. ``reserve`` picks a
        generator, adds one unit of load to it and returns its rank-0 handle; the
        caller sends the generate call there directly, then calls
        ``release_reservation``.

    Singleton:
        Routing decisions read and write mutable states such as
        ``_GeneratorHandle.draining``, and so on. These states are not backed by
        shared storage, so if there are multiple router instances, they cannot
        know each others' routing decisions. Instead of using shared storage,
        we solve the problem by enforcing the singleton pattern:
          * there should be only 1 router mesh in a training job;
          * this mesh should consists of only 1 actor.

        This pattern is simpler to implement, and should be good enough to handle
        the RL job's scale because the router only exchanges small routing
        messages, and the number of concurrent requests should be reasonable for
        a singleton to handle.

    Actor:
       The router singleton is reached from different processes and hosts, so it
       runs as an actor and callers pass its handle around; see
       ``actors/monarch/router.py`` for the Monarch adapter, which also enforces
       the singleton.

    Failures:
        The first failure of a generator, from any call to it or from a turn's ``mark_failed``, takes
        it out of routing, and ``GeneratorScheduler`` polls ``generator_health`` for that failure.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        strategy: RoutingStrategy.Config = field(
            default_factory=StickySessionRoutingStrategy.Config
        )
        """Routing strategy, selected by its config type. The default keeps a
        session's requests (one multi-turn rollout) on one generator, so each turn
        reuses that generator's prefix KV, unless that generator is overloaded
        (``repin_load_ratio``); new sessions go to the least-loaded generator.
        Other options: ``LeastLoadedRoutingStrategy.Config()``,
        ``RoundRobinRoutingStrategy.Config()``."""

        hot_swap: bool = True
        """When True, pulls model's state dict concurrently with in-flight
        generation (no draining). When False, each generator drains before its
        pull: it finishes the requests it admitted, and holds back new ones
        until the load is applied. With ``model_state_dict_load_mode="gpu_fetch"``,
        the load includes the network transfer, so in-flight requests stall for
        it, or with draining, held-back requests wait for it.

        Draining only waits for a generator's admitted requests (one turn each)
        to finish; between turns of a multi-turn rollout the generator is
        idle, so a model state dict load may land mid-rollout and successive turns can run
        under different policy versions. A turn whose session is pinned to a
        draining generator waits for it instead of moving to another one."""

    def __init__(
        self,
        config: Config,
        *,
        generators: Sequence[ServiceHandle],
    ):
        self._config = config
        self._generators = [
            _GeneratorHandle(
                generator=GeneratorIncarnation(index=index, incarnation=0),
                actor=generator.all_ranks,
                rank0_actor=generator.rank0,
            )
            for index, generator in enumerate(generators)
        ]
        if not self._generators:
            raise ValueError("InterGeneratorRouter requires at least one generator")

        self._strategy = config.strategy.build()
        self._reservations: dict[str, _GeneratorHandle] = {}
        # Set by `close_generators`, after which no watch starts and `join_generator` publishes no restart.
        self._closing = False

    def reserve(self, request_id: str, *, routing_session_id: str | None) -> Any:
        """Pick a healthy generator for one generate call, reserve one load unit on it, and
        return its rank-0 handle. Raises ``RuntimeError`` once none is healthy."""
        assert (
            request_id not in self._reservations
        ), f"request_id {request_id!r} already has a reservation"

        routing_ctx = RoutingContext(session_id=routing_session_id)
        pinned = self._strategy.pinned_candidate(routing_ctx)
        if pinned is not None and pinned.failure is None and pinned.draining:
            # Stay on the draining generator, which queues the turn until its load is
            # applied; the strategy would re-pin the session just because it drains.
            h = pinned
        else:
            # The strategy re-pins a session whose generator left routing.
            healthy = [g for g in self._generators if g.health.healthy]
            if not healthy:
                raise RuntimeError(
                    "Every generator failed or is restarting, so none is left to route to"
                )
            # Prefer generators that aren't draining: a draining one holds new work
            # back, which its reserved load doesn't reflect. All of them drain
            # together at the start of a load, so then use any.
            candidates = [g for g in healthy if not g.draining]
            h = self._strategy.choose(routing_ctx, candidates or healthy)
        # TODO: one load unit per call ignores the request's size, the KV that sessions
        #   hold between turns (vLLM reports only running requests' KV), and tokens
        #   generated so far. Reserve by a token or KV estimate, ideally refreshed from
        #   generator-reported KV usage, and stop sending to nearly full generators.
        h.reserved_load += 1
        self._reservations[request_id] = h
        # Returning the handle keeps callers simple. If router CPU becomes a bottleneck,
        #   return the generator index and have callers keep the handle list.
        return h.rank0_actor

    def release_reservation(self, request_id: str) -> None:
        """Free the load unit ``reserve`` placed for ``request_id``, if any, so a repeat call changes nothing.
        Only updates the router's reservation record."""
        if (h := self._reservations.pop(request_id, None)) is not None:
            h.reserved_load -= 1

    def mark_failed(self, request_id: str, *, error: BaseException) -> None:
        """Take the generator holding ``request_id``'s reservation out of routing for ``error``,
        which that request's turn saw. Call it before ``release_reservation``."""
        _mark_failed(
            self._reservations[request_id], what=f"request {request_id}", error=error
        )

    def generator_health(self) -> list[GeneratorHealth]:
        """Return every generator's health in index order, from a scan, since there are few generators."""
        return [h.health for h in self._generators]

    def has_reservations(self, generator: GeneratorIncarnation) -> bool:
        """Whether a turn still holds a reservation on ``generator``."""
        return any(h.generator == generator for h in self._reservations.values())

    async def join_generator(
        self, generator: GeneratorIncarnation, *, handle: ServiceHandle
    ) -> None:
        """Put ``handle``, the restart ``generator``, in its slot once its engine loop starts or fails to, unless close
        began. The caller joins each restart once, into the slot of its stopped predecessor."""
        h = _GeneratorHandle(
            generator=generator,
            actor=handle.all_ranks,
            rank0_actor=handle.rank0,
            joining=True,
        )
        # Before the swap, so no fan-out reaches it first. A failed start is recorded as h's failure.
        started = await _start_engine_loop(h)
        if self._closing:
            # Nothing in the router runs for h yet, and the actor system stops h's processes.
            return
        replaced = self._generators[generator.index]
        assert (
            replaced.failure is not None
            and generator.incarnation > replaced.generator.incarnation
        ), f"Generator {generator} can only replace a failed earlier incarnation, not {replaced.generator}"
        self._generators[generator.index] = h
        if started:
            _watch_engine_loop(h)

    async def _fanout(
        self, call: Callable[[_GeneratorHandle], Coroutine[Any, Any, object]]
    ) -> None:
        """Run ``call`` at once on every generator with no recorded failure. Only a bug raises, which cancels
        the other calls."""
        async with asyncio.TaskGroup() as calls:
            for h in self._generators:
                if h.failure is None:
                    calls.create_task(call(h))

    async def pull_model_state_dict(self, policy_version: int) -> None:
        """Pull the given policy version's state dict into every generator with no recorded failure. A
        generator whose pull fails is logged and leaves routing while the others finish."""
        action = f"load policy version {policy_version}"

        async def pull(h: _GeneratorHandle) -> None:
            # Transfer over RDMA while the generator remains available. A no-op
            # with model_state_dict_load_mode="gpu_fetch", where the load does it.
            prefetched = await _call(
                h, action=action, call=h.actor.prefetch_model_state_dict.call()
            )
            # A failure recorded meanwhile skips the load.
            if not prefetched or h.failure is not None:
                return
            drain = not self._config.hot_swap
            h.draining = drain
            try:
                loaded = await _call(
                    h,
                    action=action,
                    call=h.rank0_actor.load_model_state_dict.call_one(
                        policy_version, drain=drain
                    ),
                )
            finally:
                h.draining = False
            if loaded and h.joining and h.failure is None:
                h.joining = False
                logger.info(
                    f"Generator {h.generator} is healthy again from policy version {policy_version}"
                )

        # Start the pulls in parallel. Technically we could do rolling sync to
        # maintain availability during model state dict loads, but that's not a priority
        # for now.
        # TODO(perf): stagger the per-generator fetches when num_generators is large so they don't
        #   all read the trainer's CPU-staged weights at once -- bounds trainer host RAM. Matters for
        #   big models / many generators, not at small scale.
        # No timeout: transport reads have a deadline and a recorded failure ends that generator's wait. The load waits
        # on the engine loop, and the loop's stall check bounds it with fault tolerance on.
        await self._fanout(pull)

    async def start_engine_loop(self) -> None:
        """Start the engine loop on every rank of every generator, and watch each one that starts before close."""

        async def start(h: _GeneratorHandle) -> None:
            if await _start_engine_loop(h) and not self._closing:
                _watch_engine_loop(h)

        await self._fanout(start)

    async def sync_log_step(self, step: int) -> None:
        """Set the step counter in this process and in every generator rank."""
        sl.set_step(step)
        await self._fanout(
            lambda h: _call(
                h, action="sync its log step", call=h.actor.sync_log_step.call(step)
            )
        )

    async def release_session(self, routing_session_id: str) -> None:
        """Forget a routing session after its rollout's last generation call, and tell its
        generator to release the session's held KV."""
        pinned = self._strategy.pinned_candidate(
            RoutingContext(session_id=routing_session_id)
        )
        self._strategy.release_session(routing_session_id)
        # Without a pin (non-sticky routing), `release_groups` frees the held KV at group end.
        if pinned is not None and pinned.failure is None:
            await _call(
                pinned,
                action="release a session",
                call=pinned.rank0_actor.release_sessions.call_one([routing_session_id]),
            )

    async def release_groups(self, group_ids: list[int]) -> None:
        """Tell every generator that these rollout groups are finished."""
        # TODO: evaluate if we need this group-level release, since we already release
        # at the end of every rollout. Two things only this release does today:
        #   - forget the weight version each group first ran under. The group's later requests are
        #     tagged with it, so they reuse the group's cached prompt after a weight update
        #     (`Generator.release_groups`);
        #   - free the held KV under non-sticky routing (see `release_session`).
        await self._fanout(
            lambda h: _call(
                h, action="release groups", call=h.actor.release_groups.call(group_ids)
            )
        )

    async def close_generators(self) -> None:
        """Refuse joins from now on, stop watching the engine loops, then close every generator in routing, logging
        each failure or timeout."""
        self._closing = True
        watches = [h.watch for h in self._generators if h.watch is not None]
        for watch in watches:
            watch.cancel()
        await asyncio.gather(*watches, return_exceptions=True)
        await self._fanout(
            lambda h: _call(
                h,
                action="close",
                call=asyncio.wait_for(h.actor.close.call(), _CLOSE_TIMEOUT_S),
            )
        )
