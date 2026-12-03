# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generator routing."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from torchtitan.config import Configurable
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.actors.system import GeneratorIncarnation, ServiceHandle
from torchtitan.rl.routing.strategies import (
    RoutingStrategy,
    StickySessionRoutingStrategy,
)
from torchtitan.rl.routing.types import RoutingCandidate, RoutingContext

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, slots=True)
class _GeneratorHandle(RoutingCandidate):
    """Router-side metadata for one generator mesh."""

    actor: Any
    """Actor handle for the full generator mesh. Used for fan-out calls that every
    rank must run."""

    rank0_actor: Any
    """Rank-0 handle of the same generator. Used for calls that only rank 0 needs
    to run."""

    generator: GeneratorIncarnation
    """Which generator, and which of its restarts, this handle reaches."""

    reserved_load: int = 0
    """Number of in-flight generate calls reserved on this generator."""

    draining: bool = False
    """True while the generator drains for a model state dict load (hot_swap=False only)."""

    state: Literal["healthy", "joining", "dead"] = "healthy"
    """``"joining"`` from a restart until its first successful pull: it gets router calls but no turns and
    doesn't count as healthy. ``"dead"`` once a failure took it out of routing: it gets neither."""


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
        min_healthy_generators: int | None,
    ):
        self._config = config
        # ``GeneratorFaultTolerance.Config.min_healthy_generators``, or None: any generator failure fails the run.
        self._min_healthy_generators = min_healthy_generators
        self._generators = [
            _GeneratorHandle(
                actor=handle.all_ranks,
                rank0_actor=handle.rank0,
                generator=GeneratorIncarnation(index, 0),
            )
            for index, handle in enumerate(generators)
        ]
        if not self._generators:
            raise ValueError("InterGeneratorRouter requires at least one generator")

        self._strategy = config.strategy.build()
        self._reservations: dict[str, _GeneratorHandle] = {}
        # Each generator ``_mark_failed`` took out of routing, and each engine loop error once too few
        # generators remain healthy, until ``next_failed_generator`` returns or raises it.
        self._failed_generators: asyncio.Queue[
            GeneratorIncarnation | Exception
        ] = asyncio.Queue()
        # Watch each generator's engine loop until ``close_generators``.
        self._engine_loop_watches: list[asyncio.Task[None]] = []

    def reserve(self, request_id: str, *, routing_session_id: str | None) -> Any:
        """Pick a generator for one generate call, reserve one load unit on it, and
        return its rank-0 handle."""
        assert (
            request_id not in self._reservations
        ), f"request_id {request_id!r} already has a reservation"

        routing_ctx = RoutingContext(session_id=routing_session_id)
        pinned = self._strategy.pinned_candidate(routing_ctx)
        if pinned is not None and pinned.state == "healthy" and pinned.draining:
            # Stay on the draining generator, which queues the turn until its load is
            # applied; the strategy would re-pin the session just because it drains.
            h = pinned
        else:
            healthy = [g for g in self._generators if g.state == "healthy"]
            if not healthy:
                raise RuntimeError("No healthy generator is left to route to")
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

    def release_reservation(
        self, request_id: str, *, unavailable_error: BaseException | None = None
    ) -> bool:
        """Free the load unit ``reserve`` placed for ``request_id``, calling no generator, and return whether its
        generator is out of routing, where ``unavailable_error`` puts it with ``min_healthy_generators`` set."""
        h = self._reservations.pop(request_id)
        h.reserved_load -= 1
        if (
            unavailable_error is not None
            and self._min_healthy_generators is not None
            and h.state != "dead"
        ):
            # This turn takes the generator out of routing, so log its error once as the reason.
            logger.error(
                f"Generator {h.generator.index} failed request {request_id}",
                exc_info=unavailable_error,
            )
            self._mark_failed(h)
        return h.state == "dead"

    def report_failure(self, generator: GeneratorIncarnation) -> bool:
        """Take ``generator`` out of routing for a failure outside a router call, such as its process dying, and
        return whether training goes on. A report from a replaced or still restarting incarnation changes nothing."""
        h = self._generators[generator.index]
        if h.generator != generator:
            return self._enough_healthy()
        # Router code calls ``_mark_failed``: on the router actor, this name is the endpoint.
        return self._mark_failed(h)

    def _mark_failed(self, h: _GeneratorHandle) -> bool:
        """With ``min_healthy_generators`` set, take ``h`` out of routing for good, as a restart rejoins with a new
        handle. Returns whether enough generators stay healthy to keep training, never with None."""
        if self._min_healthy_generators is not None and h.state != "dead":
            h.state = "dead"
            self._failed_generators.put_nowait(h.generator)
            num_healthy = sum(g.state == "healthy" for g in self._generators)
            logger.warning(
                f"Generator {h.generator.index} left routing, {num_healthy} of {len(self._generators)} "
                "generators remain healthy"
            )
        return self._enough_healthy()

    def _enough_healthy(self) -> bool:
        """Whether at least ``min_healthy_generators`` generators are healthy, always False with None."""
        minimum = self._min_healthy_generators
        return (
            minimum is not None
            and sum(h.state == "healthy" for h in self._generators) >= minimum
        )

    async def _fanout(self, method: str, *args, **kwargs) -> None:
        """Call ``method`` on every generator not dead concurrently. A failed call raises, or with
        ``min_healthy_generators`` set, takes its generator out of routing and raises once fewer remain."""

        async def call(h: _GeneratorHandle) -> None:
            try:
                await getattr(h.actor, method).call(*args, **kwargs)
            except Exception:
                logger.exception(f"Generator {h.generator.index} {method} failed")
                if not self._mark_failed(h):
                    raise

        await asyncio.gather(*(call(h) for h in self._generators if h.state != "dead"))

    async def _watch_engine_loop(self, h: _GeneratorHandle) -> None:
        """Report ``h``'s engine loop crash or exit through ``_mark_failed``, and queue the error for
        ``next_failed_generator`` once too few generators remain, which without a minimum is every time."""
        index = h.generator.index
        try:
            # ``stream()`` yields each rank's reply as it arrives, so a crash counts while its TP peers block.
            for reply in h.actor.wait_engine_loop.stream():
                await reply
            raise RuntimeError(f"Generator {index}'s engine loop exited")
        except Exception as error:
            logger.exception(f"Generator {index} wait_engine_loop failed")
            if not self._mark_failed(h):
                self._failed_generators.put_nowait(error)

    async def next_failed_generator(self) -> GeneratorIncarnation:
        """Wait until a generator leaves routing and return it. Raises an engine loop error queued once
        too few generators remained, which without a minimum is every one."""
        failed = await self._failed_generators.get()
        if isinstance(failed, Exception):
            raise failed
        return failed

    async def pull_model_state_dict(
        self, policy_version: int
    ) -> list[GeneratorIncarnation]:
        """Pull the given policy version's state dict into every generator not dead, and route to each
        joining generator once its pull succeeds, so a restart takes turns only with the trainer's weights.

        Once every pull ends, raises a ``RuntimeError`` naming each generator whose pull failed, after
        logging each failure. With ``min_healthy_generators`` set, a generator whose pull failed leaves
        routing instead, and this raises only once fewer remain. Otherwise returns those generators.
        They may still read the trainer's staging buffer, so stop them before the next push.

        Args:
            policy_version: Trainer policy version whose state dict to pull.
        """

        async def _pull_one(h: _GeneratorHandle) -> None:
            try:
                # Transfer over RDMA while the generator remains available. A no-op
                # with model_state_dict_load_mode="gpu_fetch", where the load does it.
                await h.actor.prefetch_model_state_dict.call()
                drain = not self._config.hot_swap
                h.draining = drain
                try:
                    await h.rank0_actor.load_model_state_dict.call_one(
                        policy_version, drain=drain
                    )
                finally:
                    h.draining = False
            except Exception:
                # Log now, so a slow or stuck generator can't delay or hide this failure.
                logger.exception(
                    f"Generator {h.generator.index} failed to load policy version {policy_version}"
                )
                self._mark_failed(h)
                raise
            if h.state == "joining":
                h.state = "healthy"
                logger.info(
                    f"Generator {h.generator.index} rejoined routing at policy version {policy_version}"
                )

        # Start the pulls in parallel. Technically we could do rolling sync to
        # maintain availability during model state dict loads, but that's not a priority
        # for now.
        # TODO(perf): stagger the per-generator fetches when num_generators is large so they don't
        #   all read the trainer's CPU-staged weights at once -- bounds trainer host RAM. Matters for
        #   big models / many generators, not at small scale.
        pulled = [h for h in self._generators if h.state != "dead"]
        outcomes = await asyncio.gather(
            *[_pull_one(h) for h in pulled],
            return_exceptions=True,
        )
        results = dict(zip((h.generator for h in pulled), outcomes, strict=True))
        failed = [
            generator
            for generator, result in results.items()
            if isinstance(result, BaseException)
        ]
        if failed and not self._enough_healthy():
            raise RuntimeError(
                f"Generators {[generator.index for generator in failed]} failed to load "
                f"policy version {policy_version}"
            ) from results[failed[0]]
        return failed

    async def start_engine_loop(self) -> None:
        """Start the engine loop on every rank of every generator, then watch each healthy one."""
        await self._fanout("start_engine_loop")
        self._engine_loop_watches = [
            asyncio.create_task(self._watch_engine_loop(h))
            for h in self._generators
            if h.state != "dead"
        ]

    async def join_generator(
        self, generator: GeneratorIncarnation, handle: ServiceHandle
    ) -> None:
        """Start the engine loop of ``generator``, a restart of one that left routing, and route to it once
        its first pull succeeds. Its engine loop runs before any pull, as at startup."""
        h = _GeneratorHandle(
            actor=handle.all_ranks,
            rank0_actor=handle.rank0,
            generator=generator,
            state="joining",
        )
        await h.actor.start_engine_loop.call()
        assert self._generators[generator.index].state == "dead"
        self._generators[generator.index] = h
        self._engine_loop_watches.append(
            asyncio.create_task(self._watch_engine_loop(h))
        )

    async def sync_log_step(self, step: int) -> None:
        """Set the step counter in this process and in every generator rank not dead."""
        sl.set_step(step)
        await self._fanout("sync_log_step", step)

    async def release_session(self, routing_session_id: str) -> None:
        """Forget a routing session after its rollout's last generation call, and tell its
        generator, if not dead, to release the session's held KV."""
        pinned = self._strategy.pinned_candidate(
            RoutingContext(session_id=routing_session_id)
        )
        self._strategy.release_session(routing_session_id)
        # Without a pin (non-sticky routing), `release_groups` frees the held KV at group end.
        if pinned is not None and pinned.state != "dead":
            await pinned.rank0_actor.release_sessions.call_one([routing_session_id])

    async def release_groups(self, group_ids: list[int]) -> None:
        """Tell every generator not dead that these rollout groups are finished."""
        # TODO: evaluate if we need this group-level release, since we already release
        # at the end of every rollout. Two things only this release does today:
        #   - forget the weight version each group first ran under. The group's later requests are
        #     tagged with it, so they reuse the group's cached prompt after a weight update
        #     (`Generator.release_groups`);
        #   - free the held KV under non-sticky routing (see `release_session`).
        await self._fanout("release_groups", group_ids)

    async def close_generators(self) -> dict[int, Any | BaseException]:
        """Stop watching the engine loops, then close every generator not dead, returning each one's
        result or exception by its index."""
        for watch in self._engine_loop_watches:
            watch.cancel()
        await asyncio.gather(*self._engine_loop_watches, return_exceptions=True)
        closed = [
            index for index, h in enumerate(self._generators) if h.state != "dead"
        ]
        results = await asyncio.gather(
            *[self._generators[index].actor.close.call() for index in closed],
            return_exceptions=True,
        )
        return dict(zip(closed, results, strict=True))
