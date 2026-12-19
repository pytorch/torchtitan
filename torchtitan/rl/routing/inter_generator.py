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
from typing import Any

from torchtitan.config import Configurable
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.actors.system import ServiceHandle
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.routing.admission import KVRoomAdmission
from torchtitan.rl.routing.strategies import (
    RoutingStrategy,
    StickySessionRoutingStrategy,
)
from torchtitan.rl.routing.types import RoutingCandidate, RoutingContext

logger = logging.getLogger(__name__)

# How often a group waiting for KV room tries to be placed again.
_ADMISSION_RETRY_S = 1.0


@dataclass(kw_only=True, slots=True)
class _GeneratorHandle(RoutingCandidate):
    """Router-side metadata for one generator mesh."""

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

        # TODO: set admission in the agent recipes, so a full KV cache makes new groups wait instead of
        #   evicting the histories of sessions that wait on a tool call. Needs a cluster A/B against
        #   admission=None first; no cluster run has used it yet.
        admission: KVRoomAdmission.Config | None = None
        """When set, a new rollout group waits in ``acquire_group`` until a generator's KV
        cache has room for its sessions, and every call of the group goes to that generator.
        The router counts the room (``KVRoomAdmission``); calls of a started group never
        wait. ``strategy`` must keep its default, since admission routes every call."""

        def __post_init__(self) -> None:
            if (
                self.admission is not None
                and self.strategy != StickySessionRoutingStrategy.Config()
            ):
                raise ValueError(
                    "admission routes every call to its group's generator, so it would "
                    f"ignore strategy={self.strategy}; keep the default "
                    "StickySessionRoutingStrategy.Config()"
                )

    def __init__(
        self,
        config: Config,
        *,
        generators: Sequence[ServiceHandle],
    ):
        self._config = config
        self._generators = [
            _GeneratorHandle(actor=generator.all_ranks, rank0_actor=generator.rank0)
            for generator in generators
        ]
        if not self._generators:
            raise ValueError("InterGeneratorRouter requires at least one generator")

        self._strategy = config.strategy.build()
        self._reservations: dict[str, _GeneratorHandle] = {}

        # With `admission`: built by `start_engine_loop` from the generators' KV capacity.
        self._admission: KVRoomAdmission | None = None
        # Groups waiting in `acquire_group`: True for validation, by group id.
        self._waiting_groups: dict[int, bool] = {}
        # One lock per kind keeps each kind's arrival order.
        self._admission_locks = {True: asyncio.Lock(), False: asyncio.Lock()}

    def reserve(
        self,
        request_id: str,
        *,
        routing_session_id: str | None,
        group_id: int,
        num_prompt_tokens: int,
    ) -> Any:
        """Pick a generator for one generate call, reserve one load unit on it, and
        return its rank-0 handle. With ``admission``, it is the call's group's generator."""
        assert (
            request_id not in self._reservations
        ), f"request_id {request_id!r} already has a reservation"

        routing_ctx = RoutingContext(session_id=routing_session_id)
        pinned = self._strategy.pinned_candidate(routing_ctx)
        if self._admission is not None:
            # The group's KV is counted on its generator. A draining one queues the call, as
            # it does for a pinned session.
            h = self._generators[
                self._admission.start_call(
                    request_id,
                    session_id=routing_session_id,
                    group_id=group_id,
                    num_prompt_tokens=num_prompt_tokens,
                )
            ]
        elif pinned is not None and pinned.draining:
            # Stay on the draining generator, which queues the turn until its load is
            # applied; the strategy would re-pin the session just because it drains.
            h = pinned
        else:
            # Prefer generators that aren't draining: a draining one holds new work
            # back, which its reserved load doesn't reflect. All of them drain
            # together at the start of a load, so then use any.
            candidates = [g for g in self._generators if not g.draining]
            h = self._strategy.choose(routing_ctx, candidates or self._generators)
        # Without `admission`, one load unit per call ignores the request's size and the KV
        # that sessions keep cached between turns, so a generator can fill up while others
        # have room. `admission` places groups by KV room.
        h.reserved_load += 1
        self._reservations[request_id] = h
        # Returning the handle keeps callers simple. If router CPU becomes a bottleneck,
        #   return the generator index and have callers keep the handle list.
        return h.rank0_actor

    def release_reservation(self, request_id: str, *, num_reply_tokens: int) -> None:
        """Free the load unit ``reserve`` placed for ``request_id``, and with ``admission``
        record its reply. Routing bookkeeping only; unlike ``release_session``, it doesn't
        call a generator."""
        self._reservations.pop(request_id).reserved_load -= 1
        if self._admission is not None:
            self._admission.end_call(request_id, num_reply_tokens=num_reply_tokens)

    async def acquire_group(
        self, group_id: int, *, num_sessions: int, validation: bool
    ) -> None:
        """Wait until a generator has KV room for a new rollout group, and place it there;
        return at once without ``admission``. Call it before the group's envs start, and
        ``release_groups`` once the group ends.

        Groups are placed in arrival order, and a training group waits while any validation
        group waits. A group released while it waits is never placed.
        """
        if self._config.admission is None:
            return
        if self._admission is None:
            raise RuntimeError(
                "acquire_group needs start_engine_loop first: it reads the generators' "
                "KV cache capacity"
            )

        self._waiting_groups[group_id] = validation
        try:
            async with self._admission_locks[validation]:
                # `release_groups` drops a waiting group; its caller returns once it holds
                # the lock.
                while group_id in self._waiting_groups:
                    if validation or not any(self._waiting_groups.values()):
                        if (
                            self._admission.place(group_id, num_sessions=num_sessions)
                            is not None
                        ):
                            return
                    await asyncio.sleep(_ADMISSION_RETRY_S)
        finally:
            self._waiting_groups.pop(group_id, None)

    def admission_metrics(self) -> list[m.Metric]:
        """Groups waiting for KV room, and the fullest generator's charged fractions of
        its total (GPU + CPU) and GPU-running KV blocks; empty without ``admission``."""
        if self._admission is None:
            return []
        return [
            m.Metric("admission/groups_waiting", m.NoReduce(len(self._waiting_groups))),
            m.Metric(
                "admission/charged_kv_fraction",
                m.Max.from_list(self._admission.charged_fractions()),
            ),
            m.Metric(
                "admission/charged_gpu_kv_fraction",
                m.Max.from_list(self._admission.charged_gpu_fractions()),
            ),
        ]

    async def _fanout(
        self,
        method: str,
        *args,
        return_exceptions: bool = False,
        **kwargs,
    ) -> list[Any | BaseException]:
        """Call ``method`` on every generator concurrently and gather results.

        Args:
            method: Actor endpoint name to call on every generator.
            *args: Positional arguments forwarded to each call.
            return_exceptions: If False (default), the first exception
                propagates immediately; if True, each call's exception is
                returned in the list instead of raised. Either way, a failure
                never cancels the other calls.
            **kwargs: Keyword arguments forwarded to each call.

        Returns:
            One entry per generator, in order: its result, or its exception when
            ``return_exceptions`` is True.
        """
        return await asyncio.gather(
            *[getattr(h.actor, method).call(*args, **kwargs) for h in self._generators],
            return_exceptions=return_exceptions,
        )

    async def wait_engine_loop(self) -> None:
        """Wait for every generator rank's engine loop; raise on the first one that crashes.

        ``call()`` returns only once every rank of a mesh has replied, but when one rank's
        engine loop crashes, its TP peers stay blocked in collectives and may not reply until
        those time out. ``stream()`` yields each rank's reply as it arrives, so the first
        crash raises at once.
        """

        async def wait(generator: _GeneratorHandle) -> None:
            for reply in generator.actor.wait_engine_loop.stream():
                await reply

        await asyncio.gather(*(wait(generator) for generator in self._generators))

    async def pull_model_state_dict(self, policy_version: int) -> None:
        """Pull the given policy version's state dict into every generator.

        Once every pull ends, raises a ``RuntimeError`` naming each generator whose pull
        failed, after logging each failure.

        Args:
            policy_version: Trainer policy version whose state dict to pull.
        """

        async def _pull_one(index: int, h: _GeneratorHandle) -> None:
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
                    f"Generator {index} failed to load policy version {policy_version}"
                )
                raise

        # Start the pulls in parallel. Technically we could do rolling sync to
        # maintain availability during model state dict loads, but that's not a priority
        # for now.
        # TODO(perf): stagger the per-generator fetches when num_generators is large so they don't
        #   all read the trainer's CPU-staged weights at once -- bounds trainer host RAM. Matters for
        #   big models / many generators, not at small scale.
        results = await asyncio.gather(
            *[_pull_one(index, h) for index, h in enumerate(self._generators)],
            return_exceptions=True,
        )
        failed = [
            index
            for index, result in enumerate(results)
            if isinstance(result, BaseException)
        ]
        # TODO: once the router tracks generator health, report the failed generators there. A failed
        #   generator may still be reading the trainer's staging buffer, so stop it before the next push.
        if failed:
            raise RuntimeError(
                f"Generators {failed} failed to load policy version {policy_version}"
            ) from results[failed[0]]

    async def start_engine_loop(self) -> None:
        """Start the engine loop on every rank of every generator; with ``admission``, read
        their KV cache capacity, so a setup admission can't count raises now."""
        await self._fanout("start_engine_loop")
        if self._config.admission is not None:
            capacities = await asyncio.gather(
                *(h.rank0_actor.kv_cache_capacity.call_one() for h in self._generators)
            )
            self._admission = self._config.admission.build(capacities=capacities)

    async def sync_log_step(self, step: int) -> None:
        """Set the step counter in this process and in every generator rank."""
        sl.set_step(step)
        await self._fanout("sync_log_step", step)

    async def release_session(self, routing_session_id: str) -> None:
        """Forget a routing session after its rollout's last generation call, and tell its
        generator to release the session's cached KV."""
        if self._admission is not None:
            # Admission routed the session's calls, so the strategy never pinned it.
            generator = self._admission.release_session(routing_session_id)
            if generator is not None:
                await self._generators[generator].rank0_actor.release_sessions.call_one(
                    [routing_session_id]
                )
            return

        pinned = self._strategy.pinned_candidate(
            RoutingContext(session_id=routing_session_id)
        )
        self._strategy.release_session(routing_session_id)
        # TODO: without a pin (non-sticky routing), or after a re-pin (repin_load_ratio), the
        #   session's KV on other generators waits for `release_groups`. Fix: send the release to
        #   every generator's rank 0 (N calls per rollout end), or record each session's
        #   generators in `reserve`. Not done: how often sessions re-pin is unmeasured (no re-pin
        #   count is logged).
        if pinned is not None:
            await pinned.rank0_actor.release_sessions.call_one([routing_session_id])

    async def release_groups(self, group_ids: list[int]) -> None:
        """Tell every generator that these rollout groups are finished; with ``admission``,
        stop charging them, and drop those still waiting to be placed."""
        # TODO: evaluate if we need this group-level release, since we already release
        # at the end of every rollout. Two things only this release does today:
        #   - forget the weight version each group first ran under. The group's later requests are
        #     tagged with it, so they reuse the group's cached prompt after a weight update
        #     (`Generator.release_groups`);
        #   - free the held KV under non-sticky routing (see `release_session`).
        for group_id in group_ids:
            self._waiting_groups.pop(group_id, None)
        if self._admission is not None:
            self._admission.release_groups(group_ids)
        await self._fanout("release_groups", group_ids)

    async def close_generators(self) -> list[Any | BaseException]:
        """Close every generator, returning each one's result or exception."""
        return await self._fanout("close", return_exceptions=True)
