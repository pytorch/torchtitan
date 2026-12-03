# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import logging

import pytest

from torchtitan.rl.actors.system import GeneratorIncarnation, ServiceHandle
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.routing.strategies import (
    LeastLoadedRoutingStrategy,
    RoundRobinRoutingStrategy,
    StickySessionRoutingStrategy,
)


class _Endpoint:
    def __init__(self, *, wait: bool = False, raises: bool = False):
        self.raises = raises
        self.calls = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        if not wait:
            self.release.set()

    async def call_one(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        self.started.set()
        await self.release.wait()
        if self.raises:
            raise RuntimeError("endpoint failed")

    async def call(self, *args, **kwargs):
        return await self.call_one(*args, **kwargs)


class _Actor:
    """A single-rank generator mesh fake."""

    def __init__(
        self,
        name: str,
        *,
        wait_prefetch: bool = False,
        wait_pull: bool = False,
        raises_prefetch: bool = False,
        raises_pull: bool = False,
    ):
        self.name = name
        self.prefetch_model_state_dict = _Endpoint(
            wait=wait_prefetch, raises=raises_prefetch
        )
        self.load_model_state_dict = _Endpoint(wait=wait_pull, raises=raises_pull)
        self.release_sessions = _Endpoint()
        self.release_groups = _Endpoint()
        self.start_engine_loop = _Endpoint()


def _router(
    actors, *, strategy=None, hot_swap=False, min_healthy_generators=None
) -> InterGeneratorRouter:
    return InterGeneratorRouter(
        InterGeneratorRouter.Config(
            strategy=strategy or LeastLoadedRoutingStrategy.Config(),
            hot_swap=hot_swap,
        ),
        generators=[ServiceHandle(all_ranks=actor, rank0=actor) for actor in actors],
        min_healthy_generators=min_healthy_generators,
    )


def _route(router, *, session_id: str | None = None) -> str:
    """Route one generate call that finishes at once; return its generator's name."""
    name = router.reserve("probe", routing_session_id=session_id).name
    router.release_reservation("probe")
    return name


def test_least_loaded_routes_to_lowest_reserved_load():
    router = _router([_Actor("gen0"), _Actor("gen1")])
    assert router.reserve("r0", routing_session_id=None).name == "gen0"
    assert router.reserve("r1", routing_session_id=None).name == "gen1"

    # Releasing r1 frees gen1, the generator it reserved.
    router.release_reservation("r1")
    assert [h.reserved_load for h in router._generators] == [1, 0]
    # The tie-break alone would pick gen0 (least recently chosen); load picks idle gen1.
    assert router.reserve("r2", routing_session_id=None).name == "gen1"

    router.release_reservation("r0")
    router.release_reservation("r2")
    assert [h.reserved_load for h in router._generators] == [0, 0]


def test_least_loaded_tie_break_spreads_over_a_changing_candidate_set():
    router = _router([_Actor(f"gen{i}") for i in range(4)])

    # gen1 drains for a model state dict load on every other request, so the candidate
    # set alternates between four and three generators. Each call finishes
    # before the next starts, so the survivors are always tied at zero load
    # and only the tie-break decides.
    chosen = []
    for i in range(12):
        router._generators[1].draining = i % 2 == 1
        chosen.append(_route(router))

    assert [chosen.count(f"gen{i}") for i in range(4)] == [3, 3, 3, 3]


def test_round_robin_cycles_through_generators():
    actors = [_Actor("gen0"), _Actor("gen1"), _Actor("gen2")]
    router = _router(actors, strategy=RoundRobinRoutingStrategy.Config())

    # Cycles through all three in order, then wraps back to the first.
    assert [_route(router) for _ in range(4)] == ["gen0", "gen1", "gen2", "gen0"]


def test_round_robin_skips_draining_generators():
    actors = [_Actor("gen0"), _Actor("gen1")]
    router = _router(actors, strategy=RoundRobinRoutingStrategy.Config())
    router._generators[0].draining = True

    assert [_route(router) for _ in range(2)] == ["gen1", "gen1"]


def test_sticky_session_reuses_generator_for_same_session():
    actors = [_Actor("gen0"), _Actor("gen1")]
    router = _router(
        actors, strategy=StickySessionRoutingStrategy.Config(repin_load_ratio=None)
    )

    assert router.reserve("r0", routing_session_id="s0").name == "gen0"
    # gen0 is busier than idle gen1, yet s0's next call stays on gen0.
    assert router.reserve("r1", routing_session_id="s0").name == "gen0"


def test_sticky_session_spreads_new_sessions_started_on_idle_generators():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")], strategy=StickySessionRoutingStrategy.Config()
    )

    # Each call finishes before the next one starts, so the least-loaded
    # fallback sees both generators idle when it places either session. The
    # pin is permanent, so the two sessions must not land on one generator.
    first = _route(router, session_id="s0")
    second = _route(router, session_id="s1")
    assert {first, second} == {"gen0", "gen1"}


def test_sticky_session_stays_on_its_draining_generator():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")], strategy=StickySessionRoutingStrategy.Config()
    )

    assert _route(router, session_id="s0") == "gen0"

    # gen0 drains for a model state dict load, with 3 turns held back vs 0 on gen1:
    # overloaded by the default 1.5x ratio, yet s0's next turn still goes to gen0.
    router._generators[0].draining = True
    router._generators[0].reserved_load = 3
    assert _route(router, session_id="s0") == "gen0"

    # s0 is still pinned to gen0 after the drain.
    router._generators[0].draining = False
    router._generators[0].reserved_load = 0
    assert _route(router, session_id="s0") == "gen0"


def test_new_sessions_spread_over_generators_that_all_drain():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")], strategy=StickySessionRoutingStrategy.Config()
    )
    for h in router._generators:
        h.draining = True

    # Every generator drains, so new sessions go to them anyway, spread by load.
    chosen = [
        router.reserve(f"r{i}", routing_session_id=f"s{i}").name for i in range(4)
    ]
    assert sorted(chosen) == ["gen0", "gen0", "gen1", "gen1"]


def test_sticky_session_repins_off_an_overloaded_generator():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")], strategy=StickySessionRoutingStrategy.Config()
    )

    assert _route(router, session_id="s0") == "gen0"

    # gen0 piles up 3 in-flight calls vs 0 on gen1: 3 > default ratio 1.5 * mean load 1.5.
    router._generators[0].reserved_load = 3
    assert _route(router, session_id="s0") == "gen1"

    # The move is a re-pin: s0 stays on gen1 once gen0 recovers.
    router._generators[0].reserved_load = 0
    assert _route(router, session_id="s0") == "gen1"


def test_sticky_session_can_use_round_robin_for_new_sessions():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")],
        strategy=StickySessionRoutingStrategy.Config(
            fallback_strategy=RoundRobinRoutingStrategy.Config()
        ),
    )

    assert _route(router, session_id="s0") == "gen0"
    assert _route(router, session_id="s1") == "gen1"
    assert _route(router, session_id="s0") == "gen0"
    assert _route(router, session_id="s2") == "gen0"


def test_sticky_session_without_session_id_uses_fallback_without_affinity():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")],
        strategy=StickySessionRoutingStrategy.Config(
            fallback_strategy=RoundRobinRoutingStrategy.Config()
        ),
    )

    assert [_route(router) for _ in range(3)] == ["gen0", "gen1", "gen0"]


def test_sticky_session_respects_max_sessions():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")],
        # No repinning, which would also move s0 off its busy generator.
        strategy=StickySessionRoutingStrategy.Config(
            max_sessions=1, repin_load_ratio=None
        ),
    )

    assert router.reserve("r0", routing_session_id="s0").name == "gen0"
    # s0 is pinned to gen0 and still in flight, so the least-loaded fallback
    # assigns the new s1 session to gen1. Since max_sessions=1, s1 evicts s0.
    assert _route(router, session_id="s1") == "gen1"
    # Evicted, s0 is a new session: least-loaded picks idle gen1 over busy gen0.
    assert _route(router, session_id="s0") == "gen1"


def test_release_session_unpins_it_and_frees_its_kv_on_its_generator():
    actors = [_Actor("gen0"), _Actor("gen1")]
    # No repinning, which would also move s0 off its busy generator.
    router = _router(
        actors, strategy=StickySessionRoutingStrategy.Config(repin_load_ratio=None)
    )
    assert router.reserve("r0", routing_session_id="s0").name == "gen0"

    asyncio.run(router.release_session("s0"))

    assert actors[0].release_sessions.calls == [((["s0"],), {})]
    assert actors[1].release_sessions.calls == []
    # Unpinned, s0 is a new session: least-loaded picks idle gen1 over busy gen0.
    assert _route(router, session_id="s0") == "gen1"


def test_a_generator_whose_router_call_fails_gets_no_more_calls():
    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        actors[0].release_groups.raises = True
        router = _router(actors, min_healthy_generators=1)

        await router.release_groups([3])
        await router.release_groups([4])

        assert actors[0].release_groups.calls == [(([3],), {})]
        assert actors[1].release_groups.calls == [(([3],), {}), (([4],), {})]

    asyncio.run(_run())


def test_a_failed_router_call_without_a_minimum_logs_its_generator_and_raises(caplog):
    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        actors[0].release_groups.raises = True
        router = _router(actors)

        with pytest.raises(RuntimeError, match="endpoint failed"):
            await router.release_groups([3])

    with caplog.at_level(logging.ERROR, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())
    assert [record.getMessage() for record in caplog.records] == [
        "Generator 0 release_groups failed"
    ]


@pytest.mark.parametrize(
    ("min_healthy_generators", "out_of_routing", "next_generator"),
    [(1, True, "gen1"), (None, False, "gen0")],
    ids=["with_minimum", "without_minimum"],
)
def test_a_turn_released_as_unavailable_takes_its_generator_out_of_routing(
    min_healthy_generators, out_of_routing, next_generator, caplog
):
    router = _router(
        [_Actor("gen0"), _Actor("gen1")],
        strategy=StickySessionRoutingStrategy.Config(repin_load_ratio=None),
        min_healthy_generators=min_healthy_generators,
    )
    turns = [router.reserve(r, routing_session_id="s0").name for r in ("r0", "r1")]
    assert turns == ["gen0", "gen0"]

    error = RuntimeError("engine loop crashed")
    with caplog.at_level(
        logging.WARNING, logger="torchtitan.rl.routing.inter_generator"
    ):
        released = router.release_reservation("r0", unavailable_error=error)

    assert released is out_of_routing
    # The router logs the turn's error as the reason gen0 left routing.
    assert ("RuntimeError: engine loop crashed" in caplog.text) is out_of_routing
    # A turn released without the error, such as one cut off by a stop, reruns only if gen0 left routing.
    assert router.release_reservation("r1") is out_of_routing
    # The session's next turn moves off gen0 only if gen0 left routing.
    assert _route(router, session_id="s0") == next_generator
    if out_of_routing:
        # The controller stops gen0 once `next_failed_generator` returns it.
        failed = asyncio.run(
            asyncio.wait_for(router.next_failed_generator(), timeout=5)
        )
        assert failed == GeneratorIncarnation(0, 0)


def test_sticky_session_rejects_non_positive_max_sessions():
    with pytest.raises(ValueError, match="max_sessions must be positive"):
        StickySessionRoutingStrategy.Config(max_sessions=0).build()


def test_sticky_session_rejects_repin_load_ratio_at_most_one():
    with pytest.raises(ValueError, match="repin_load_ratio must be > 1"):
        StickySessionRoutingStrategy.Config(repin_load_ratio=1.0)


def test_drain_marks_generator_draining_for_its_load():
    async def _run():
        actors = [_Actor("gen0", wait_pull=True), _Actor("gen1")]
        router = _router(actors)

        pull_task = asyncio.create_task(router.pull_model_state_dict(1))
        await asyncio.wait_for(
            actors[0].load_model_state_dict.started.wait(), timeout=1.0
        )
        # gen1's pull doesn't wait for gen0's.
        await asyncio.wait_for(
            actors[1].load_model_state_dict.started.wait(), timeout=1.0
        )
        assert [h.draining for h in router._generators] == [True, False]
        # Even when gen1 is busier, an unpinned call skips the draining gen0.
        router._generators[1].reserved_load = 2
        assert _route(router) == "gen1"

        actors[0].load_model_state_dict.release.set()
        await pull_task
        assert [h.draining for h in router._generators] == [False, False]

    asyncio.run(_run())


def test_hot_swap_keeps_generators_serving_during_pull():
    async def _run():
        actor = _Actor("gen0", wait_pull=True)
        router = _router([actor], hot_swap=True)

        pull_task = asyncio.create_task(router.pull_model_state_dict(3))
        await actor.load_model_state_dict.started.wait()

        # Hot swap does not drain the generator, so it keeps serving.
        assert not router._generators[0].draining

        actor.load_model_state_dict.release.set()
        await pull_task
        assert actor.load_model_state_dict.calls == [((3,), {"drain": False})]

    asyncio.run(_run())


def test_prefetch_keeps_generator_serving_before_drain():
    async def _run():
        actor = _Actor("gen0", wait_prefetch=True)
        router = _router([actor])

        pull_task = asyncio.create_task(router.pull_model_state_dict(3))
        await actor.prefetch_model_state_dict.started.wait()

        assert not router._generators[0].draining
        assert actor.load_model_state_dict.calls == []

        actor.prefetch_model_state_dict.release.set()
        await pull_task
        assert actor.prefetch_model_state_dict.calls == [((), {})]

    asyncio.run(_run())


def test_drain_clears_draining_on_pull_failure():
    async def _run():
        actor = _Actor("gen0", raises_pull=True)
        router = _router([actor])

        with pytest.raises(
            RuntimeError, match=r"Generators \[0\] failed to load policy version 1"
        ):
            await router.pull_model_state_dict(1)

        assert not router._generators[0].draining

    asyncio.run(_run())


def test_pull_model_state_dict_pulls_every_generator():
    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        router = _router(actors)

        await router.pull_model_state_dict(7)

        assert all(len(actor.prefetch_model_state_dict.calls) == 1 for actor in actors)
        assert [actor.load_model_state_dict.calls for actor in actors] == [
            [((7,), {"drain": True})],
            [((7,), {"drain": True})],
        ]

    asyncio.run(_run())


class _StreamEndpoint:
    """An endpoint whose ``stream()`` yields one reply per rank, in arrival order."""

    def __init__(self, *replies):
        self.replies = replies

    def stream(self):
        return (reply() for reply in self.replies)


@pytest.mark.parametrize(
    ("min_healthy_generators", "left_routing"),
    [(None, []), (2, [GeneratorIncarnation(0, 0)])],
)
def test_an_engine_loop_crash_raises_while_its_peer_hangs(
    min_healthy_generators, left_routing, caplog
):
    async def _run():
        peer_blocked = asyncio.Event()

        async def crashed():
            raise RuntimeError("engine loop crashed")

        async def blocked():
            # A TP peer of the crashed rank stays in a collective and never replies.
            await peer_blocked.wait()

        crashing, healthy = _Actor("gen0"), _Actor("gen1")
        crashing.wait_engine_loop = _StreamEndpoint(crashed, blocked)
        healthy.wait_engine_loop = _StreamEndpoint(blocked)
        router = _router(
            [crashing, healthy], min_healthy_generators=min_healthy_generators
        )
        await router.start_engine_loop()

        for generator in left_routing:
            assert (
                await asyncio.wait_for(router.next_failed_generator(), timeout=5)
                == generator
            )
        with pytest.raises(RuntimeError, match="engine loop crashed"):
            await asyncio.wait_for(router.next_failed_generator(), timeout=5)

    with caplog.at_level(logging.ERROR, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())
    assert [record.getMessage() for record in caplog.records] == [
        "Generator 0 wait_engine_loop failed"
    ]


def test_an_engine_loop_crash_above_the_minimum_only_takes_its_generator_out():
    async def _run():
        async def crashed():
            raise RuntimeError("engine loop crashed")

        async def exited():
            return None

        async def running():
            await asyncio.Event().wait()

        crashing, healthy = _Actor("gen0"), _Actor("gen1")
        crashing.wait_engine_loop = _StreamEndpoint(crashed, exited)
        healthy.wait_engine_loop = _StreamEndpoint(running, running)
        router = _router([crashing, healthy], min_healthy_generators=1)
        await router.start_engine_loop()

        assert await asyncio.wait_for(
            router.next_failed_generator(), timeout=5
        ) == GeneratorIncarnation(0, 0)
        assert router._failed_generators.empty()

    asyncio.run(_run())


def test_an_engine_loop_that_exits_mid_run_raises_without_a_minimum():
    async def _run():
        async def exited():
            return None

        actors = [_Actor("gen0"), _Actor("gen1")]
        for actor in actors:
            actor.wait_engine_loop = _StreamEndpoint(exited, exited)
        router = _router(actors)
        await router.start_engine_loop()

        with pytest.raises(RuntimeError, match=r"Generator \d's engine loop exited"):
            await asyncio.wait_for(router.next_failed_generator(), timeout=5)

    asyncio.run(_run())


def test_close_generators_stops_watching_before_the_engine_loops_exit():
    """Closing a generator ends its engine loop, which must not count as a failure."""

    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        for actor in actors:
            actor.close = _Endpoint()
            # The engine loop exits once its generator closes.
            actor.wait_engine_loop = _StreamEndpoint(actor.close.started.wait)
        router = _router(actors, min_healthy_generators=1)
        await router.start_engine_loop()

        await asyncio.wait_for(router.close_generators(), timeout=5)

        assert router._failed_generators.empty()

    asyncio.run(_run())


@pytest.mark.parametrize("min_healthy_generators", [None, 2])
def test_pull_logs_and_names_every_generator_whose_pull_fails(
    min_healthy_generators, caplog
):
    async def _run():
        actors = [
            _Actor("gen0", raises_pull=True),
            _Actor("gen1", raises_prefetch=True),
            _Actor("gen2"),
        ]
        router = _router(actors, min_healthy_generators=min_healthy_generators)

        with pytest.raises(
            RuntimeError, match=r"Generators \[0, 1\] failed to load policy version 4"
        ) as excinfo:
            await asyncio.wait_for(router.pull_model_state_dict(4), timeout=5.0)

        assert str(excinfo.value.__cause__) == "endpoint failed"
        assert actors[2].load_model_state_dict.calls == [((4,), {"drain": True})]
        assert [h.draining for h in router._generators] == [False, False, False]

    with caplog.at_level(logging.ERROR, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())
    assert sorted(record.getMessage() for record in caplog.records) == [
        "Generator 0 failed to load policy version 4",
        "Generator 1 failed to load policy version 4",
    ]


def test_a_failed_pull_above_the_minimum_keeps_training_on_the_survivor():
    async def _run():
        actors = [
            _Actor("gen0", raises_pull=True),
            _Actor("gen1", raises_prefetch=True),
            _Actor("gen2"),
        ]
        router = _router(
            actors,
            strategy=StickySessionRoutingStrategy.Config(),
            min_healthy_generators=1,
        )
        assert [_route(router, session_id=s) for s in ("s0", "s1")] == [
            "gen0",
            "gen1",
        ]

        failed = await asyncio.wait_for(router.pull_model_state_dict(4), timeout=5.0)
        assert failed == [GeneratorIncarnation(0, 0), GeneratorIncarnation(1, 0)]

        # s0's generator failed, so its next turn moves to the survivor.
        assert _route(router, session_id="s0") == "gen2"
        # s1's generator failed too, so releasing s1 calls no generator.
        await router.release_session("s1")
        assert actors[1].release_sessions.calls == []

    asyncio.run(_run())


def test_pull_logs_a_failure_while_a_slow_generator_still_loads(caplog):
    async def _run():
        actors = [_Actor("gen0", raises_prefetch=True), _Actor("gen1", wait_pull=True)]
        router = _router(actors)
        pull = asyncio.create_task(router.pull_model_state_dict(4))
        await actors[1].load_model_state_dict.started.wait()

        assert [record.getMessage() for record in caplog.records] == [
            "Generator 0 failed to load policy version 4"
        ]

        actors[1].load_model_state_dict.release.set()
        with pytest.raises(RuntimeError, match=r"Generators \[0\]"):
            await asyncio.wait_for(pull, timeout=5.0)

    with caplog.at_level(logging.ERROR, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())


@pytest.mark.parametrize(
    ("min_healthy_generators", "training_goes_on"), [(1, True), (2, False)]
)
def test_report_failure_takes_a_generator_out_of_routing_once(
    min_healthy_generators, training_goes_on
):
    """Monarch reports one dead process once per failed mesh, so a repeat report changes nothing."""

    async def _run():
        router = _router(
            [_Actor("gen0"), _Actor("gen1")],
            min_healthy_generators=min_healthy_generators,
        )

        gen0 = GeneratorIncarnation(0, 0)
        assert router.report_failure(gen0) is training_goes_on
        assert router.report_failure(gen0) is training_goes_on

        assert _route(router) == "gen1"
        assert await asyncio.wait_for(router.next_failed_generator(), timeout=5) == gen0
        assert router._failed_generators.empty()

    asyncio.run(_run())


def _restarted(name: str, **kwargs) -> ServiceHandle:
    """A restarted single-rank generator, whose engine loop keeps running."""

    async def running():
        await asyncio.Event().wait()

    actor = _Actor(name, **kwargs)
    actor.wait_engine_loop = _StreamEndpoint(running)
    return ServiceHandle(all_ranks=actor, rank0=actor)


def test_a_joining_generator_gets_turns_only_after_its_first_pull():
    async def _run():
        router = _router([_Actor("gen0"), _Actor("gen1")], min_healthy_generators=1)
        router.report_failure(GeneratorIncarnation(1, 0))
        restarted = _restarted("gen1_r1")
        await router.join_generator(GeneratorIncarnation(1, 1), restarted)

        assert restarted.all_ranks.start_engine_loop.calls == [((), {})]
        assert {_route(router) for _ in range(4)} == {"gen0"}
        failed = await asyncio.wait_for(router.pull_model_state_dict(3), timeout=5)
        assert failed == []
        assert restarted.all_ranks.load_model_state_dict.calls == [
            ((3,), {"drain": True})
        ]
        assert {_route(router) for _ in range(4)} == {"gen0", "gen1_r1"}

    asyncio.run(_run())


def test_a_report_from_a_replaced_incarnation_changes_nothing():
    async def _run():
        router = _router([_Actor("gen0"), _Actor("gen1")], min_healthy_generators=1)
        router.report_failure(GeneratorIncarnation(1, 0))
        await router.join_generator(GeneratorIncarnation(1, 1), _restarted("gen1_r1"))
        await asyncio.wait_for(router.pull_model_state_dict(3), timeout=5)

        # The replaced incarnation's dead processes report after the restart joined.
        assert router.report_failure(GeneratorIncarnation(1, 0)) is True

        assert {_route(router) for _ in range(4)} == {"gen0", "gen1_r1"}
        assert await asyncio.wait_for(
            router.next_failed_generator(), timeout=5
        ) == GeneratorIncarnation(1, 0)
        assert router._failed_generators.empty()

    asyncio.run(_run())


def test_a_joining_generator_whose_first_pull_fails_leaves_routing_again():
    async def _run():
        router = _router([_Actor("gen0"), _Actor("gen1")], min_healthy_generators=1)
        router.report_failure(GeneratorIncarnation(1, 0))
        await router.join_generator(
            GeneratorIncarnation(1, 1), _restarted("gen1_r1", raises_pull=True)
        )

        failed = await asyncio.wait_for(router.pull_model_state_dict(3), timeout=5)

        assert failed == [GeneratorIncarnation(1, 1)]
        assert {_route(router) for _ in range(4)} == {"gen0"}
        failures = [
            await asyncio.wait_for(router.next_failed_generator(), timeout=5)
            for _ in range(2)
        ]
        assert failures == [GeneratorIncarnation(1, 0), GeneratorIncarnation(1, 1)]

    asyncio.run(_run())
