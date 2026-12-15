# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import logging

import pytest

from torchtitan.rl.actors.system import GeneratorIncarnation, ServiceHandle
from torchtitan.rl.routing import inter_generator
from torchtitan.rl.routing.inter_generator import GeneratorHealth, InterGeneratorRouter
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
        self.start_engine_loop = _Endpoint()
        self.wait_engine_loop = _StreamEndpoint(_runs_until_close)
        self.sync_log_step = _Endpoint()
        self.release_groups = _Endpoint()
        self.close = _Endpoint()


def _router(actors, *, strategy=None, hot_swap=False) -> InterGeneratorRouter:
    return InterGeneratorRouter(
        InterGeneratorRouter.Config(
            strategy=strategy or LeastLoadedRoutingStrategy.Config(),
            hot_swap=hot_swap,
        ),
        generators=[ServiceHandle(all_ranks=actor, rank0=actor) for actor in actors],
    )


def _health(
    index: int, incarnation: int = 0, *, joining: bool = False
) -> GeneratorHealth:
    """Generator `index`'s entry in the router's scan at `incarnation` while it has no failure."""
    return GeneratorHealth(
        generator=GeneratorIncarnation(index=index, incarnation=incarnation),
        failure=None,
        joining=joining,
    )


def _failures(router) -> dict[int, BaseException]:
    """Each failed generator's index and failure in the router's scan."""
    return {
        g.generator.index: g.failure
        for g in router.generator_health()
        if g.failure is not None
    }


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
        await router.start_engine_loop()

        pull_task = asyncio.create_task(router.pull_model_state_dict(1))
        await asyncio.wait_for(
            actors[0].load_model_state_dict.started.wait(), timeout=1.0
        )
        # gen1's pull doesn't wait for gen0's.
        await asyncio.wait_for(
            actors[1].load_model_state_dict.started.wait(), timeout=1.0
        )

        async def gen1_pulled() -> None:
            while router._generators[1].draining:
                await asyncio.sleep(0.001)

        await asyncio.wait_for(gen1_pulled(), timeout=1.0)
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
        await router.start_engine_loop()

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
        await router.start_engine_loop()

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
        await router.start_engine_loop()

        await router.pull_model_state_dict(1)

        assert not router._generators[0].draining

    asyncio.run(_run())


def test_pull_model_state_dict_pulls_every_generator():
    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        router = _router(actors)
        await router.start_engine_loop()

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


async def _runs_until_close():
    await asyncio.Event().wait()


async def _crashed():
    raise RuntimeError("engine loop crashed")


async def _exited():
    return None


@pytest.mark.parametrize(
    "gen0_ranks, error",
    [
        # A TP peer of the crashed rank stays in a collective and never replies.
        ((_crashed, _runs_until_close), "engine loop crashed"),
        ((_exited, _exited), "generator_0's engine loop exited before close"),
        (None, "'_Actor' object has no attribute 'wait_engine_loop'"),
    ],
    ids=["crash", "exit", "bug"],
)
def test_the_watch_records_whatever_ends_an_engine_loop_before_close(gen0_ranks, error):
    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        if gen0_ranks is None:
            del actors[0].wait_engine_loop
        else:
            actors[0].wait_engine_loop = _StreamEndpoint(*gen0_ranks)
        router = _router(actors)

        await router.start_engine_loop()
        await asyncio.wait_for(router._generators[0].watch, timeout=5)

        assert {i: str(e) for i, e in _failures(router).items()} == {0: error}
        assert not router._generators[1].watch.done()

    asyncio.run(_run())


def test_pull_records_and_logs_every_generator_whose_pull_fails(caplog):
    async def _run():
        actors = [
            _Actor("gen0", raises_pull=True),
            _Actor("gen1", raises_prefetch=True),
            _Actor("gen2"),
        ]
        router = _router(actors)
        await router.start_engine_loop()

        await asyncio.wait_for(router.pull_model_state_dict(4), timeout=5.0)

        assert {i: str(e) for i, e in _failures(router).items()} == {
            0: "endpoint failed",
            1: "endpoint failed",
        }
        assert actors[1].load_model_state_dict.calls == []
        assert actors[2].load_model_state_dict.calls == [((4,), {"drain": True})]
        assert [h.draining for h in router._generators] == [False, False, False]

    with caplog.at_level(logging.ERROR, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())
    assert sorted(record.getMessage() for record in caplog.records) == [
        "generator_0 failed to load policy version 4",
        "generator_1 failed to load policy version 4",
    ]


def test_pull_logs_a_failure_while_a_slow_generator_still_loads(caplog):
    async def _run():
        actors = [_Actor("gen0", raises_prefetch=True), _Actor("gen1", wait_pull=True)]
        router = _router(actors)
        await router.start_engine_loop()
        pull = asyncio.create_task(router.pull_model_state_dict(4))
        await asyncio.wait_for(router._generators[0].failed.wait(), timeout=5.0)

        assert not pull.done()
        assert [record.getMessage() for record in caplog.records] == [
            "generator_0 failed to load policy version 4"
        ]

        actors[1].load_model_state_dict.release.set()
        await asyncio.wait_for(pull, timeout=5.0)

    with caplog.at_level(logging.ERROR, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())


def test_pull_skips_the_load_of_a_generator_that_failed_during_its_prefetch():
    """gen0's failure is recorded while gen0's prefetch reads, so gen0 never gets the load."""

    async def _run():
        actors = [_Actor("gen0", wait_prefetch=True), _Actor("gen1")]
        router = _router(actors)
        await router.start_engine_loop()
        pull = asyncio.create_task(router.pull_model_state_dict(4))
        await actors[0].prefetch_model_state_dict.started.wait()

        inter_generator._mark_failed(
            router._generators[0],
            what="to run its engine loop",
            error=RuntimeError("engine loop crashed"),
        )
        actors[0].prefetch_model_state_dict.release.set()
        await asyncio.wait_for(pull, timeout=5.0)

        assert actors[0].load_model_state_dict.calls == []
        assert actors[1].load_model_state_dict.calls == [((4,), {"drain": True})]

    asyncio.run(_run())


@pytest.mark.parametrize("stuck_in", ["prefetch", "load"])
def test_pull_stops_waiting_for_a_generator_once_its_watch_records_a_failure(stuck_in):
    """gen0's prefetch or load waits forever behind a TP peer whose engine loop crashes meanwhile."""

    async def _run():
        peer_crashed = asyncio.Event()

        async def crashes_mid_pull():
            await peer_crashed.wait()
            raise RuntimeError("engine loop crashed")

        actors = [
            _Actor(
                "gen0",
                wait_prefetch=stuck_in == "prefetch",
                wait_pull=stuck_in == "load",
            ),
            _Actor("gen1"),
        ]
        actors[0].wait_engine_loop = _StreamEndpoint(
            crashes_mid_pull, _runs_until_close
        )
        router = _router(actors)
        await router.start_engine_loop()
        pull = asyncio.create_task(router.pull_model_state_dict(4))
        stuck = getattr(actors[0], f"{stuck_in}_model_state_dict")
        await asyncio.wait_for(stuck.started.wait(), timeout=5.0)

        peer_crashed.set()
        await asyncio.wait_for(pull, timeout=5.0)

        assert {i: str(e) for i, e in _failures(router).items()} == {
            0: "engine loop crashed"
        }
        assert len(actors[0].load_model_state_dict.calls) == (stuck_in == "load")
        assert actors[1].load_model_state_dict.calls == [((4,), {"drain": True})]

    asyncio.run(_run())


def test_a_generators_first_failure_is_logged_once_and_ends_its_watch(caplog):
    """gen0's pull fails, which is logged with its traceback, and gen0's watch stops without a second record."""

    async def _run():
        actors = [_Actor("gen0", raises_pull=True), _Actor("gen1")]
        router = _router(actors)
        await router.start_engine_loop()
        await asyncio.wait_for(router.pull_model_state_dict(4), timeout=5.0)
        await asyncio.wait_for(router._generators[0].watch, timeout=5.0)

        assert {i: str(e) for i, e in _failures(router).items()} == {
            0: "endpoint failed"
        }
        assert not router._generators[1].watch.done()

    with caplog.at_level(logging.INFO, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())
    assert [
        (record.getMessage(), record.exc_info is not None)
        for record in caplog.records
        if record.name == inter_generator.__name__
    ] == [("generator_0 failed to load policy version 4", True)]


def test_a_watch_and_a_pull_failing_together_keep_the_first_error_and_log_the_second_at_info_without_a_traceback(
    caplog,
):
    """gen0's watch and prefetch fail with different errors before either waiter resumes, and only the first counts."""
    crash = RuntimeError("engine loop crashed")

    async def _run():
        both_fail = asyncio.Event()

        async def crashes():
            await both_fail.wait()
            raise crash

        actors = [
            _Actor("gen0", wait_prefetch=True, raises_prefetch=True),
            _Actor("gen1"),
        ]
        actors[0].wait_engine_loop = _StreamEndpoint(crashes)
        router = _router(actors)
        await router.start_engine_loop()
        pull = asyncio.create_task(router.pull_model_state_dict(4))
        await asyncio.wait_for(
            actors[0].prefetch_model_state_dict.started.wait(), timeout=5.0
        )

        both_fail.set()
        actors[0].prefetch_model_state_dict.release.set()
        await asyncio.wait_for(pull, timeout=5.0)
        await asyncio.wait_for(router._generators[0].watch, timeout=5.0)

        assert router._generators[0].failure is crash

    with caplog.at_level(logging.INFO, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())
    assert [
        (record.levelno, record.exc_info[1] if record.exc_info else None)
        for record in caplog.records
        if record.name == inter_generator.__name__
    ] == [(logging.ERROR, crash), (logging.INFO, None)]


_WAITING_CALLS = {
    "prefetch_model_state_dict": lambda router: router.pull_model_state_dict(4),
    "load_model_state_dict": lambda router: router.pull_model_state_dict(4),
    "sync_log_step": lambda router: router.sync_log_step(3),
    "release_groups": lambda router: router.release_groups([5]),
    "release_sessions": lambda router: router.release_session("s0"),
}


@pytest.mark.parametrize("endpoint", list(_WAITING_CALLS))
def test_a_failure_another_call_records_ends_every_call_still_waiting_on_that_generator(
    endpoint,
):
    """gen0's call waits forever while its watch runs, until a failed call to gen0 records its failure."""

    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        setattr(actors[0], endpoint, _Endpoint(wait=True))
        recorder = "release_groups" if endpoint == "sync_log_step" else "sync_log_step"
        setattr(actors[0], recorder, _Endpoint(raises=True))
        router = _router(actors, strategy=StickySessionRoutingStrategy.Config())
        await router.start_engine_loop()
        assert _route(router, session_id="s0") == "gen0"
        waiting = asyncio.create_task(_WAITING_CALLS[endpoint](router))
        await asyncio.wait_for(getattr(actors[0], endpoint).started.wait(), timeout=5)

        await asyncio.wait_for(_WAITING_CALLS[recorder](router), timeout=5)
        await asyncio.wait_for(waiting, timeout=5)

        assert {i: str(e) for i, e in _failures(router).items()} == {
            0: "endpoint failed"
        }

    asyncio.run(_run())


@pytest.mark.parametrize(
    "endpoint, call",
    [
        ("start_engine_loop", lambda router: router.start_engine_loop()),
        ("sync_log_step", lambda router: router.sync_log_step(3)),
        ("release_groups", lambda router: router.release_groups([5])),
        ("release_sessions", lambda router: router.release_session("s0")),
        ("prefetch_model_state_dict", lambda router: router.pull_model_state_dict(4)),
        ("load_model_state_dict", lambda router: router.pull_model_state_dict(4)),
    ],
)
def test_a_failed_call_takes_only_its_generator_out_of_routing(endpoint, call):
    """The failure is recorded on gen0 alone, and later fan-outs and turns skip gen0."""

    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        setattr(actors[0], endpoint, _Endpoint(raises=True))
        router = _router(actors, strategy=StickySessionRoutingStrategy.Config())
        if endpoint != "start_engine_loop":
            await router.start_engine_loop()
        assert _route(router, session_id="s0") == "gen0"

        await asyncio.wait_for(call(router), timeout=5)
        await router.sync_log_step(9)

        assert {i: str(e) for i, e in _failures(router).items()} == {
            0: "endpoint failed"
        }
        assert ((9,), {}) not in actors[0].sync_log_step.calls
        assert actors[1].sync_log_step.calls[-1] == ((9,), {})
        assert _route(router, session_id="s0") == "gen1"

    asyncio.run(_run())


def test_an_engine_loop_start_that_never_returns_takes_its_generator_out_of_routing(
    monkeypatch,
):
    """gen0's start times out, which is recorded as its failure, and later fan-outs and turns skip gen0."""
    monkeypatch.setattr(inter_generator, "_START_TIMEOUT_S", 0.01)

    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        actors[0].start_engine_loop = _Endpoint(wait=True)
        router = _router(actors)

        await asyncio.wait_for(router.start_engine_loop(), timeout=5)
        await router.sync_log_step(9)

        assert {i: type(e) for i, e in _failures(router).items()} == {0: TimeoutError}
        assert actors[0].sync_log_step.calls == []
        assert actors[1].sync_log_step.calls == [((9,), {})]
        assert _route(router) == "gen1"

    asyncio.run(_run())


def test_reserve_routes_around_failed_generators_and_raises_once_none_is_left():
    router = _router(
        [_Actor("gen0"), _Actor("gen1")], strategy=StickySessionRoutingStrategy.Config()
    )
    assert _route(router, session_id="s0") == "gen0"

    inter_generator._mark_failed(
        router._generators[0],
        what="to run its engine loop",
        error=RuntimeError("gen0 failed"),
    )
    assert _route(router, session_id="s0") == "gen1"
    assert _route(router, session_id="s1") == "gen1"

    inter_generator._mark_failed(
        router._generators[1],
        what="to run its engine loop",
        error=RuntimeError("gen1 failed"),
    )
    with pytest.raises(RuntimeError, match="none is left to route to"):
        router.reserve("r", routing_session_id="s0")


def test_a_generator_has_reservations_until_its_turns_release_them():
    """A turn's reservation, and its failure reported after a restart joined, stay with the incarnation it reserved, so
    the restart in its slot holds no reservation and gets no failure."""

    async def _run():
        router = _router([_Actor("gen0"), _Actor("gen1")])
        await router.start_engine_loop()
        first = GeneratorIncarnation(index=0, incarnation=0)
        restart = GeneratorIncarnation(index=0, incarnation=1)
        assert router.reserve("turn", routing_session_id=None).name == "gen0"
        router.mark_failed("turn", error=RuntimeError("gen0 failed"))
        restart_actor = _Actor("gen0_r1")
        await router.join_generator(
            restart, handle=ServiceHandle(all_ranks=restart_actor, rank0=restart_actor)
        )

        assert router.has_reservations(first)
        assert not router.has_reservations(restart)
        router.mark_failed("turn", error=RuntimeError("turn failed"))
        router.release_reservation("turn")
        assert not router.has_reservations(first)
        assert router.generator_health()[0] == _health(0, 1, joining=True)

    asyncio.run(_run())


def test_a_repeated_or_unknown_release_changes_nothing():
    """A turn's repeat release, and a release of an id the router never reserved, free nothing more."""
    router = _router([_Actor("gen0"), _Actor("gen1")])
    assert router.reserve("r0", routing_session_id=None).name == "gen0"
    assert router.reserve("r1", routing_session_id=None).name == "gen1"

    router.release_reservation("r0")
    router.release_reservation("r0")
    router.release_reservation("never reserved")

    assert [h.reserved_load for h in router._generators] == [0, 1]
    assert list(router._reservations) == ["r1"]


def test_a_bug_in_building_a_call_raises_and_marks_nothing():
    actors = [_Actor("gen0"), _Actor("gen1")]
    # A misspelled endpoint name: the lookup fails before any call is awaited.
    del actors[0].sync_log_step
    router = _router(actors)

    with pytest.raises(ExceptionGroup) as excinfo:
        asyncio.run(router.sync_log_step(3))

    assert any(
        isinstance(e, AttributeError) and "sync_log_step" in str(e)
        for e in excinfo.value.exceptions
    )
    assert router.generator_health() == [_health(0), _health(1)]


@pytest.mark.parametrize(
    "close", [{"raises": True}, {"wait": True}], ids=["raises", "never_returns"]
)
def test_close_skips_failed_generators_and_logs_each_failed_close(
    close, caplog, monkeypatch
):
    """Close stops the watches, skips gen0, which failed, and logs gen1's failed or stuck close."""
    monkeypatch.setattr(inter_generator, "_CLOSE_TIMEOUT_S", 0.01)

    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1"), _Actor("gen2")]
        actors[1].close = _Endpoint(**close)
        router = _router(actors)
        await router.start_engine_loop()
        inter_generator._mark_failed(
            router._generators[0],
            what="to run its engine loop",
            error=RuntimeError("gen0 failed"),
        )

        await asyncio.wait_for(router.close_generators(), timeout=5)

        assert [len(actor.close.calls) for actor in actors] == [0, 1, 1]
        assert all(h.watch.cancelled() for h in router._generators)

    with caplog.at_level(logging.ERROR, logger="torchtitan.rl.routing.inter_generator"):
        asyncio.run(_run())
    assert [record.getMessage() for record in caplog.records] == [
        "generator_0 failed to run its engine loop",
        "generator_1 failed to close",
    ]


def test_mark_failed_takes_the_generator_of_a_reservation_out_of_routing(caplog):
    """A turn's report takes its generator out before release, and a repeat keeps the first error and gets one line."""
    router = _router([_Actor("gen0"), _Actor("gen1")])
    assert router.reserve("r0", routing_session_id=None).name == "gen0"
    first, second = RuntimeError("crashed"), RuntimeError("crashed again")

    with caplog.at_level(logging.INFO, logger=inter_generator.__name__):
        router.mark_failed("r0", error=first)
        router.mark_failed("r0", error=second)
    router.release_reservation("r0")

    assert _failures(router) == {0: first}
    assert _route(router) == "gen1"
    assert [
        (record.getMessage(), record.exc_info is not None)
        for record in caplog.records
        if record.name == inter_generator.__name__
    ] == [
        ("generator_0 failed request r0", True),
        (
            "generator_0 failed request r0 after leaving routing: "
            "RuntimeError('crashed again')",
            False,
        ),
    ]


@pytest.mark.parametrize("first_pull_fails", [False, True])
def test_a_restart_gets_the_router_calls_but_no_turns_until_its_first_pull_succeeds(
    first_pull_fails,
):
    """The scan lists the joining restart with no failure, and its first pull lets it take turns or takes it out."""

    async def _run():
        router = await _router_with_gen0_failed()
        restart = _Actor("gen0_r1", raises_pull=first_pull_fails)
        restart.start_engine_loop = _Endpoint(wait=True)

        join = asyncio.create_task(
            router.join_generator(
                GeneratorIncarnation(index=0, incarnation=1),
                handle=ServiceHandle(all_ranks=restart, rank0=restart),
            )
        )
        await asyncio.wait_for(restart.start_engine_loop.started.wait(), timeout=5)
        await router.sync_log_step(2)
        restart.start_engine_loop.release.set()
        await asyncio.wait_for(join, timeout=5)
        await router.sync_log_step(3)

        # The restart gets no fan-out before its engine loop runs.
        assert restart.sync_log_step.calls == [((3,), {})]
        assert router.generator_health()[0] == _health(0, 1, joining=True)
        assert [_route(router) for _ in range(2)] == ["gen1", "gen1"]

        await asyncio.wait_for(router.pull_model_state_dict(4), timeout=5)

        if first_pull_fails:
            assert {i: str(e) for i, e in _failures(router).items()} == {
                0: "endpoint failed"
            }
            assert _route(router) == "gen1"
        else:
            assert router.generator_health() == [_health(0, 1), _health(1)]
            # Never chosen yet, the restart wins the tie between two idle generators.
            assert _route(router) == "gen0_r1"

    asyncio.run(_run())


def test_a_restart_takes_no_turns_while_its_first_load_runs():
    """A restart stays joining from its prefetch until its first load returns, so turns go to the other generator."""

    async def _run():
        router = await _router_with_gen0_failed()
        restart = _Actor("gen0_r1", wait_pull=True)
        await router.join_generator(
            GeneratorIncarnation(index=0, incarnation=1),
            handle=ServiceHandle(all_ranks=restart, rank0=restart),
        )
        pull = asyncio.create_task(router.pull_model_state_dict(4))
        await asyncio.wait_for(restart.load_model_state_dict.started.wait(), timeout=5)

        assert router.generator_health()[0] == _health(0, 1, joining=True)
        assert _route(router) == "gen1"
        restart.load_model_state_dict.release.set()
        await asyncio.wait_for(pull, timeout=5)
        assert router.generator_health()[0] == _health(0, 1)

    asyncio.run(_run())


def test_a_restart_whose_failure_is_recorded_as_its_first_load_returns_stays_out(
    caplog,
):
    """The restart's first load returns as its failure is recorded, so it gets no turns and no healthy log."""

    async def _run():
        router = await _router_with_gen0_failed()
        restart = _Actor("gen0_r1")
        await router.join_generator(
            GeneratorIncarnation(index=0, incarnation=1),
            handle=ServiceHandle(all_ranks=restart, rank0=restart),
        )

        async def load_as_the_watch_fails(*args, **kwargs):
            inter_generator._mark_failed(
                router._generators[0],
                what="to run its engine loop",
                error=RuntimeError("engine loop crashed"),
            )

        restart.load_model_state_dict.call_one = load_as_the_watch_fails
        await asyncio.wait_for(router.pull_model_state_dict(4), timeout=5)

        assert {i: str(e) for i, e in _failures(router).items()} == {
            0: "engine loop crashed"
        }
        assert _route(router) == "gen1"

    with caplog.at_level(logging.INFO, logger=inter_generator.__name__):
        asyncio.run(_run())
    assert not [r for r in caplog.records if "healthy again" in r.getMessage()]


def test_a_restart_whose_engine_loop_fails_to_start_joins_with_that_failure():
    """The scan lists the failed start as the restart's failure, and turns go to the other generator."""

    async def _run():
        router = await _router_with_gen0_failed()
        restart = _Actor("gen0_r1")
        restart.start_engine_loop = _Endpoint(raises=True)

        await router.join_generator(
            GeneratorIncarnation(index=0, incarnation=1),
            handle=ServiceHandle(all_ranks=restart, rank0=restart),
        )

        assert {i: str(e) for i, e in _failures(router).items()} == {
            0: "endpoint failed"
        }
        assert _route(router) == "gen1"

    asyncio.run(_run())


async def _router_with_gen0_failed() -> InterGeneratorRouter:
    """gen0 and gen1 with their engine loops started, and gen0's failure recorded, ready for gen0's restart."""
    router = _router([_Actor("gen0"), _Actor("gen1")])
    await router.start_engine_loop()
    inter_generator._mark_failed(
        router._generators[0],
        what="to run its engine loop",
        error=RuntimeError("gen0 failed"),
    )
    return router


@pytest.mark.parametrize(
    "gen0_failed, incarnation, joins",
    [
        (False, 1, False),
        (True, 0, False),
        # Restart 1 raised before it joined, so the slot still holds the failed incarnation 0.
        (True, 2, True),
    ],
    ids=["gen0_not_failed", "incarnation_not_newer", "incarnation_two_newer"],
)
def test_a_join_replaces_only_a_failed_earlier_incarnation(
    gen0_failed, incarnation, joins
):
    """A restart's join raises unless the generator in its slot failed at an earlier incarnation."""

    async def _run():
        if gen0_failed:
            router = await _router_with_gen0_failed()
        else:
            router = _router([_Actor("gen0"), _Actor("gen1")])
        restart = _Actor(f"gen0_r{incarnation}")
        join = router.join_generator(
            GeneratorIncarnation(index=0, incarnation=incarnation),
            handle=ServiceHandle(all_ranks=restart, rank0=restart),
        )
        if joins:
            await join
            assert router.generator_health()[0] == _health(0, incarnation, joining=True)
        else:
            with pytest.raises(AssertionError, match="can only replace a failed"):
                await join

    asyncio.run(_run())


def test_a_join_refused_after_its_engine_start_leaves_the_restart_out_and_unwatched(
    monkeypatch,
):
    """Close begins while restart 1 starts, so restart 1 stays out with no watch."""

    async def _run():
        router = await _router_with_gen0_failed()
        # gen1's close waits, so close is still running once it took its snapshot of the watches.
        router._generators[1].actor.close = _Endpoint(wait=True)
        started: list[inter_generator._GeneratorHandle] = []
        start_engine_loop = inter_generator._start_engine_loop

        async def record_and_start(h: inter_generator._GeneratorHandle) -> bool:
            started.append(h)
            return await start_engine_loop(h)

        monkeypatch.setattr(inter_generator, "_start_engine_loop", record_and_start)
        restart = _Actor("gen0_r1")
        restart.start_engine_loop = _Endpoint(wait=True)
        join = asyncio.create_task(
            router.join_generator(
                GeneratorIncarnation(index=0, incarnation=1),
                handle=ServiceHandle(all_ranks=restart, rank0=restart),
            )
        )
        await asyncio.wait_for(restart.start_engine_loop.started.wait(), timeout=5)
        close = asyncio.create_task(router.close_generators())
        close_waits = router._generators[1].actor.close
        await asyncio.wait_for(close_waits.started.wait(), timeout=5)
        restart.start_engine_loop.release.set()

        await asyncio.wait_for(join, timeout=5)
        assert started[0].watch is None
        assert router._generators[0].generator == GeneratorIncarnation(
            index=0, incarnation=0
        )
        close_waits.release.set()
        await asyncio.wait_for(close, timeout=5)

    asyncio.run(_run())


def test_an_engine_loop_that_starts_after_close_began_gets_no_watch():
    """gen1's start returns once close took its snapshot of the watches, so nothing watches gen1 after close."""

    async def _run():
        actors = [_Actor("gen0"), _Actor("gen1")]
        actors[1].start_engine_loop = _Endpoint(wait=True)
        router = _router(actors)
        start = asyncio.create_task(router.start_engine_loop())
        await asyncio.wait_for(actors[1].start_engine_loop.started.wait(), timeout=5)
        await asyncio.wait_for(router.close_generators(), timeout=5)
        actors[1].start_engine_loop.release.set()
        await asyncio.wait_for(start, timeout=5)

        assert router._generators[1].watch is None

    asyncio.run(_run())
