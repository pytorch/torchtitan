# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import logging
from types import SimpleNamespace

import pytest

from torchtitan.rl.actors.system import GeneratorIncarnation
from torchtitan.rl.routing.inter_generator import GeneratorHealth
from torchtitan.rl.scheduling import generator_scheduler
from torchtitan.rl.scheduling.generator_scheduler import GeneratorScheduler

_ERRORS = {index: RuntimeError(f"generator {index} failed") for index in range(3)}


def _restart(
    generator: GeneratorIncarnation, failure: BaseException | None = None
) -> GeneratorHealth:
    """The scan entry of `generator`, a restart waiting for its first pull, failed with `failure` unless it is None."""
    return GeneratorHealth(generator=generator, failure=failure, joining=True)


def _failures(
    *indices: int, restart: GeneratorHealth | None = None
) -> list[GeneratorHealth]:
    """The router's scan of three generators, of which those at `indices` failed, with `restart` in its slot."""
    health = [
        GeneratorHealth(
            generator=GeneratorIncarnation(index=index, incarnation=0),
            failure=_ERRORS[index] if index in indices else None,
            joining=False,
        )
        for index in range(3)
    ]
    if restart is not None:
        health[restart.generator.index] = restart
    return health


_FIRST, _FIRST_RESTART, _SECOND_RESTART = (
    GeneratorIncarnation(index=1, incarnation=incarnation) for incarnation in range(3)
)


async def _stop_at_once(index: int) -> None:
    pass


def _scheduler(
    *scans: list[GeneratorHealth],
    min_healthy_generators: int | None,
    stop_generator=_stop_at_once,
    turn_waits: bool = False,
) -> GeneratorScheduler:
    """A scheduler whose scans replay `scans`, repeating the last, and whose reservation queries return `turn_waits`."""
    remaining = list(scans)

    async def generator_health() -> list[GeneratorHealth]:
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    async def has_reservations(generator: GeneratorIncarnation) -> bool:
        return turn_waits

    return GeneratorScheduler.Config(
        min_healthy_generators=min_healthy_generators
    ).build(
        generator_router=SimpleNamespace(
            generator_health=SimpleNamespace(call_one=generator_health),
            has_reservations=SimpleNamespace(call_one=has_reservations),
        ),
        actor_system=SimpleNamespace(stop_generator=stop_generator),
    )


@pytest.mark.parametrize(
    "released_at_s, ends_the_run",
    [(29.9, False), (30.1, True)],
    ids=["released_just_before_the_grace_ends", "still_recorded_when_the_grace_ends"],
)
def test_a_failed_stop_asks_once_about_its_generator_when_the_grace_ends(
    released_at_s, ends_the_run, monkeypatch, caplog
) -> None:
    """A failed stop asks once, when the 30s grace ends, whether a reservation on its generator is still recorded."""
    caplog.set_level(logging.INFO, logger=generator_scheduler.__name__)
    now_s = 0.0
    queries: list[tuple[GeneratorIncarnation, float]] = []
    stop_error = RuntimeError("stop failed")

    async def has_reservations(generator: GeneratorIncarnation) -> bool:
        queries.append((generator, now_s))
        return now_s < released_at_s

    async def stop_generator(index: int) -> None:
        raise stop_error

    async def sleep(seconds: float) -> None:
        nonlocal now_s
        now_s += seconds

    scheduler = GeneratorScheduler.Config(min_healthy_generators=2).build(
        generator_router=SimpleNamespace(
            has_reservations=SimpleNamespace(call_one=has_reservations)
        ),
        actor_system=SimpleNamespace(stop_generator=stop_generator),
    )
    # The scheduler's sleeps advance the test's clock instead of waiting.
    monkeypatch.setattr(generator_scheduler, "asyncio", SimpleNamespace(sleep=sleep))
    stop = asyncio.wait_for(scheduler._stop(_FIRST_RESTART), timeout=5)

    if ends_the_run:
        with pytest.raises(
            RuntimeError, match="a reservation on it is still recorded"
        ) as excinfo:
            asyncio.run(stop)
        assert excinfo.value.__cause__ is stop_error
    else:
        assert asyncio.run(stop) is False
    assert queries == [(_FIRST_RESTART, 30.0)]
    # The actor system logs the stop and its failure with the traceback, so the scheduler logs nothing.
    assert caplog.messages == []


@pytest.mark.parametrize(
    "min_healthy_generators, failed, match",
    [
        (2, (1,), None),
        (
            2,
            (2, 0),
            r"Generators \[generator_0, generator_2\] failed, leaving 1 of 3 healthy where 2 are required",
        ),
        (
            None,
            (1,),
            r"Generators \[generator_1\] failed, leaving 2 of 3 healthy where 3 are required",
        ),
    ],
    ids=["above_minimum", "below_minimum", "unset_minimum"],
)
def test_a_scan_below_the_minimum_raises_naming_every_failed_generator(
    min_healthy_generators, failed, match
) -> None:
    """The error names every failed generator and chains from the lowest failure."""
    scheduler = _scheduler(
        _failures(*failed), min_healthy_generators=min_healthy_generators
    )

    if match is None:
        asyncio.run(scheduler.check())
        return
    with pytest.raises(RuntimeError, match=match) as excinfo:
        asyncio.run(scheduler.check())
    assert excinfo.value.__cause__ is _ERRORS[min(failed)]


@pytest.mark.parametrize(
    "stop_error, turn_waits",
    [
        (None, False),
        (TimeoutError("stop timed out"), True),
        (TimeoutError("stop timed out"), False),
        (RuntimeError("stop failed"), True),
        (RuntimeError("stop failed"), False),
    ],
    ids=[
        "stops",
        "timed_out_with_a_turn_waiting",
        "timed_out_with_no_turn_waiting",
        "failed_with_a_turn_waiting",
        "failed_with_no_turn_waiting",
    ],
)
def test_scans_stop_each_failed_generator_once_and_end_on_a_failed_stop_a_turn_waits_on(
    stop_error, turn_waits, monkeypatch
) -> None:
    """One stop per failure until too few remain, and a failed stop ends the run only if a reservation on it
    outlasts the grace."""
    monkeypatch.setattr(generator_scheduler, "_GENERATOR_POLL_INTERVAL_S", 0)
    monkeypatch.setattr(generator_scheduler, "_TURN_GRACE_S", 0)
    stops: list[int] = []

    async def stop_generator(index: int) -> None:
        stops.append(index)
        if stop_error is not None:
            raise stop_error

    scheduler = _scheduler(
        _failures(),
        _failures(1),
        _failures(1),
        _failures(1, 2),
        _failures(1, 2),
        _failures(0, 1, 2),
        min_healthy_generators=1,
        stop_generator=stop_generator,
        turn_waits=turn_waits,
    )

    ends_at_the_stop = stop_error is not None and turn_waits
    match = (
        "Stopping generator_1 failed while a reservation on it is still recorded"
        if ends_at_the_stop
        else r"Generators \[generator_0, generator_1, generator_2\] failed"
    )
    with pytest.raises(RuntimeError, match=match) as excinfo:
        asyncio.run(asyncio.wait_for(scheduler.run(), timeout=5))

    assert stops == ([1] if ends_at_the_stop else [1, 2])
    if ends_at_the_stop:
        assert excinfo.value.__cause__ is stop_error


def test_close_cancels_the_stops_the_loop_leaves_running(monkeypatch) -> None:
    """Generator 1's stop never returns: the loop's end at a scan below the minimum leaves it running for close()."""
    monkeypatch.setattr(generator_scheduler, "_GENERATOR_POLL_INTERVAL_S", 0)
    stop_cancelled = False

    async def stop_generator(index: int) -> None:
        nonlocal stop_cancelled
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stop_cancelled = True
            raise

    scheduler = _scheduler(
        _failures(1),
        _failures(0, 1),
        min_healthy_generators=2,
        stop_generator=stop_generator,
    )

    async def run() -> None:
        with pytest.raises(
            RuntimeError, match=r"Generators \[generator_0, generator_1\]"
        ):
            await asyncio.wait_for(scheduler.run(), timeout=5)
        assert not stop_cancelled
        await asyncio.wait_for(scheduler.close(), timeout=5)
        assert stop_cancelled

    asyncio.run(run())


@pytest.mark.parametrize(
    "scans, recovery_runs, recovered",
    [
        ([_failures(1)], False, [_FIRST]),
        ([_failures(1), _failures(1)], True, [_FIRST]),
        ([_failures(1), _failures(1)], False, [_FIRST]),
        ([_failures(1), _failures(restart=_restart(_FIRST_RESTART))], False, [_FIRST]),
        (
            [_failures(1), _failures(restart=_restart(_FIRST_RESTART, _ERRORS[1]))],
            False,
            [_FIRST, _FIRST_RESTART],
        ),
        (
            [_failures(1), _failures(restart=_restart(_FIRST_RESTART, _ERRORS[1]))],
            True,
            [_FIRST],
        ),
        (
            [_failures(1), _failures(2, restart=_restart(_FIRST_RESTART, _ERRORS[1]))],
            True,
            [_FIRST, GeneratorIncarnation(index=2, incarnation=0)],
        ),
    ],
    ids=[
        "new_failure",
        "its_recovery_runs",
        "its_recovery_ended",
        "joining_restart",
        "failed_restart",
        "failed_restart_while_its_slot_recovers",
        "other_slot_while_one_recovers",
    ],
)
def test_each_failed_incarnation_gets_one_recovery_once_none_runs_on_its_slot(
    scans, recovery_runs, recovered, monkeypatch
) -> None:
    """A failed incarnation gets one recovery once its slot's last one ends, and a joining restart gets none."""
    monkeypatch.setattr(generator_scheduler, "_GENERATOR_POLL_INTERVAL_S", 0)
    started: list[GeneratorIncarnation] = []

    async def recover(generator: GeneratorIncarnation) -> None:
        started.append(generator)
        if recovery_runs:
            await asyncio.Event().wait()

    # After `scans`, every generator fails, which ends the run.
    scheduler = _scheduler(*scans, _failures(0, 1, 2), min_healthy_generators=1)
    scheduler._recover = recover

    with pytest.raises(
        RuntimeError,
        match=r"Generators \[generator_0, generator_1, generator_2\] failed",
    ):
        asyncio.run(asyncio.wait_for(scheduler.run(), timeout=5))
    assert started == recovered


def test_a_restart_waiting_for_its_first_pull_counts_as_unhealthy() -> None:
    """Generator 0's restart has no failure of its own yet, so with generator 2 failed one of three is healthy."""
    scan = _failures(2, restart=_restart(GeneratorIncarnation(index=0, incarnation=1)))
    scheduler = _scheduler(scan, min_healthy_generators=2)

    with pytest.raises(
        RuntimeError,
        match=r"Generators \[generator_2\] failed, leaving 1 of 3 healthy",
    ) as excinfo:
        asyncio.run(scheduler.check())
    assert excinfo.value.__cause__ is _ERRORS[2]


def test_the_error_names_a_failed_restart_as_the_router_does() -> None:
    """Generator 1's first restart and generator 2 failed, so one of three is healthy where two are required."""
    scan = _failures(2, restart=_restart(_FIRST_RESTART, _ERRORS[1]))
    scheduler = _scheduler(scan, min_healthy_generators=2)

    with pytest.raises(
        RuntimeError,
        match=r"Generators \[generator_1_r1, generator_2\] failed, leaving 1 of 3 healthy where 2 are required",
    ):
        asyncio.run(scheduler.check())


@pytest.mark.parametrize(
    "failed, max_restarts, failing, events, logged",
    [
        (
            _FIRST,
            1,
            set(),
            [
                ("stop", 1),
                ("restart", _FIRST_RESTART),
                ("join", _FIRST_RESTART, ("handle", _FIRST_RESTART)),
            ],
            None,
        ),
        (
            _FIRST_RESTART,
            1,
            set(),
            [("stop", 1)],
            "has no restarts left and stays out for the rest of the run",
        ),
        (
            _FIRST,
            2,
            {("restart", _FIRST_RESTART)},
            [
                ("stop", 1),
                ("restart", _FIRST_RESTART),
                ("stop", 1),
                ("restart", _SECOND_RESTART),
                ("join", _SECOND_RESTART, ("handle", _SECOND_RESTART)),
            ],
            None,
        ),
        (
            _FIRST,
            1,
            {("stop", 1)},
            [("stop", 1)],
            "stays out for the rest of the run, since its stop failed",
        ),
    ],
    ids=["restart_joins", "no_restart_left", "failed_restart_counts", "failed_stop"],
)
def test_recovery_restarts_a_stopped_generator_while_it_has_restarts_left(
    failed, max_restarts, failing, events, logged, monkeypatch, caplog
) -> None:
    """A failed generator restarts while restarts are left, failed restarts count, and a failed stop keeps it out."""
    monkeypatch.setattr(generator_scheduler, "_TURN_GRACE_S", 0)
    recorded: list[tuple] = []

    async def record(*event) -> None:
        recorded.append(event)
        # Yield, so the timeout below can end a recovery that never stops.
        await asyncio.sleep(0)
        if event in failing:
            raise RuntimeError(f"{event} failed")

    async def restart_generator(generator: GeneratorIncarnation) -> tuple:
        await record("restart", generator)
        return "handle", generator

    async def has_reservations(generator: GeneratorIncarnation) -> bool:
        return False

    scheduler = GeneratorScheduler.Config(
        min_healthy_generators=1, max_restarts_per_generator=max_restarts
    ).build(
        generator_router=SimpleNamespace(
            join_generator=SimpleNamespace(
                call_one=lambda generator, *, handle: record("join", generator, handle)
            ),
            has_reservations=SimpleNamespace(call_one=has_reservations),
        ),
        actor_system=SimpleNamespace(
            stop_generator=lambda index: record("stop", index),
            restart_generator=restart_generator,
        ),
    )

    with caplog.at_level(logging.INFO, logger=generator_scheduler.__name__):
        asyncio.run(asyncio.wait_for(scheduler._recover(failed), timeout=5))

    assert recorded == events
    # The actor system logs each stop and restart and their failures, so the scheduler logs only giving up.
    assert caplog.messages == ([] if logged is None else [f"{failed} {logged}"])


def test_recovery_ends_with_the_error_of_a_join_that_raises() -> None:
    """A join call that raises ends the recovery with its error and stops nothing."""
    events: list[tuple] = []

    async def stop_generator(index: int) -> None:
        events.append(("stop", index))

    async def restart_generator(generator: GeneratorIncarnation) -> str:
        events.append(("restart", generator))
        return "handle"

    async def join_generator(generator: GeneratorIncarnation, *, handle: str) -> None:
        events.append(("join", generator, handle))
        raise RuntimeError("join reply lost")

    scheduler = GeneratorScheduler.Config(
        min_healthy_generators=1, max_restarts_per_generator=1
    ).build(
        generator_router=SimpleNamespace(
            join_generator=SimpleNamespace(call_one=join_generator)
        ),
        actor_system=SimpleNamespace(
            stop_generator=stop_generator, restart_generator=restart_generator
        ),
    )

    with pytest.raises(RuntimeError, match="join reply lost"):
        asyncio.run(asyncio.wait_for(scheduler._recover(_FIRST), timeout=5))

    assert events == [
        ("stop", 1),
        ("restart", _FIRST_RESTART),
        ("join", _FIRST_RESTART, "handle"),
    ]


def test_negative_max_restarts_per_generator_raises() -> None:
    with pytest.raises(
        ValueError, match="max_restarts_per_generator must be at least 0"
    ):
        GeneratorScheduler.Config(
            min_healthy_generators=1, max_restarts_per_generator=-1
        )


def test_max_restarts_per_generator_without_a_minimum_raises() -> None:
    with pytest.raises(
        ValueError,
        match="max_restarts_per_generator requires generator_scheduler.min_healthy_generators",
    ):
        GeneratorScheduler.Config(max_restarts_per_generator=1)
