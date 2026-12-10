# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
from types import SimpleNamespace

import pytest

from torchtitan.rl.actors.system import GeneratorIncarnation
from torchtitan.rl.controller import generator_fault_tolerance
from torchtitan.rl.controller.generator_fault_tolerance import GeneratorFaultTolerance
from torchtitan.rl.routing.inter_generator import GeneratorHealth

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


def _fault_tolerance(
    *,
    min_healthy_generators: int,
    stop_generator=None,
    turn_waits: bool | tuple[bool, ...] = False,
) -> GeneratorFaultTolerance:
    """Fault tolerance whose reservation queries return `turn_waits` in order and then the last one again."""
    answers = list(turn_waits) if isinstance(turn_waits, tuple) else [turn_waits]

    async def has_reservations(generator: GeneratorIncarnation) -> bool:
        return answers.pop(0) if len(answers) > 1 else answers[0]

    return GeneratorFaultTolerance.Config(
        min_healthy_generators=min_healthy_generators
    ).build(
        generator_router=SimpleNamespace(
            has_reservations=SimpleNamespace(call_one=has_reservations),
        ),
        actor_system=SimpleNamespace(stop_generator=stop_generator),
    )


async def _handle_scans(
    fault_tolerance: GeneratorFaultTolerance, *scans: list[GeneratorHealth]
) -> None:
    """Hand `scans` to `fault_tolerance` in order with one event loop step between them, then close it, as the
    controller's generator loop does."""
    try:
        for health in scans:
            await asyncio.sleep(0)
            fault_tolerance.handle_scan(health)
    finally:
        await fault_tolerance.close()


def test_a_failed_stop_returns_once_the_reservations_clear_inside_the_grace(
    monkeypatch,
) -> None:
    """A failed stop queries the reservations until the third query finds none, then returns False inside its grace."""
    monkeypatch.setattr(generator_fault_tolerance, "GENERATOR_POLL_INTERVAL_S", 0)
    # Far past the test's own 5s bound, so only the queries can end the stop.
    monkeypatch.setattr(generator_fault_tolerance, "_TURN_GRACE_S", 3600.0)
    queries: list[GeneratorIncarnation] = []

    async def has_reservations(generator: GeneratorIncarnation) -> bool:
        queries.append(generator)
        return len(queries) < 3

    async def stop_generator(generator: GeneratorIncarnation) -> bool:
        raise RuntimeError("stop failed")

    fault_tolerance = GeneratorFaultTolerance.Config(min_healthy_generators=2).build(
        generator_router=SimpleNamespace(
            has_reservations=SimpleNamespace(call_one=has_reservations)
        ),
        actor_system=SimpleNamespace(stop_generator=stop_generator),
    )

    generator = GeneratorIncarnation(index=1, incarnation=0)

    stopped = asyncio.run(asyncio.wait_for(fault_tolerance._stop(generator), timeout=5))

    assert stopped is False
    assert queries == [generator, generator, generator]


@pytest.mark.parametrize(
    "min_healthy_generators, failed, match",
    [
        (2, (1,), None),
        (
            2,
            (2, 0),
            r"Generators \[0, 2\] are unhealthy, leaving 1 of 3 healthy where 2 are required",
        ),
    ],
    ids=["above_minimum", "below_minimum"],
)
def test_a_scan_below_the_minimum_raises_naming_every_failed_generator(
    min_healthy_generators, failed, match
):
    """The error names every unhealthy generator and chains from the lowest failure."""
    fault_tolerance = _fault_tolerance(min_healthy_generators=min_healthy_generators)

    if match is None:
        asyncio.run(_handle_scans(fault_tolerance, _failures(*failed)))
        return
    with pytest.raises(RuntimeError, match=match) as excinfo:
        asyncio.run(_handle_scans(fault_tolerance, _failures(*failed)))
    assert excinfo.value.__cause__ is _ERRORS[min(failed)]


@pytest.mark.parametrize(
    "stop_error, turn_waits, turn_grace_s",
    [
        (None, False, 0),
        (TimeoutError("stop timed out"), True, 0),
        (TimeoutError("stop timed out"), False, 0),
        (RuntimeError("stop failed"), True, 0),
        (RuntimeError("stop failed"), False, 0),
        (RuntimeError("stop failed"), (True, False), 5),
    ],
    ids=[
        "stops",
        "timed_out_with_a_turn_waiting",
        "timed_out_with_no_turn_waiting",
        "failed_with_a_turn_waiting",
        "failed_with_no_turn_waiting",
        "failed_while_a_finished_turn_releases",
    ],
)
def test_scans_stop_each_failed_generator_once_and_end_on_a_failed_stop_a_turn_waits_on(
    stop_error, turn_waits, turn_grace_s, monkeypatch
):
    """One stop per failure until too few remain, and a failed stop ends the run only if a turn outlasts the grace."""
    monkeypatch.setattr(generator_fault_tolerance, "GENERATOR_POLL_INTERVAL_S", 0)
    monkeypatch.setattr(generator_fault_tolerance, "_TURN_GRACE_S", turn_grace_s)
    stops: list[int] = []

    async def stop_generator(generator: GeneratorIncarnation) -> bool:
        stops.append(generator.index)
        if stop_error is not None:
            raise stop_error
        return True

    fault_tolerance = _fault_tolerance(
        min_healthy_generators=1, stop_generator=stop_generator, turn_waits=turn_waits
    )
    scans = (
        _failures(),
        _failures(1),
        _failures(1),
        _failures(1, 2),
        _failures(1, 2),
        _failures(0, 1, 2),
    )

    ends_at_the_stop = stop_error is not None and turn_waits is True
    match = (
        "Stopping generator 1 failed while a turn still waits on it"
        if ends_at_the_stop
        else r"Generators \[0, 1, 2\] are unhealthy"
    )
    with pytest.raises(RuntimeError, match=match) as excinfo:
        asyncio.run(asyncio.wait_for(_handle_scans(fault_tolerance, *scans), timeout=5))

    assert stops == ([1] if ends_at_the_stop else [1, 2])
    if ends_at_the_stop:
        assert excinfo.value.__cause__ is stop_error


def test_close_cancels_the_stops_in_flight_when_too_few_generators_remain():
    """Generator 1's stop never returns, so closing after the scan below the minimum ends it."""
    stop_cancelled = False

    async def stop_generator(generator: GeneratorIncarnation) -> bool:
        nonlocal stop_cancelled
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stop_cancelled = True
            raise

    fault_tolerance = _fault_tolerance(
        min_healthy_generators=2, stop_generator=stop_generator
    )

    with pytest.raises(RuntimeError, match=r"Generators \[0, 1\]"):
        asyncio.run(
            asyncio.wait_for(
                _handle_scans(fault_tolerance, _failures(1), _failures(0, 1)), timeout=5
            )
        )
    assert stop_cancelled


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
    scans, recovery_runs, recovered
):
    """A failed incarnation gets one recovery once its slot's last one ends, and a joining restart gets none."""
    started: list[GeneratorIncarnation] = []

    async def recover(generator: GeneratorIncarnation) -> None:
        started.append(generator)
        if recovery_runs:
            await asyncio.Event().wait()

    fault_tolerance = _fault_tolerance(min_healthy_generators=1)
    fault_tolerance._recover = recover

    # After `scans`, every generator fails, which ends the run.
    with pytest.raises(RuntimeError, match=r"Generators \[0, 1, 2\] are unhealthy"):
        asyncio.run(
            asyncio.wait_for(
                _handle_scans(fault_tolerance, *scans, _failures(0, 1, 2)), timeout=5
            )
        )
    assert started == recovered


def test_a_restart_waiting_for_its_first_pull_counts_as_unhealthy():
    """Generator 0's restart has no failure of its own yet, so with generator 2 failed one of three is healthy."""
    fault_tolerance = _fault_tolerance(min_healthy_generators=2)
    scan = _failures(2, restart=_restart(GeneratorIncarnation(index=0, incarnation=1)))

    with pytest.raises(
        RuntimeError,
        match=r"Generators \[0, 2\] are unhealthy, leaving 1 of 3 healthy",
    ) as excinfo:
        asyncio.run(_handle_scans(fault_tolerance, scan))
    assert excinfo.value.__cause__ is _ERRORS[2]


def test_scans_keep_one_recovery_per_generator_across_its_restarts():
    """Generator 1 fails at three incarnations in turn, and only one recovery of it runs or is kept at a time."""
    incarnations = [GeneratorIncarnation(index=1, incarnation=i) for i in range(3)]
    recovered: list[GeneratorIncarnation] = []
    may_finish = {generator: asyncio.Event() for generator in incarnations}

    async def recover(generator: GeneratorIncarnation) -> None:
        recovered.append(generator)
        await may_finish[generator].wait()

    fault_tolerance = _fault_tolerance(min_healthy_generators=1)
    fault_tolerance._recover = recover

    async def handle_three_scans(health: list[GeneratorHealth]) -> None:
        for _ in range(3):
            await asyncio.sleep(0)
            fault_tolerance.handle_scan(health)

    async def _run():
        try:
            await handle_three_scans(_failures(1))
            for previous, generator in zip(incarnations, incarnations[1:]):
                # The slot's next failure waits for the recovery still running there.
                await handle_three_scans(
                    _failures(restart=_restart(generator, _ERRORS[1]))
                )
                assert recovered[-1] == previous
                may_finish[previous].set()
                await handle_three_scans(
                    _failures(restart=_restart(generator, _ERRORS[1]))
                )
                assert recovered[-1] == generator
                assert len(fault_tolerance._recoveries) == 1
            assert recovered == incarnations
        finally:
            await fault_tolerance.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "failed, max_restarts, failing, turn_waits, events",
    [
        (
            _FIRST,
            1,
            set(),
            False,
            [("stop", _FIRST), ("restart", _FIRST_RESTART), ("join", _FIRST_RESTART)],
        ),
        (_FIRST_RESTART, 1, set(), False, [("stop", _FIRST_RESTART)]),
        (
            _FIRST,
            2,
            {("restart", _FIRST_RESTART)},
            False,
            [
                ("stop", _FIRST),
                ("restart", _FIRST_RESTART),
                ("stop", _FIRST_RESTART),
                ("restart", _SECOND_RESTART),
                ("join", _SECOND_RESTART),
            ],
        ),
        (_FIRST, 1, {("stop", _FIRST)}, True, [("stop", _FIRST)]),
        (_FIRST, 1, {("stop", _FIRST)}, False, [("stop", _FIRST)]),
    ],
    ids=[
        "restart_joins",
        "no_restart_left",
        "failed_restart_counts",
        "failed_stop_with_a_turn_waiting",
        "failed_stop_with_no_turn_waiting",
    ],
)
def test_recovery_restarts_a_stopped_generator_while_it_has_restarts_left(
    failed, max_restarts, failing, turn_waits, events, monkeypatch
):
    """A failed restart is stopped and counts. A failed stop raises while a turn waits, else its generator stays out."""
    monkeypatch.setattr(generator_fault_tolerance, "_TURN_GRACE_S", 0)
    recorded: list[tuple] = []

    async def record(*event) -> bool:
        recorded.append(event)
        # Yield, so the timeout below can end a recovery that never stops.
        await asyncio.sleep(0)
        if event in failing:
            raise RuntimeError(f"{event} failed")
        return True

    async def has_reservations(generator: GeneratorIncarnation) -> bool:
        return turn_waits

    fault_tolerance = GeneratorFaultTolerance.Config(
        min_healthy_generators=1, max_restarts_per_generator=max_restarts
    ).build(
        generator_router=SimpleNamespace(
            join_generator=SimpleNamespace(
                call_one=lambda generator, *, handle: record("join", generator)
            ),
            has_reservations=SimpleNamespace(call_one=has_reservations),
        ),
        actor_system=SimpleNamespace(
            stop_generator=lambda generator: record("stop", generator),
            restart_generator=lambda generator: record("restart", generator),
        ),
    )

    recover = asyncio.wait_for(fault_tolerance._recover(failed), timeout=5)
    if turn_waits:
        with pytest.raises(
            RuntimeError,
            match="Stopping generator 1 failed while a turn still waits on it",
        ):
            asyncio.run(recover)
    else:
        asyncio.run(recover)

    assert recorded == events


def test_recovery_restarts_nothing_once_its_stop_finds_a_newer_incarnation():
    """The owner already runs a newer restart, so the stop returns False and the recovery restarts nothing."""
    events: list[tuple] = []

    async def stop_generator(generator: GeneratorIncarnation) -> bool:
        events.append(("stop", generator))
        return False

    async def restart_generator(generator: GeneratorIncarnation) -> str:
        events.append(("restart", generator))
        return "handle"

    async def join_generator(generator: GeneratorIncarnation, *, handle: str) -> None:
        events.append(("join", generator))

    fault_tolerance = GeneratorFaultTolerance.Config(
        min_healthy_generators=1, max_restarts_per_generator=1
    ).build(
        generator_router=SimpleNamespace(
            join_generator=SimpleNamespace(call_one=join_generator)
        ),
        actor_system=SimpleNamespace(
            stop_generator=stop_generator, restart_generator=restart_generator
        ),
    )

    asyncio.run(asyncio.wait_for(fault_tolerance._recover(_FIRST), timeout=5))

    assert events == [("stop", _FIRST)]


def test_recovery_ends_with_the_error_of_a_join_that_raises():
    """A join call that raises ends the recovery with its error and stops nothing."""
    events: list[tuple] = []

    async def stop_generator(generator: GeneratorIncarnation) -> bool:
        events.append(("stop", generator))
        return True

    async def restart_generator(generator: GeneratorIncarnation) -> str:
        events.append(("restart", generator))
        return "handle"

    async def join_generator(generator: GeneratorIncarnation, *, handle: str) -> None:
        events.append(("join", generator))
        raise RuntimeError("join reply lost")

    fault_tolerance = GeneratorFaultTolerance.Config(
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
        asyncio.run(asyncio.wait_for(fault_tolerance._recover(_FIRST), timeout=5))

    assert events == [
        ("stop", _FIRST),
        ("restart", _FIRST_RESTART),
        ("join", _FIRST_RESTART),
    ]


def test_negative_max_restarts_per_generator_raises():
    with pytest.raises(
        ValueError, match="max_restarts_per_generator must be at least 0"
    ):
        GeneratorFaultTolerance.Config(
            min_healthy_generators=1, max_restarts_per_generator=-1
        )
