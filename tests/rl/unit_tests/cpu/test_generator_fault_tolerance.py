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


def _failures(*indices: int) -> list[GeneratorHealth]:
    """The router's scan of three generators, of which those at `indices` failed."""
    return [
        GeneratorHealth(
            generator=GeneratorIncarnation(index=index, incarnation=0),
            failure=_ERRORS[index] if index in indices else None,
            joining=False,
        )
        for index in range(3)
    ]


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
    """A failed stop queries the reservations until the third query finds none, then returns inside its grace."""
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

    asyncio.run(asyncio.wait_for(fault_tolerance._stop_generator(1), timeout=5))

    assert queries == [GeneratorIncarnation(index=1, incarnation=0)] * 3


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
