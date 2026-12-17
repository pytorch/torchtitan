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
    stop = asyncio.wait_for(
        scheduler._stop_generator(GeneratorIncarnation(index=1, incarnation=0)),
        timeout=5,
    )

    if ends_the_run:
        with pytest.raises(
            RuntimeError, match="a reservation on it is still recorded"
        ) as excinfo:
            asyncio.run(stop)
        assert excinfo.value.__cause__ is stop_error
    else:
        asyncio.run(stop)
    assert queries == [(GeneratorIncarnation(index=1, incarnation=0), 30.0)]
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
