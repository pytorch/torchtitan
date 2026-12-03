# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
from types import SimpleNamespace

import pytest

from torchtitan.rl.actors.system import GeneratorIncarnation, ServiceHandle
from torchtitan.rl.controller.generator_fault_tolerance import GeneratorFaultTolerance


def _fault_tolerance(
    max_restarts_per_generator: int,
    calls: list[tuple[str, GeneratorIncarnation]],
    *,
    stop_fails_for: GeneratorIncarnation | None = None,
) -> GeneratorFaultTolerance:
    """Fault tolerance whose actor system and router record each call in `calls`, where every
    generator's first restart fails to spawn."""

    async def stop_generator(generator: GeneratorIncarnation) -> None:
        calls.append(("stop", generator))
        if generator == stop_fails_for:
            raise RuntimeError("stop failed")

    async def restart_generator(generator: GeneratorIncarnation) -> ServiceHandle:
        calls.append(("restart", generator))
        if generator.incarnation == 1:
            raise RuntimeError("spawn failed")
        return ServiceHandle(all_ranks=None, rank0=None)

    async def join_generator(
        generator: GeneratorIncarnation, handle: ServiceHandle
    ) -> None:
        calls.append(("join", generator))

    return GeneratorFaultTolerance(
        GeneratorFaultTolerance.Config(
            min_healthy_generators=1,
            max_restarts_per_generator=max_restarts_per_generator,
        ),
        generator_router=SimpleNamespace(
            join_generator=SimpleNamespace(call_one=join_generator)
        ),
        actor_system=SimpleNamespace(
            stop_generator=stop_generator, restart_generator=restart_generator
        ),
    )


@pytest.mark.parametrize(
    ("max_restarts_per_generator", "failed", "expected"),
    [
        (0, GeneratorIncarnation(1, 0), [("stop", GeneratorIncarnation(1, 0))]),
        (
            1,
            GeneratorIncarnation(1, 0),
            [
                ("stop", GeneratorIncarnation(1, 0)),
                ("restart", GeneratorIncarnation(1, 1)),
                ("stop", GeneratorIncarnation(1, 1)),
            ],
        ),
        (
            2,
            GeneratorIncarnation(1, 0),
            [
                ("stop", GeneratorIncarnation(1, 0)),
                ("restart", GeneratorIncarnation(1, 1)),
                ("stop", GeneratorIncarnation(1, 1)),
                ("restart", GeneratorIncarnation(1, 2)),
                ("join", GeneratorIncarnation(1, 2)),
            ],
        ),
        (2, GeneratorIncarnation(1, 2), [("stop", GeneratorIncarnation(1, 2))]),
    ],
    ids=[
        "no_restarts",
        "only_restart_fails",
        "second_restart_joins",
        "restarts_used_up",
    ],
)
def test_a_failed_generator_restarts_until_one_joins_or_none_are_left(
    max_restarts_per_generator, failed, expected
):
    """A restart that fails to spawn is stopped and counts as one of the generator's restarts."""
    calls: list[tuple[str, GeneratorIncarnation]] = []
    fault_tolerance = _fault_tolerance(max_restarts_per_generator, calls)

    asyncio.run(fault_tolerance._stop_and_restart(failed))

    assert calls == expected


def test_a_failed_restart_that_cannot_be_stopped_still_counts():
    """A restart whose processes never came up can fail to stop, and the next restart still runs."""
    calls: list[tuple[str, GeneratorIncarnation]] = []
    fault_tolerance = _fault_tolerance(
        2, calls, stop_fails_for=GeneratorIncarnation(1, 1)
    )

    asyncio.run(fault_tolerance._stop_and_restart(GeneratorIncarnation(1, 0)))

    assert calls[-2:] == [
        ("restart", GeneratorIncarnation(1, 2)),
        ("join", GeneratorIncarnation(1, 2)),
    ]
