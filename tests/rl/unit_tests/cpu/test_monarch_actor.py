# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for the RL Monarch actors, over real Monarch."""

import asyncio
import os
import signal

import monarch.actor
import pytest
from monarch.actor import (
    Actor as MonarchActor,
    concurrent_endpoint,
    endpoint,
    this_host,
    this_proc,
)
from monarch.config import configured

from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.actors.monarch.provisioning import RolePlacement
from torchtitan.rl.actors.monarch.router import InterGeneratorRouterActor
from torchtitan.rl.actors.monarch.system import _GeneratorOwnerActor
from torchtitan.rl.actors.system import GeneratorIncarnation, ServiceHandle
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter


class _Callee(Actor):
    @concurrent_endpoint
    async def reply_after(self, delay_s: float) -> None:
        await asyncio.sleep(delay_s)

    @endpoint
    async def is_alive(self) -> bool:
        return True


class _Caller(MonarchActor):
    def __init__(self, callee) -> None:
        self.callee = callee

    @endpoint
    async def start_call(self, delay_s: float) -> None:
        self.call = asyncio.ensure_future(self.callee.reply_after.call_one(delay_s))


def test_reply_to_a_stopped_caller_does_not_fail_the_callee(monkeypatch) -> None:
    """A generator replying to a rollout worker that already stopped, as at RL shutdown: with
    Monarch's default, the bounced reply fails the generator and the job exits 130."""
    faults = []
    # Record unhandled faults instead of exiting the test process.
    monkeypatch.setattr(monarch.actor, "unhandled_fault_hook", faults.append)

    async def run() -> None:
        callee_procs = this_host().spawn_procs(per_host={"procs": 1})
        caller_procs = this_host().spawn_procs(per_host={"procs": 1})
        try:
            callee = callee_procs.spawn("callee", _Callee)
            caller = caller_procs.spawn("caller", _Caller, callee)
            await caller.start_call.call_one(1.0)
            await caller.stop()
            # Let the callee reply to the stopped caller, and the reply bounce back.
            await asyncio.sleep(2.0)
            assert await callee.is_alive.call_one()
        finally:
            await caller_procs.stop()
            await callee_procs.stop()

    asyncio.run(run())
    assert faults == []


_PID_FILE_ENV = "TORCHTITAN_TEST_PID_FILE"


def _record_pid() -> None:
    """``RolePlacement`` bootstrap that writes this proc's pid to the file ``_PID_FILE_ENV`` names."""
    with open(os.environ[_PID_FILE_ENV], "w") as file:
        file.write(str(os.getpid()))


async def _wait_until(condition) -> None:
    while not await condition():
        await asyncio.sleep(0.1)


@pytest.mark.parametrize(
    "training_goes_on",
    [True, False, None],
    ids=["router_keeps_training", "router_ends_training", "no_router"],
)
def test_a_dead_generator_process_reaches_the_router_before_the_fault_hook(
    monkeypatch, tmp_path, training_goes_on
) -> None:
    """The router's answer to an owner's report of its dead proc decides whether Monarch's fault hook fires."""
    faults = []
    # Record unhandled faults instead of exiting the test process.
    monkeypatch.setattr(monarch.actor, "unhandled_fault_hook", faults.append)
    pid_file = tmp_path / "pid"

    async def run() -> GeneratorIncarnation | None:
        placement = RolePlacement(
            this_host(), 1, {_PID_FILE_ENV: str(pid_file)}, _record_pid
        )
        owner = this_proc().spawn(
            "generator_owner",
            _GeneratorOwnerActor,
            placement,
            generator=GeneratorIncarnation(2, 0),
        )
        # Losing generator 2 of 3 keeps training on with one required, and ends it with all three.
        router = this_proc().spawn(
            "generator_router",
            InterGeneratorRouterActor,
            InterGeneratorRouter.Config(),
            generators=[ServiceHandle(all_ranks=None, rank0=None)] * 3,
            min_healthy_generators=1 if training_goes_on else 3,
        )
        failed = None
        try:
            if training_goes_on is not None:
                await owner.set_router.call_one(router)

            async def pid_written() -> bool:
                return pid_file.exists() and bool(pid_file.read_text())

            async def hook_fired() -> bool:
                return bool(faults)

            await asyncio.wait_for(_wait_until(pid_written), timeout=30)
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
            if training_goes_on is not None:
                failed = await asyncio.wait_for(
                    router.next_failed_generator.call_one(), timeout=30
                )
            if not training_goes_on:
                await asyncio.wait_for(_wait_until(hook_fired), timeout=30)
        finally:
            # The owner first, so none of its reports reaches a stopped router.
            for stop in (owner.stop_procs.call_one, owner.stop, router.stop):
                await asyncio.gather(stop(), return_exceptions=True)
        return failed

    # Monarch reports a dead proc after this long without its keepalives (30s by default).
    with configured(data_supervision_timeout="2s"):
        failed = asyncio.run(run())

    assert failed == (None if training_goes_on is None else GeneratorIncarnation(2, 0))
    assert bool(faults) is (not training_goes_on)
