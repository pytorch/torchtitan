# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit test for the RL Monarch actor base class, over real Monarch."""

import asyncio
import inspect
import logging
import os
import signal
from types import SimpleNamespace

import monarch.actor
import pytest
from monarch.actor import (
    Actor as MonarchActor,
    ActorError,
    concurrent_endpoint,
    endpoint,
    returns_future,
    this_host,
    this_proc,
)
from monarch.config import configured

from torchtitan.rl.actors.monarch import generator as monarch_generator
from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.actors.monarch.generator import GeneratorActor, GeneratorOwnerActor
from torchtitan.rl.actors.monarch.router import InterGeneratorRouterActor
from torchtitan.rl.actors.system import GeneratorIncarnation, ServiceHandle
from torchtitan.rl.generator.generator import Generator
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


def test_the_generator_actor_takes_every_keyword_of_the_generator(monkeypatch) -> None:
    """The actor restates the generator's keywords, which Monarch checks spawns against, and passes each value on."""
    filled_by_the_actor = {"rank", "generator_name", "open_result_channel"}
    keywords = {
        name
        for name, parameter in inspect.signature(Generator.__init__).parameters.items()
        if parameter.kind is parameter.KEYWORD_ONLY
    }
    actor_keywords = set(inspect.signature(GeneratorActor.__init__).parameters)
    assert keywords - filled_by_the_actor - actor_keywords == set()

    received = {}
    monkeypatch.setattr(
        Generator, "__init__", lambda self, config, **kwargs: received.update(kwargs)
    )
    monkeypatch.setattr(
        monarch_generator, "current_rank", lambda: SimpleNamespace(rank=0)
    )
    actor_id = SimpleNamespace(actor_name="generator_0")
    monkeypatch.setattr(
        monarch_generator,
        "context",
        lambda: SimpleNamespace(actor_instance=SimpleNamespace(actor_id=actor_id)),
    )
    # A value of its own for each keyword, so a wrapper that passes on another value fails.
    passed = {name: object() for name in keywords - filled_by_the_actor}
    GeneratorActor(None, **passed)
    assert {name: received.get(name) for name in passed} == passed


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


class _GatedProcs:
    """Stands in for a `ProcMesh` whose stop, a Monarch future like the real one, fails once `finish` is set."""

    def __init__(self) -> None:
        self.stopping = asyncio.Event()
        self.finish = asyncio.Event()

    @returns_future
    async def stop(self) -> None:
        self.stopping.set()
        await self.finish.wait()
        raise RuntimeError("stop failed")


class _GatedStopOwner(GeneratorOwnerActor):
    """A `GeneratorOwnerActor` on `_GatedProcs`, with endpoints that wait for their stop to start and finish it."""

    def __init__(self) -> None:
        self._gated_procs = _GatedProcs()
        super().__init__(
            SimpleNamespace(spawn_procs=lambda **kwargs: self._gated_procs),
            per_host={},
            env={},
            bootstrap=lambda: None,
        )

    @concurrent_endpoint
    async def wait_until_stopping(self) -> None:
        await self._gated_procs.stopping.wait()

    @concurrent_endpoint
    async def finish_stop(self) -> None:
        self._gated_procs.finish.set()


def test_a_repeat_stop_waits_for_the_first_and_shares_its_error() -> None:
    """A `stop_procs` sent while the first waits on the procs, or after it failed, fails with the first's error."""

    async def run() -> None:
        owner = this_proc().spawn("gated_stop_owner", _GatedStopOwner)
        try:
            first = asyncio.ensure_future(owner.stop_procs.call_one(0))
            await asyncio.wait_for(owner.wait_until_stopping.call_one(), timeout=5)
            second = asyncio.ensure_future(owner.stop_procs.call_one(0))
            await asyncio.wait_for(owner.finish_stop.call_one(), timeout=5)
            for stop in (first, second):
                with pytest.raises(ActorError, match="stop failed"):
                    await asyncio.wait_for(stop, timeout=5)
            with pytest.raises(ActorError, match="stop failed"):
                await asyncio.wait_for(owner.stop_procs.call_one(0), timeout=5)
        finally:
            await asyncio.wait_for(owner.stop(), timeout=10)

    asyncio.run(run())


class _StandInMesh:
    """Stands in for the generator actor mesh that `spawn_generator` returns handles to."""

    def flatten(self, dim: str) -> "_StandInMesh":
        return self

    def slice(self, **kwargs) -> "_StandInMesh":
        return self


class _StandInProcs:
    """Stands in for one incarnation's `ProcMesh`, recording its spawns and its stop, a Monarch future as in Monarch."""

    def __init__(self) -> None:
        self.stopped = False
        self.spawned: list[str] = []
        self.setting_up = asyncio.Event()
        self.may_finish_setup = asyncio.Event()

    @returns_future
    async def stop(self) -> None:
        self.stopped = True

    def spawn(self, name: str, actor_class, *args, **kwargs) -> _StandInMesh:
        self.spawned.append(name)
        return _StandInMesh()


async def _gated_torch_elastic_setup(procs: _StandInProcs) -> None:
    procs.setting_up.set()
    await procs.may_finish_setup.wait()


class _StandInOwner(GeneratorOwnerActor):
    """A `GeneratorOwnerActor` that spawns `_StandInProcs` for each incarnation, and endpoints to read and gate them."""

    def __init__(self) -> None:
        self._incarnation_procs: list[_StandInProcs] = []

        def spawn_procs(**kwargs) -> _StandInProcs:
            self._incarnation_procs.append(_StandInProcs())
            return self._incarnation_procs[-1]

        super().__init__(
            SimpleNamespace(spawn_procs=spawn_procs),
            per_host={},
            env={},
            bootstrap=lambda: None,
        )

    @concurrent_endpoint
    async def incarnation_procs(self) -> list[tuple[bool, list[str]]]:
        return [(procs.stopped, procs.spawned) for procs in self._incarnation_procs]

    @concurrent_endpoint
    async def wait_until_setting_up(self) -> None:
        await self._incarnation_procs[-1].setting_up.wait()

    @concurrent_endpoint
    async def finish_setup(self) -> None:
        self._incarnation_procs[-1].may_finish_setup.set()


def test_a_stop_of_an_incarnation_a_restart_replaced_does_nothing(monkeypatch) -> None:
    """Once incarnation 1 is spawned, a late stop of incarnation 0 returns False and leaves incarnation 1 running."""

    async def no_torch_elastic_setup(procs: _StandInProcs) -> None:
        pass

    monkeypatch.setattr(
        monarch_generator, "setup_torch_elastic_env", no_torch_elastic_setup
    )

    async def run() -> None:
        owner = this_proc().spawn("stale_stop_owner", _StandInOwner)
        try:
            assert await asyncio.wait_for(owner.stop_procs.call_one(0), timeout=5)
            await asyncio.wait_for(
                owner.spawn_generator.call_one(
                    "generator_0_r1", incarnation=1, config=None
                ),
                timeout=5,
            )
            assert not await asyncio.wait_for(owner.stop_procs.call_one(0), timeout=5)
            assert await asyncio.wait_for(
                owner.incarnation_procs.call_one(), timeout=5
            ) == [(True, []), (False, ["generator_0_r1"])]
            assert await asyncio.wait_for(owner.stop_procs.call_one(1), timeout=5)
            assert await asyncio.wait_for(
                owner.incarnation_procs.call_one(), timeout=5
            ) == [(True, []), (True, ["generator_0_r1"])]
        finally:
            await asyncio.wait_for(owner.stop(), timeout=10)

    asyncio.run(run())


@pytest.mark.parametrize(
    "incarnation", [1, None], ids=["its_incarnation", "none_as_teardown_sends"]
)
def test_a_stop_while_a_restart_sets_up_torch_elastic_fails_that_spawn(
    incarnation, monkeypatch
) -> None:
    """A stop of incarnation 1 or None while its spawn sets up torch elastic stops its procs, and the spawn raises unused."""
    monkeypatch.setattr(
        monarch_generator, "setup_torch_elastic_env", _gated_torch_elastic_setup
    )

    async def run() -> None:
        owner = this_proc().spawn(f"stopped_spawn_owner_{incarnation}", _StandInOwner)
        try:
            assert await asyncio.wait_for(owner.stop_procs.call_one(0), timeout=5)
            spawn = asyncio.ensure_future(
                owner.spawn_generator.call_one(
                    "generator_0_r1", incarnation=1, config=None
                )
            )
            await asyncio.wait_for(owner.wait_until_setting_up.call_one(), timeout=5)
            assert await asyncio.wait_for(
                owner.stop_procs.call_one(incarnation), timeout=5
            )
            await asyncio.wait_for(owner.finish_setup.call_one(), timeout=5)
            with pytest.raises(
                ActorError, match="stopped or replaced while it spawned"
            ):
                await asyncio.wait_for(spawn, timeout=5)
            assert await asyncio.wait_for(
                owner.incarnation_procs.call_one(), timeout=5
            ) == [(True, []), (True, [])]
        finally:
            await asyncio.wait_for(owner.stop(), timeout=10)

    asyncio.run(run())


def test_a_release_sent_right_after_its_reserve_frees_the_reservation() -> None:
    """Monarch starts one caller's router calls in the order sent, so no release runs before its reserve."""

    async def run() -> None:
        router = this_proc().spawn(
            "router",
            InterGeneratorRouterActor,
            InterGeneratorRouter.Config(),
            generators=[ServiceHandle(all_ranks=None, rank0="gen0")],
        )
        try:
            for turn in range(20):
                reserved = router.reserve.call_one(
                    f"turn {turn}", routing_session_id=None
                )
                router.release_reservation.broadcast(f"turn {turn}")
                assert await asyncio.wait_for(reserved, timeout=5) == "gen0"
            assert not await asyncio.wait_for(
                router.has_reservations.call_one(
                    GeneratorIncarnation(index=0, incarnation=0)
                ),
                timeout=5,
            )
        finally:
            await asyncio.wait_for(router.stop(), timeout=10)

    asyncio.run(run())


_PID_FILE_ENV = "TORCHTITAN_TEST_PID_FILE"


def _record_pid() -> None:
    """Bootstrap that writes this proc's pid to the file `_PID_FILE_ENV` names."""
    with open(os.environ[_PID_FILE_ENV], "w") as file:
        file.write(str(os.getpid()))


async def _wait_until(condition) -> None:
    while not condition():
        await asyncio.sleep(0.1)


class _StandInGenerator(Actor):
    """Stands in for `GeneratorActor` on an owner's procs, so no engine starts."""

    def __init__(self, config, **kwargs) -> None:
        pass

    @endpoint
    async def pid(self) -> int:
        return os.getpid()


def test_a_generator_owner_absorbs_the_report_of_its_dead_proc_then_respawns_it(
    caplog, monkeypatch, tmp_path
) -> None:
    """The root client's fault hook never fires for a SIGKILLed generator proc, and a restart respawns it."""
    faults = []
    # Record unhandled faults instead of exiting the test process.
    monkeypatch.setattr(monarch.actor, "unhandled_fault_hook", faults.append)
    monkeypatch.setattr(monarch_generator, "GeneratorActor", _StandInGenerator)
    pid_file = tmp_path / "pid"

    def absorbed() -> bool:
        return any("absorbed by its owner" in r.getMessage() for r in caplog.records)

    async def run() -> None:
        owner = this_proc().spawn(
            "generator_owner",
            GeneratorOwnerActor,
            this_host(),
            per_host={"procs": 1},
            env={_PID_FILE_ENV: str(pid_file)},
            bootstrap=_record_pid,
        )
        try:
            await asyncio.wait_for(
                _wait_until(lambda: pid_file.exists() and pid_file.read_text()),
                timeout=30,
            )
            killed_pid = int(pid_file.read_text())
            os.kill(killed_pid, signal.SIGKILL)
            await asyncio.wait_for(
                _wait_until(lambda: absorbed() or faults), timeout=30
            )
            # A restart: a repeat stop returns at once, and the next spawn runs on a new proc.
            await owner.stop_procs.call_one(0)
            await asyncio.wait_for(owner.stop_procs.call_one(0), timeout=5)
            restart = await owner.spawn_generator.call_one(
                "generator_0_r1", incarnation=1, config=None
            )
            assert await restart.rank0.pid.call_one() != killed_pid
        finally:
            await asyncio.gather(owner.stop_procs.call_one(1), return_exceptions=True)
            await owner.stop()

    # Monarch reports a dead proc after this long without its keepalives (30s by default).
    with caplog.at_level(logging.WARNING), configured(data_supervision_timeout="2s"):
        asyncio.run(run())

    assert faults == []
