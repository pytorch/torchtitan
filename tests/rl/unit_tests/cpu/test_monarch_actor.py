# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for the RL Monarch actors."""

import asyncio
import logging
import os
import signal
import socket
from types import SimpleNamespace

import monarch.actor
import pytest

# TODO(https://github.com/meta-pytorch/monarch/issues/5517): monarch.actor exports ActorError but not
# SupervisionError (through torchmonarch 0.8.1). Import it from there once Monarch does.
from monarch._rust_bindings.monarch_hyperactor.supervision import SupervisionError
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
from torchtitan.rl.actors.monarch.errors import is_generator_unavailable
from torchtitan.rl.actors.monarch.generator import GeneratorOwnerActor
from torchtitan.rl.actors.monarch.router import InterGeneratorRouterActor
from torchtitan.rl.actors.system import GeneratorIncarnation, ServiceHandle
from torchtitan.rl.generator.engine_loop import GeneratorUnavailableError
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
        # What a call to an actor on stopped procs raises is what the rerun classifier counts as a gone generator.
        try:
            await asyncio.wait_for(callee.is_alive.call_one(), timeout=5)
        except Exception as error:
            assert is_generator_unavailable(error), error
        else:
            pytest.fail("a call to the stopped callee returned")

    asyncio.run(run())
    assert faults == []


@pytest.mark.parametrize(
    "error, unavailable",
    [
        (SupervisionError("the process this actor was running on failed"), True),
        (ActorError(GeneratorUnavailableError("engine loop crashed")), True),
        # Only a GeneratorUnavailableError that an ActorError wraps counts, not every error of its RuntimeError base.
        (RuntimeError("engine loop crashed"), False),
        (ActorError(ValueError("prompt too long")), False),
        (TimeoutError("read timed out"), False),
    ],
)
def test_only_errors_of_a_gone_generator_count_as_unavailable(
    error, unavailable
) -> None:
    assert is_generator_unavailable(error) is unavailable


class _StandInMesh:
    """Stands in for the generator actor mesh that `spawn_generator` returns handles to."""

    def flatten(self, dim: str) -> "_StandInMesh":
        return self

    def slice(self, **kwargs) -> "_StandInMesh":
        return self


class _StandInProcs:
    """Stands in for a `ProcMesh`, recording its spawns and its stop, a Monarch future as in Monarch."""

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


async def _gated_torch_elastic_setup(procs: _StandInProcs) -> str:
    procs.setting_up.set()
    await procs.may_finish_setup.wait()
    return "rank-0-host"


class _StandInOwner(GeneratorOwnerActor):
    """A `GeneratorOwnerActor` whose procs are `_StandInProcs`, with endpoints to read and gate them."""

    def __init__(self) -> None:
        self._spawned_procs: list[_StandInProcs] = []

        def spawn_procs(**kwargs) -> _StandInProcs:
            self._spawned_procs.append(_StandInProcs())
            return self._spawned_procs[-1]

        super().__init__(
            SimpleNamespace(spawn_procs=spawn_procs),
            per_host={},
            env={},
            bootstrap=lambda: None,
        )

    @concurrent_endpoint
    async def spawned_procs(self) -> list[tuple[bool, list[str]]]:
        return [(procs.stopped, procs.spawned) for procs in self._spawned_procs]

    @concurrent_endpoint
    async def wait_until_setting_up(self) -> None:
        await self._spawned_procs[-1].setting_up.wait()

    @concurrent_endpoint
    async def finish_setup(self) -> None:
        self._spawned_procs[-1].may_finish_setup.set()


def test_a_spawn_returns_rank_0s_hostname_from_torch_elastic_setup(monkeypatch) -> None:
    """The spawn returns the generator's handles with the hostname torch elastic setup found for rank 0."""
    monkeypatch.setattr(
        monarch_generator, "setup_torch_elastic_env", _gated_torch_elastic_setup
    )

    async def run() -> None:
        owner = this_proc().spawn("spawning_owner", _StandInOwner)
        try:
            await asyncio.wait_for(owner.finish_setup.call_one(), timeout=5)
            _, rank0_host = await asyncio.wait_for(
                owner.spawn_generator.call_one("generator_0", config=None), timeout=5
            )
            assert rank0_host == "rank-0-host"
        finally:
            await asyncio.wait_for(owner.stop(), timeout=10)

    asyncio.run(run())


@pytest.mark.parametrize("restart", [False, True], ids=["first_spawn", "restart"])
def test_a_stop_while_the_spawn_sets_up_torch_elastic_fails_that_spawn(
    restart, monkeypatch
) -> None:
    """A stop while a first spawn or a restart sets up torch elastic fails that spawn before it uses the procs."""
    monkeypatch.setattr(
        monarch_generator, "setup_torch_elastic_env", _gated_torch_elastic_setup
    )

    async def run() -> None:
        owner = this_proc().spawn(f"stopped_spawn_owner_{restart}", _StandInOwner)
        try:
            if restart:
                await asyncio.wait_for(owner.stop_procs.call_one(), timeout=5)
            spawn = asyncio.ensure_future(
                owner.spawn_generator.call_one(
                    "generator_0_r1" if restart else "generator_0", config=None
                )
            )
            await asyncio.wait_for(owner.wait_until_setting_up.call_one(), timeout=5)
            await asyncio.wait_for(owner.stop_procs.call_one(), timeout=5)
            await asyncio.wait_for(owner.finish_setup.call_one(), timeout=5)
            with pytest.raises(
                ActorError, match="stopped or replaced while it spawned"
            ):
                await asyncio.wait_for(spawn, timeout=5)
            # Each incarnation's procs are stopped, with nothing spawned on them.
            assert await asyncio.wait_for(
                owner.spawned_procs.call_one(), timeout=5
            ) == [(True, [])] * (2 if restart else 1)
        finally:
            await asyncio.wait_for(owner.stop(), timeout=10)

    asyncio.run(run())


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
            first = asyncio.ensure_future(owner.stop_procs.call_one())
            await asyncio.wait_for(owner.wait_until_stopping.call_one(), timeout=5)
            second = asyncio.ensure_future(owner.stop_procs.call_one())
            await asyncio.wait_for(owner.finish_stop.call_one(), timeout=5)
            for stop in (first, second):
                with pytest.raises(ActorError, match="stop failed"):
                    await asyncio.wait_for(stop, timeout=5)
            with pytest.raises(ActorError, match="stop failed"):
                await asyncio.wait_for(owner.stop_procs.call_one(), timeout=5)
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


@pytest.mark.parametrize(
    "rank0_host, absorbed",
    [
        (
            "rank-0-host",
            "Generator failure absorbed by its owner (rank 0 on rank-0-host): proc died",
        ),
        (None, "Generator failure absorbed by its owner: proc died"),
    ],
    ids=["after_setup", "before_setup"],
)
def test_the_owner_names_rank_0s_host_in_each_failure_it_absorbs(
    rank0_host, absorbed, caplog
) -> None:
    """A report comes after the procs it names died, so the owner names the host it kept from torch elastic setup."""
    owner = object.__new__(GeneratorOwnerActor)
    owner._rank0_host = rank0_host

    with caplog.at_level(logging.WARNING):
        assert owner.__supervise__(SimpleNamespace(report=lambda: "proc died"))

    assert caplog.messages == [absorbed]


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
            await asyncio.wait_for(owner.stop_procs.call_one(), timeout=30)
            await asyncio.wait_for(owner.stop_procs.call_one(), timeout=5)
            restart, rank0_host = await asyncio.wait_for(
                owner.spawn_generator.call_one("generator_0_r1", config=None),
                timeout=30,
            )
            assert rank0_host == socket.gethostname()
            assert (
                await asyncio.wait_for(restart.rank0.pid.call_one(), timeout=5)
                != killed_pid
            )
        finally:
            try:
                await asyncio.wait_for(
                    asyncio.gather(owner.stop_procs.call_one(), return_exceptions=True),
                    timeout=10,
                )
            finally:
                await asyncio.wait_for(owner.stop(), timeout=10)

    # Monarch reports a dead proc after this long without its keepalives (30s by default).
    with caplog.at_level(logging.WARNING), configured(data_supervision_timeout="2s"):
        asyncio.run(run())

    assert faults == []
