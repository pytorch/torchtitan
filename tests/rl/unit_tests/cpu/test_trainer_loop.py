# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `Controller._trainer_loop`'s model state dict push and pull.

Each step's push finishes before the next step's forward/backward, and its pull
overlaps that forward/backward. These tests run the loop with fake actors (no GPU /
Monarch / TorchStore) and check that ordering.
"""

import asyncio
from types import SimpleNamespace

import pytest

from torchtitan.rl.actors.system import GeneratorIncarnation, TrainerHandle
from torchtitan.rl.controller.controller import Controller, ValidationConfig
from torchtitan.rl.observability import metrics as m

TRAINER_PUSH_KEY = "timing/weight_sync/trainer_push_model_state_dict"
GENERATOR_PULL_KEY = "timing/weight_sync/generator_pull_model_state_dict"


class _RankValues:
    """Stands in for a Monarch ValueMesh."""

    def __init__(self, value):
        self._value = value

    def get(self, rank):
        return self._value

    def values(self):
        return [self._value]


class _Endpoint:
    """Stands in for a Monarch endpoint; `on_call` runs on each call."""

    def __init__(self, on_call=None):
        self._on_call = on_call

    async def call(self, *args, **kwargs):
        if self._on_call is not None:
            return await self._on_call(*args, **kwargs)

    async def call_one(self, *args, **kwargs):
        return await self.call(*args, **kwargs)


def _controller(
    events: list[str],
    *,
    on_push=None,
    on_pull=None,
    on_forward_backward=None,
    failed_generators=(),
    on_stop_generator=None,
) -> Controller:
    """A controller with only the state `_trainer_loop` reads; each actor call appends to `events`.
    Each pull reports `failed_generators` as failed."""
    version = 0

    async def forward_backward(*args):
        events.append(f"fwd_bwd {version + 1}")
        if on_forward_backward is not None:
            await on_forward_backward(version + 1)
        return _RankValues({"loss/mean": 1.0})

    async def optim_step(**kwargs):
        nonlocal version
        version += 1
        events.append(f"optim {version}")
        return _RankValues(SimpleNamespace(policy_version=version, metrics={}))

    async def push():
        events.append("push start")
        if on_push is not None:
            await on_push()
        events.append("push end")

    async def pull(policy_version):
        events.append(f"pull {policy_version}")
        if on_pull is not None:
            await on_pull()
        return list(failed_generators)

    async def stop_generator(generator):
        if on_stop_generator is not None:
            await on_stop_generator()
        events.append(f"stop {generator.index}")

    async def release_active_groups(count, *, reason):
        events.append(f"release {count} {reason}")

    controller = object.__new__(Controller)
    controller.config = SimpleNamespace(
        async_loop=SimpleNamespace(
            target_offpolicy_steps=1,
            max_offpolicy_steps=None,
            num_prompts_per_train_step=5,
            validation=ValidationConfig(),
        )
    )
    controller.start_step = 0
    controller._trainer_policy_version = 0
    controller._validation_tasks = []
    controller._model_state_dict_pull_tasks = []
    controller._has_pending_validation = False
    trainer = SimpleNamespace(
        sync_log_step=_Endpoint(),
        forward_backward=_Endpoint(forward_backward),
        optim_step=_Endpoint(optim_step),
        push_model_state_dict=_Endpoint(push),
    )
    # DP degree 1: every trainer rank is at DP rank 0.
    controller.trainer = TrainerHandle(
        all_ranks=trainer, rank0=trainer, by_dp_rank=[trainer]
    )
    controller.generator_router = SimpleNamespace(
        sync_log_step=_Endpoint(), pull_model_state_dict=_Endpoint(pull)
    )
    controller.actor_system = SimpleNamespace(stop_generator=stop_generator)
    controller.batcher = SimpleNamespace(
        sync_log_step=SimpleNamespace(broadcast=lambda step: None),
        maybe_release_oldest_batch=SimpleNamespace(broadcast=lambda: None),
    )

    async def sync_log_step(step):
        pass

    controller._rollouter = SimpleNamespace(
        sync_log_step=sync_log_step,
        commit_training_sample_ids=lambda group_ids: None,
        state_dict=lambda: {},
    )
    controller._group_buffer = SimpleNamespace(
        metrics=lambda: [], release_active_groups=release_active_groups
    )
    controller._event_loop_lag = SimpleNamespace(flush=lambda: [])
    controller.logged_metrics = []
    controller.metrics_processor = SimpleNamespace(
        log=lambda *, step, is_validation, metrics: controller.logged_metrics.append(
            {metric.key: metric for metric in metrics}
        )
    )
    return controller


def _batch_queue(num_batches: int) -> asyncio.Queue:
    queue: asyncio.Queue = asyncio.Queue()
    for _ in range(num_batches):
        queue.put_nowait(
            SimpleNamespace(
                microbatch_groups=[],
                global_loss_token_counts=[1],
                global_routing_token_counts=None,
                group_ids=[],
                min_policy_versions=[0],
                metrics=[],
            )
        )
    return queue


async def _teardown(controller: Controller) -> None:
    """Cancel and gather the pull task as `run()` does, retrieving its error."""
    tasks = controller._model_state_dict_pull_tasks
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _run(controller: Controller, *, num_training_steps: int) -> None:
    controller.config.async_loop.num_training_steps = num_training_steps

    async def run() -> None:
        try:
            await controller._trainer_loop(
                _batch_queue(num_training_steps), num_training_steps=num_training_steps
            )
        finally:
            await _teardown(controller)

    asyncio.run(run())


def test_push_then_pull_then_release_after_each_optimizer_step() -> None:
    events: list[str] = []
    _run(_controller(events), num_training_steps=2)

    assert events == [
        "fwd_bwd 1",
        "optim 1",
        "push start",
        "push end",
        # Step 1's pull -> release runs in the background. The per-DP-rank forward_backward
        # calls run as tasks, so with these instant fakes the pull finishes first.
        "pull 1",
        "release 5 trained",
        "fwd_bwd 2",
        "optim 2",
        "push start",
        "push end",
        "pull 2",
        "release 5 trained",
    ]


def test_forward_backward_waits_for_the_previous_push() -> None:
    async def slow_push():
        for _ in range(5):
            await asyncio.sleep(0)

    events: list[str] = []
    _run(_controller(events, on_push=slow_push), num_training_steps=2)

    # Forward/backward 2 blocks the trainer's event loop, so push 1 must finish first.
    assert events.index("push end") < events.index("fwd_bwd 2")


def test_next_push_waits_for_the_previous_pull() -> None:
    async def slow_pull():
        for _ in range(5):
            await asyncio.sleep(0)

    events: list[str] = []
    _run(_controller(events, on_pull=slow_pull), num_training_steps=2)

    # Push 2 must not overwrite the TorchStore key while pull 1 reads it.
    second_push = [i for i, event in enumerate(events) if event == "push start"][1]
    assert events.index("release 5 trained") < second_push


def test_only_the_next_push_waits_for_the_stop_of_a_generator_that_failed_the_pull() -> None:
    async def slow_stop():
        for _ in range(5):
            await asyncio.sleep(0)

    events: list[str] = []
    _run(
        _controller(
            events,
            failed_generators=(GeneratorIncarnation(1, 0),),
            on_stop_generator=slow_stop,
        ),
        num_training_steps=2,
    )

    # Admission doesn't wait for generator 1's stop, since it takes no new turns, but push 2 does:
    # generator 1 may still read the staging buffer that push 2 rewrites.
    second_push = [i for i, event in enumerate(events) if event == "push start"][1]
    assert events.index("release 5 trained") < events.index("stop 1") < second_push


def test_generators_that_failed_the_pull_stop_at_once() -> None:
    num_started = 0
    both_started = asyncio.Event()

    async def stop_once_both_started():
        nonlocal num_started
        num_started += 1
        if num_started == 2:
            both_started.set()
        # Each stop ends only once both started, so stopping one at a time times out.
        await asyncio.wait_for(both_started.wait(), timeout=5)

    events: list[str] = []
    _run(
        _controller(
            events,
            failed_generators=(GeneratorIncarnation(1, 0), GeneratorIncarnation(2, 0)),
            on_stop_generator=stop_once_both_started,
        ),
        num_training_steps=1,
    )

    assert sorted(event for event in events if event.startswith("stop")) == [
        "stop 1",
        "stop 2",
    ]


def test_the_setup_pull_stops_each_generator_whose_pull_failed() -> None:
    events: list[str] = []
    controller = _controller(events, failed_generators=(GeneratorIncarnation(1, 0),))

    asyncio.run(controller._pull_model_state_dict(0, admit_next_groups=False))

    # Setup admits no groups, but generator 1 may still read the staging buffer the first push rewrites.
    assert events == ["pull 0", "stop 1"]


def test_last_push_and_pull_finish_before_the_loop_returns() -> None:
    events: list[str] = []
    _run(_controller(events), num_training_steps=1)

    assert events[-3:] == ["push end", "pull 1", "release 5 trained"]


def test_push_time_is_logged_at_its_step_and_pull_time_one_step_late() -> None:
    controller = _controller([])
    _run(controller, num_training_steps=2)

    first, second = controller.logged_metrics
    # Step 1 logs its own push; it has no previous pull.
    assert first[TRAINER_PUSH_KEY].value.value > 0.0
    assert first[GENERATOR_PULL_KEY].value.value == 0.0
    # Step 2 logs step 1's pull, which has run by then.
    assert second[GENERATOR_PULL_KEY].value.value > 0.0


def test_push_failure_fails_the_loop() -> None:
    async def failing_push():
        raise RuntimeError("push failed")

    controller = _controller([], on_push=failing_push)
    with pytest.raises(RuntimeError, match="push failed"):
        _run(controller, num_training_steps=2)


def test_failed_validation_fails_training() -> None:
    """freq=1: the validation started at step 1 fails, and step 2's check raises its error."""

    async def validate(*, step: int) -> list[m.Metric]:
        raise RuntimeError("validation failed")

    controller = _controller([])
    controller.config.async_loop.validation = ValidationConfig(freq=1)
    controller.validate = validate
    with pytest.raises(RuntimeError, match="validation failed"):
        _run(controller, num_training_steps=3)


def test_pull_failure_fails_the_loop_instead_of_waiting_for_a_batch() -> None:
    """A failed pull releases no groups, so a lockstep run gets no next batch."""

    async def failing_pull():
        raise RuntimeError("pull failed")

    controller = _controller([], on_pull=failing_pull)
    controller.config.async_loop.num_training_steps = 2

    async def run() -> None:
        try:
            await asyncio.wait_for(
                controller._trainer_loop(_batch_queue(1), num_training_steps=2),
                timeout=10,
            )
        finally:
            await _teardown(controller)

    with pytest.raises(RuntimeError, match="pull failed"):
        asyncio.run(run())


def test_failed_step_hands_its_in_flight_pull_to_run_for_teardown() -> None:
    pull_started = asyncio.Event()

    async def hanging_pull():
        pull_started.set()
        await asyncio.Event().wait()

    async def failing_forward_backward(step):
        if step == 2:
            await pull_started.wait()
            raise RuntimeError("forward/backward failed")

    controller = _controller(
        [], on_pull=hanging_pull, on_forward_backward=failing_forward_backward
    )
    controller.config.async_loop.num_training_steps = 2

    async def run() -> None:
        with pytest.raises(RuntimeError, match="forward/backward failed"):
            await asyncio.wait_for(
                controller._trainer_loop(_batch_queue(2), num_training_steps=2),
                timeout=10,
            )
        (pull,) = controller._model_state_dict_pull_tasks
        assert not pull.done()

    asyncio.run(run())
