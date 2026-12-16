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
import torch

from torchtitan.rl.actors.system import TrainerHandle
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
) -> Controller:
    """A controller with only the state `_trainer_loop` reads; each actor call appends to `events`."""
    version = 0
    step_calls = 0

    async def forward_backward(
        microbatch_groups, aux_loss_denominators, *, ends_step=True
    ):
        nonlocal step_calls
        events.append(f"fwd_bwd {version + 1}")
        controller.forward_backward_calls.append(microbatch_groups)
        controller.aux_loss_denominators_by_call.append(aux_loss_denominators)
        controller.ends_step_by_call.append(ends_step)
        step_calls += 1
        if on_forward_backward is not None:
            await on_forward_backward(version + 1)
        if not ends_step:
            return _RankValues({})
        loss_sum = float(step_calls)
        step_calls = 0
        return _RankValues({"loss/mean": loss_sum})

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

    async def release_active_groups(count, *, reason):
        events.append(f"release {count} {reason}")

    controller = object.__new__(Controller)
    controller.config = SimpleNamespace(
        async_loop=SimpleNamespace(
            target_offpolicy_steps=1,
            max_offpolicy_steps=None,
            num_prompts_per_train_step=5,
            num_training_steps=1,
            validation=ValidationConfig(),
        )
    )
    controller.forward_backward_calls = []
    controller.aux_loss_denominators_by_call = []
    controller.ends_step_by_call = []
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


def _batch(
    *, num_loss_tokens: int = 1, num_routed_tokens: int = 1, ends_step: bool = True
) -> SimpleNamespace:
    return SimpleNamespace(
        microbatch_groups=[],
        num_loss_tokens=num_loss_tokens,
        routing_token_counts=torch.tensor([num_routed_tokens]),
        group_ids=[],
        min_policy_versions=[0],
        metrics=[],
        ends_step=ends_step,
    )


def _batch_queue(num_batches: int) -> asyncio.Queue:
    queue: asyncio.Queue = asyncio.Queue()
    for _ in range(num_batches):
        queue.put_nowait(_batch(num_routed_tokens=4))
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
    controller = _controller(events)
    _run(controller, num_training_steps=2)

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
    # Each step's call divides its auxiliary losses by the batch's 4 routed tokens per loss token.
    torch.testing.assert_close(
        controller.aux_loss_denominators_by_call, [torch.tensor([4.0])] * 2
    )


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


def test_streamed_step_trains_each_batch_then_divides_its_metrics_once() -> None:
    events: list[str] = []
    controller = _controller(events)
    queue: asyncio.Queue = asyncio.Queue()
    for batch in (
        _batch(num_loss_tokens=3, num_routed_tokens=12, ends_step=False),
        _batch(num_loss_tokens=5, num_routed_tokens=4, ends_step=False),
        _batch(num_loss_tokens=4, num_routed_tokens=8),
    ):
        queue.put_nowait(batch)

    asyncio.run(controller._trainer_loop(queue, num_training_steps=1))

    # One call per batch, then one optimizer step for the step's 3 + 5 + 4 loss tokens.
    assert events[:4] == ["fwd_bwd 1", "fwd_bwd 1", "fwd_bwd 1", "optim 1"]
    assert len(controller.forward_backward_calls) == 3
    assert controller.ends_step_by_call == [False, False, True]
    # Each call's aux losses divide by the routed tokens per loss token sent so far:
    # 12 / 3, (12 + 4) / (3 + 5), and the step's (12 + 4 + 8) / 12 for the last call.
    torch.testing.assert_close(
        controller.aux_loss_denominators_by_call,
        [torch.tensor([4.0]), torch.tensor([2.0]), torch.tensor([2.0])],
    )
    # Each fake batch returns a summed loss of 1.0: 3.0 over 12 loss tokens.
    assert controller.logged_metrics[0]["loss/mean"].value.value == 0.25


def test_one_batch_step_divides_its_metrics_by_the_batch_count() -> None:
    events: list[str] = []
    controller = _controller(events)
    queue: asyncio.Queue = asyncio.Queue()
    queue.put_nowait(_batch(num_loss_tokens=4))

    asyncio.run(controller._trainer_loop(queue, num_training_steps=1))

    assert events[:2] == ["fwd_bwd 1", "optim 1"]
    assert controller.logged_metrics[0]["loss/mean"].value.value == 0.25


def test_stream_closing_mid_step_skips_the_optimizer_step() -> None:
    events: list[str] = []
    controller = _controller(events)
    queue: asyncio.Queue = asyncio.Queue()
    queue.put_nowait(_batch(ends_step=False))
    queue.put_nowait(None)

    asyncio.run(controller._trainer_loop(queue, num_training_steps=1))

    assert events == ["fwd_bwd 1"]


def test_nan_loss_mid_step_skips_the_optimizer_step() -> None:
    events: list[str] = []
    controller = _controller(events)
    results = iter([{}, {"loss/mean": float("nan")}])

    async def forward_backward(*args, **kwargs):
        events.append("fwd_bwd")
        return _RankValues(next(results))

    controller.trainer.all_ranks.forward_backward = _Endpoint(forward_backward)
    queue: asyncio.Queue = asyncio.Queue()
    queue.put_nowait(_batch(ends_step=False))
    queue.put_nowait(_batch())

    asyncio.run(controller._trainer_loop(queue, num_training_steps=1))

    assert events == ["fwd_bwd", "fwd_bwd"]


def test_batches_are_sent_before_earlier_calls_return() -> None:
    events: list[str] = []
    controller = _controller(events)
    calls: list[asyncio.Task] = []
    num_finished = 0
    num_in_flight_at_send: list[int] = []

    def forward_backward_call(*args, **kwargs):
        # Like the trainer actor: the call is sent at once, and calls run one after another.
        async def run(previous: asyncio.Task | None):
            nonlocal num_finished
            if previous is not None:
                await previous
            for _ in range(3):
                await asyncio.sleep(0)
            num_finished += 1
            events.append(f"finish {index}")
            return _RankValues({"loss/mean": 1.0})

        index = len(calls)
        num_in_flight_at_send.append(index + 1 - num_finished)
        events.append(f"send {index}")
        calls.append(asyncio.ensure_future(run(calls[-1] if calls else None)))
        return calls[-1]

    controller.trainer.by_dp_rank[0].forward_backward = SimpleNamespace(
        call=forward_backward_call
    )
    controller.batcher.maybe_release_oldest_batch = SimpleNamespace(
        broadcast=lambda: events.append("release")
    )
    queue: asyncio.Queue = asyncio.Queue()
    for ends_step in (False, False, False, False, True):
        queue.put_nowait(_batch(ends_step=ends_step))

    asyncio.run(controller._trainer_loop(queue, num_training_steps=1))

    # The second batch is sent while the first call runs; the third waits for the first call.
    assert events[:5] == ["send 0", "send 1", "finish 0", "release", "send 2"]
    assert num_in_flight_at_send[:3] == [1, 2, 2]
    assert max(num_in_flight_at_send) == 2
    # A batch's RDMA buffers are released only after its call returned.
    releases = [i for i, event in enumerate(events) if event == "release"]
    assert len(releases) == 5
    for index, release in enumerate(releases):
        assert events.index(f"finish {index}") < release
    assert events.index("finish 4") < events.index("optim 1")


def test_step_times_are_the_trainers_wait_and_forward_backward() -> None:
    controller = _controller([])

    async def forward_backward(*args, **kwargs):
        await asyncio.sleep(0.05)
        return _RankValues({"loss/mean": 1.0})

    controller.trainer.by_dp_rank[0].forward_backward = _Endpoint(forward_backward)

    async def run() -> None:
        queue: asyncio.Queue = asyncio.Queue()
        queue.put_nowait(_batch(ends_step=False))
        loop = asyncio.create_task(
            controller._trainer_loop(queue, num_training_steps=1)
        )
        # The trainer computes 0.05 s, then waits ~0.45 s for the step's last batch.
        await asyncio.sleep(0.5)
        queue.put_nowait(_batch())
        await loop

    asyncio.run(run())

    [metrics] = controller.logged_metrics
    wait_s = metrics["timing/step/wait_for_training_batch"].value.value
    forward_backward_s = metrics["timing/step/forward_backward"].value.value
    assert 0.09 <= forward_backward_s < 0.3
    assert wait_s >= 0.4


def test_forward_backward_failure_stops_the_step_at_once() -> None:
    async def failing_forward_backward(*args, **kwargs):
        raise RuntimeError("forward_backward failed")

    events: list[str] = []
    controller = _controller(events)
    controller.trainer.by_dp_rank[0].forward_backward = _Endpoint(
        failing_forward_backward
    )
    queue: asyncio.Queue = asyncio.Queue()
    # The step's other batches are still generating: the loop must not wait for them.
    queue.put_nowait(_batch(ends_step=False))

    with pytest.raises(ExceptionGroup) as raised:
        asyncio.run(
            asyncio.wait_for(
                controller._trainer_loop(queue, num_training_steps=1), timeout=5
            )
        )
    assert "forward_backward failed" in str(raised.value.exceptions[0])
    assert "optim 1" not in events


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


def test_pull_failure_with_a_queued_streamed_batch_fails_the_loop() -> None:
    """Pull 1 fails while step 2's first streamed batch fills the queue, so its error stays out of
    the queue. The loop raises it after that batch instead of waiting for the step's next one."""

    async def failing_pull():
        raise RuntimeError("pull failed")

    controller = _controller([], on_pull=failing_pull)
    controller.config.async_loop.num_training_steps = 2

    async def sync_log_step(step):
        # Let pull 1 fail before step 2 takes its batch.
        for _ in range(5):
            await asyncio.sleep(0)

    controller._rollouter.sync_log_step = sync_log_step

    async def run() -> None:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        queue.put_nowait(_batch())
        loop = asyncio.create_task(
            controller._trainer_loop(queue, num_training_steps=2)
        )
        await queue.put(_batch(ends_step=False))
        try:
            await asyncio.wait_for(loop, timeout=10)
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
        # The step's TaskGroup of forward_backward calls raises the failure in an ExceptionGroup.
        with pytest.raises(ExceptionGroup) as raised:
            await asyncio.wait_for(
                controller._trainer_loop(_batch_queue(2), num_training_steps=2),
                timeout=10,
            )
        assert "forward/backward failed" in str(raised.value.exceptions[0])
        (pull,) = controller._model_state_dict_pull_tasks
        assert not pull.done()

    asyncio.run(run())
