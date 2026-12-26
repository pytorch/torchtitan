# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from torchtitan.observability import metrics
from torchtitan.observability.logging import NoColor
from torchtitan.observability.metrics import DeviceMemStats, MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan.training_engine import ForwardBackwardResult, TrainingEngine


class _FakeMemoryMonitor:
    def __init__(self) -> None:
        self.resets = 0

    def reset_peak_stats(self) -> None:
        self.resets += 1

    def get_peak_stats(self) -> DeviceMemStats:
        return DeviceMemStats(0, 0.0, 0, 0.0, 0, 0)


def test_validation_is_measured_on_its_own_window(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(metrics.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(metrics.torch.accelerator, "is_available", lambda: False)
    logged = {}

    processor = object.__new__(MetricsProcessor)
    processor.parallelism_context = SimpleNamespace(non_data_parallel_size=1)
    processor.color = NoColor()
    processor.loggers = [SimpleNamespace(log=lambda m, step: logged.update(m))]
    processor.device_memory_monitor = _FakeMemoryMonitor()
    # 50 s of training (and checkpointing) since the last training log.
    processor.ntokens_since_last_log = 5000
    processor.data_loading_times = [0.5, 0.5]
    processor._window_start = 50.0
    processor.step_last_log = 8

    processor.reset()
    processor.ntokens_since_last_log += 800  # what the validator counts
    now[0] = 104.0
    processor.log_validation(loss=1.0, step=10)

    assert logged["validation_metrics/throughput(tps)"] == 200
    assert processor.data_loading_times == []
    assert processor.device_memory_monitor.resets == 1
    assert processor.step_last_log == 10


def test_async_log_uses_the_window_at_log_time(monkeypatch) -> None:
    """The next step fetches data before the flush; that must not count."""
    now = [100.0]
    monkeypatch.setattr(metrics.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(metrics.torch.accelerator, "is_available", lambda: False)
    logged = {}
    traced = []
    monkeypatch.setattr(
        metrics.sl,
        "log_trace_scalar",
        lambda scalars, **kwargs: traced.append((scalars, kwargs)),
    )

    processor = object.__new__(MetricsProcessor)
    processor.parallelism_context = SimpleNamespace(non_data_parallel_size=1)
    processor.color = NoColor()
    processor.loggers = [SimpleNamespace(log=lambda m, step: logged.update(m))]
    processor.device_memory_monitor = _FakeMemoryMonitor()
    processor.gpu_peak_flops = None
    processor.has_quantization = False
    processor.ntokens_since_last_log = 0
    processor.data_loading_times = []
    processor.step_last_log = 0
    processor._pending = None

    processor.reset()
    processor.ntokens_since_last_log += 800
    processor.data_loading_times.append(1.0)
    now[0] = 104.0
    metrics.sl.set_step(1, relative_step=1)
    # Under PP, ranks without the last stage log a (1,)-shaped loss.
    processor.log_async(
        1,
        torch.tensor([2.5]),
        torch.tensor([3.0]),
        torch.tensor(0.5),
        {"n_tokens_seen": torch.tensor(800)},
        num_flops=0.0,
        trace_scalars={"global_valid_tokens": torch.tensor(800)},
    )
    assert logged == {}

    # The next step starts a window and fetches its data before the flush.
    metrics.sl.set_step(2, relative_step=2)
    processor.reset()
    processor.ntokens_since_last_log += 800
    now[0] = 110.0
    processor.flush()

    assert logged["throughput(tps)"] == 200
    assert logged["time_metrics/data_loading(%)"] == 25
    assert logged["loss_metrics/global_avg_loss"] == 2.5
    assert logged["loss_metrics/global_max_loss"] == 3.0
    assert logged["grad_norm"] == 0.5
    assert logged["n_tokens_seen"] == 800
    assert processor.step_last_log == 1
    assert traced == [({"global_valid_tokens": 800}, {"step": 1, "relative_step": 1})]


def test_should_log_does_not_mutate_step_last_log() -> None:
    processor = object.__new__(MetricsProcessor)
    processor.config = SimpleNamespace(log_freq=5)
    processor.step_last_log = None

    assert processor.should_log(10) is True
    assert processor.should_log(1) is True
    assert processor.step_last_log is None


def _run_trainer_window(
    monkeypatch,
    *,
    loaded_step: int,
    final_step: int,
    log_freq: int,
    validate_step: int | None = None,
    lookahead_step: int | None = None,
) -> tuple[list[int], dict[int, float]]:
    now = [100.0]
    monkeypatch.setattr(metrics.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(metrics.torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(
        metrics.sl,
        "log_trace_scalar",
        lambda scalars, **kwargs: None,
    )
    monkeypatch.setattr("torchtitan.trainer.collect_aux_loss_metrics", lambda _: {})

    logged_end_to_end: dict[int, float] = {}

    def record_log(metric_values: dict[str, float], step: int) -> None:
        if "time_metrics/end_to_end(s)" in metric_values:
            logged_end_to_end[step] = metric_values["time_metrics/end_to_end(s)"]

    processor = object.__new__(MetricsProcessor)
    processor.config = SimpleNamespace(log_freq=log_freq)
    processor.parallelism_context = SimpleNamespace(non_data_parallel_size=1)
    processor.color = NoColor()
    processor.loggers = [SimpleNamespace(log=record_log)]
    processor.device_memory_monitor = _FakeMemoryMonitor()
    processor.gpu_peak_flops = None
    processor.has_quantization = False
    processor.ntokens_since_last_log = 0
    processor.data_loading_times = []
    processor._window_start = now[0]
    processor.step_last_log = None
    processor._pending = None

    reset_steps: list[int] = []
    orig_reset = processor.reset

    def tracking_reset() -> None:
        reset_steps.append(engine.num_completed_steps + 1)
        orig_reset()

    processor.reset = tracking_reset

    if lookahead_step is not None:
        processor.should_log(lookahead_step)

    # Simulate model init and checkpoint loading elapsed before the first step.
    now[0] += 50.0

    def forward_backward(
        *, microbatch_groups, global_loss_token_counts, global_routing_token_counts
    ) -> ForwardBackwardResult:
        # Varying per-step durations ensure each window divisor yields a distinct mean.
        now[0] += float(engine.num_completed_steps - loaded_step + 1)
        return ForwardBackwardResult(torch.tensor(2.0), [], 600.0)

    engine = SimpleNamespace(
        config=SimpleNamespace(
            model=SimpleNamespace(traverse=lambda _: iter(())),
            training=SimpleNamespace(
                num_tokens_per_microbatch_per_dp_rank=8,
                accelerator_graph_per_microbatch_group=False,
                disable_accelerator_graphs=True,
            ),
        ),
        optim=SimpleNamespace(
            zero_grad=MagicMock(),
            lr_schedulers=SimpleNamespace(get_metrics=MagicMock(return_value={})),
            step=MagicMock(return_value=torch.tensor(1.0)),
        ),
        parallelism_context=SimpleNamespace(
            dp_enabled=False,
            dp_replicate=1,
            dp_shard=1,
            pp_enabled=False,
            dp_cp_enabled=False,
            ep_enabled=False,
            dp_replicate_enabled=False,
            get_mesh=lambda name: None,
            get_optional_mesh=lambda name: None,
        ),
        gradient_accumulation_steps=1,
        num_pp_microbatches=1,
        device=torch.device("cpu"),
        forward_backward=forward_backward,
        loss=torch.tensor(2.0),
        sdc_replayer=None,
        model_parts=[],
        model_config=SimpleNamespace(mtp_layers=None),
        checkpointer=SimpleNamespace(maybe_wait_for_staging=MagicMock()),
        num_completed_steps=loaded_step,
        ntokens_seen=loaded_step * 8,
    )
    engine.optim_step = lambda: TrainingEngine.optim_step(engine)

    trainer = SimpleNamespace(
        engine=engine,
        config=engine.config,
        gradient_accumulation_steps=1,
        num_pp_microbatches=1,
        metrics_processor=processor,
        _local_num_flops_since_last_log=0,
    )

    batches = [
        SimpleNamespace(
            loss_token_counts=torch.tensor(8),
            routing_token_counts=torch.tensor([8]),
        )
        for _ in range(final_step - loaded_step)
    ]
    data_iterator = Trainer.microbatch_generator(trainer, iter(batches))

    while engine.num_completed_steps < final_step:
        Trainer.train_step(trainer, data_iterator)
        if validate_step is not None and engine.num_completed_steps == validate_step:
            processor.flush()
            orig_reset()
            processor.ntokens_since_last_log += 8
            now[0] += 5.0
            processor.log_validation(loss=1.0, step=validate_step)
    processor.flush()
    return reset_steps, logged_end_to_end


@pytest.mark.parametrize(
    "loaded_step, final_step, log_freq, validate_step, lookahead_step, "
    "expected_resets, expected_end_to_end",
    [
        (0, 10, 10, None, 10, [1, 2], {1: 1.0, 10: 6.0}),
        (8, 9, 1, None, 10, [9], {9: 1.0}),
        (96, 100, 100, None, 100, [97], {100: 2.5}),
        (0, 10, 10, 5, 10, [1, 2, 6], {1: 1.0, 10: 8.0}),
    ],
    ids=["fresh", "resume_8_to_9", "resume_96_to_100", "validate_off_log_step"],
)
def test_lookahead_should_log_matches_baseline_training_window(
    monkeypatch,
    loaded_step: int,
    final_step: int,
    log_freq: int,
    validate_step: int | None,
    lookahead_step: int,
    expected_resets: list[int],
    expected_end_to_end: dict[int, float],
) -> None:
    baseline_resets, baseline_e2e = _run_trainer_window(
        monkeypatch,
        loaded_step=loaded_step,
        final_step=final_step,
        log_freq=log_freq,
        validate_step=validate_step,
        lookahead_step=None,
    )
    lookahead_resets, lookahead_e2e = _run_trainer_window(
        monkeypatch,
        loaded_step=loaded_step,
        final_step=final_step,
        log_freq=log_freq,
        validate_step=validate_step,
        lookahead_step=lookahead_step,
    )
    assert baseline_resets == expected_resets
    assert baseline_e2e == pytest.approx(expected_end_to_end)
    assert lookahead_resets == baseline_resets
    assert lookahead_e2e == pytest.approx(baseline_e2e)
