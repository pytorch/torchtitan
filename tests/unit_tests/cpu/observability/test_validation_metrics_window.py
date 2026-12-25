# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import torch

from torchtitan.observability import metrics
from torchtitan.observability.logging import NoColor
from torchtitan.observability.metrics import DeviceMemStats, HostRatio, MetricsProcessor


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
    logged = []

    processor = object.__new__(MetricsProcessor)
    processor.parallelism_context = SimpleNamespace(non_data_parallel_size=1)
    processor.color = NoColor()
    processor.loggers = [
        SimpleNamespace(log=lambda m, step: logged.append((step, dict(m))))
    ]
    processor.device_memory_monitor = _FakeMemoryMonitor()
    # 50 s of training (and checkpointing) since the last training log.
    processor.ntokens_since_last_log = 5000
    processor.data_loading_times = [0.5, 0.5]
    processor._window_start = 50.0
    processor.step_last_log = 8
    processor._pending = []

    processor.reset()
    processor.ntokens_since_last_log += 800  # what the validator counts
    now[0] = 104.0
    processor.log_validation_async(
        10, loss=torch.tensor(1.0), extra_metrics={"x/max": torch.tensor(2.0)}
    )
    assert logged == []
    assert processor.step_last_log == 10

    # The next training step starts its window before the flush emits the
    # validation; neither may count toward the validation window.
    processor.reset()
    processor.ntokens_since_last_log += 300
    now[0] = 110.0
    processor.flush()

    ((step, values),) = logged
    assert step == 10
    assert values["validation_metrics/throughput(tps)"] == 200
    assert values["validation_metrics/loss"] == 1.0
    assert values["x/max"] == 2.0
    assert processor.data_loading_times == []
    assert processor.device_memory_monitor.resets == 2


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
    processor._pending = []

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


def test_validation_log_is_emitted_after_queued_training_log(monkeypatch) -> None:
    """Queuing a validation waits for nothing; flush emits both logs in order."""
    monkeypatch.setattr(metrics.torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(metrics.sl, "log_trace_scalar", lambda *args, **kwargs: None)
    logged = []

    processor = object.__new__(MetricsProcessor)
    processor.parallelism_context = SimpleNamespace(non_data_parallel_size=1)
    processor.color = NoColor()
    processor.loggers = [
        SimpleNamespace(log=lambda m, step: logged.append((step, sorted(m))))
    ]
    processor.device_memory_monitor = _FakeMemoryMonitor()
    processor.gpu_peak_flops = None
    processor.has_quantization = False
    processor.ntokens_since_last_log = 0
    processor.data_loading_times = []
    processor.step_last_log = 0
    processor._pending = []
    processor.reset()
    processor.ntokens_since_last_log += 800
    processor.data_loading_times.append(1.0)

    processor.log_async(
        1,
        torch.tensor(2.5),
        torch.tensor(3.0),
        torch.tensor(0.5),
        num_flops=0.0,
    )
    processor.reset()
    processor.log_validation_async(1, loss=torch.tensor(1.0))
    assert logged == []

    processor.flush()
    assert [step for step, _ in logged] == [1, 1]
    assert "loss_metrics/global_avg_loss" in logged[0][1]
    assert "validation_metrics/loss" in logged[1][1]
    processor.flush()
    assert len(logged) == 2

    # A HostRatio of device scalars is divided in float64 on the host.
    emitted = []
    processor.loggers = [SimpleNamespace(log=lambda m, step: emitted.append(m))]
    processor.log_validation_async(
        2, loss=HostRatio(torch.tensor(1.0), torch.tensor(3))
    )
    processor.flush()
    assert emitted[0]["validation_metrics/loss"] == 1.0 / 3
