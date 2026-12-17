# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Runtime step-latency drift monitor comparing measured vs. predicted performance.

Purpose and Design Rationale
----------------------------
Tracks an exponential moving average (EMA) of measured training step latencies against
the compiler's predicted ``expected_step_us`` along with a bounded rolling history window.
When sustained relative drift exceeds ``drift_threshold`` after ``min_steps`` warm-up
observations, flags ``drifted`` so higher-level controllers can trigger replanning.

Public API Overview
-------------------
- ``RuntimeDriftMonitor``: Rolling EMA drift tracker with ``observe(step_time_us)``,
  ``drifted``, ``recent_step_times_us``, ``relative_error``, and ``reset()``.

Example
-------
>>> from torchtitan.distributed.execution_plan.runtime.drift import RuntimeDriftMonitor
>>> mon = RuntimeDriftMonitor(expected_step_us=1000.0, drift_threshold=0.2)
>>> mon.observe(1050.0)
False
>>> mon.drifted
False
"""


class RuntimeDriftMonitor:
    """Rolling EMA tracker flagging sustained drift between predicted and measured step latency."""

    def __init__(
        self,
        *,
        expected_step_us: float,
        drift_threshold: float = 0.20,
        ema_alpha: float = 0.2,
        min_steps: int = 5,
        history_window: int = 16,
    ) -> None:
        self.expected_step_us = max(1.0, float(expected_step_us))
        self.drift_threshold = float(drift_threshold)
        self.ema_alpha = float(ema_alpha)
        self.min_steps = int(min_steps)
        self.history_window = max(1, int(history_window))
        self.ema_us: float | None = None
        self.steps_observed: int = 0
        self.drifted: bool = False
        self._recent_step_times_us: list[float] = []

    @property
    def recent_step_times_us(self) -> list[float]:
        """Return bounded list of the most recent observed step times in microseconds."""
        return list(self._recent_step_times_us)

    @property
    def relative_error(self) -> float | None:
        """Return current relative EMA error against ``expected_step_us``, or ``None`` if empty."""
        if self.ema_us is None:
            return None
        return abs(self.ema_us - self.expected_step_us) / self.expected_step_us

    def observe(self, step_time_us: float) -> bool:
        """Record ``step_time_us`` and return True if sustained relative drift exceeds threshold."""
        val = float(step_time_us)
        self._recent_step_times_us.append(val)
        if len(self._recent_step_times_us) > self.history_window:
            self._recent_step_times_us = self._recent_step_times_us[-self.history_window :]

        self.steps_observed += 1
        if self.ema_us is None:
            self.ema_us = val
        else:
            self.ema_us = self.ema_alpha * val + (1.0 - self.ema_alpha) * self.ema_us

        if self.steps_observed < self.min_steps:
            self.drifted = False
            return False

        rel_err = abs(self.ema_us - self.expected_step_us) / self.expected_step_us
        self.drifted = rel_err > self.drift_threshold
        return self.drifted

    def reset(self) -> None:
        """Clear all EMA, drift flag, and rolling history state."""
        self.ema_us = None
        self.steps_observed = 0
        self.drifted = False
        self._recent_step_times_us.clear()
