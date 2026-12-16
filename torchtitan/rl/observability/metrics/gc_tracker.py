# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-process CPython garbage-collection pause tracker."""

from __future__ import annotations

import gc
import time

from .types import Max, Metric, Sum


class GCPauseTracker:
    """Measure CPython GC pause time for one process role via ``gc.callbacks``.

    Flush at step boundaries to emit ``Sum``/``Max`` metrics and reset counters.

    Example:

        tracker = GCPauseTracker("controller")
        ...  # two GC pauses of 12 ms and 5 ms
        tracker.flush()
        # -> [Metric("controller/gc_pause_ms", Sum(17.0)),
        #     Metric("controller/gc_pause_ms", Max(12.0)),
        #     Metric("controller/gc_collections", Sum(2.0))]
        tracker.close()

    Note: CPython runs one collection at a time, so ``start``/``stop`` pairs do not
    interleave. A concurrent ``flush()`` on another thread can drop at most one
    update; no lock is taken because allocating inside a flush can trigger GC and
    re-enter the callback.
    """

    def __init__(self, role: str) -> None:
        self._pause_key = f"{role}/gc_pause_ms"
        self._collections_key = f"{role}/gc_collections"
        self._pause_start: float | None = None
        self._pause_ms_sum = 0.0
        self._pause_ms_max = 0.0
        self._collections = 0
        self._closed = False
        gc.callbacks.append(self._on_gc)

    def _on_gc(self, phase: str, info: dict[str, int]) -> None:
        del info
        if phase == "start":
            self._pause_start = time.perf_counter()
        elif phase == "stop" and self._pause_start is not None:
            pause_ms = (time.perf_counter() - self._pause_start) * 1000.0
            self._pause_start = None
            self._pause_ms_sum += pause_ms
            if pause_ms > self._pause_ms_max:
                self._pause_ms_max = pause_ms
            self._collections += 1

    def flush(self) -> list[Metric]:
        """Return GC pause metrics since the last flush, then reset counters."""
        pause_sum = self._pause_ms_sum
        pause_max = self._pause_ms_max
        collections = self._collections
        self._pause_ms_sum = 0.0
        self._pause_ms_max = 0.0
        self._collections = 0
        return [
            Metric(self._pause_key, Sum(pause_sum)),
            Metric(self._pause_key, Max(pause_max)),
            Metric(self._collections_key, Sum(float(collections))),
        ]

    def close(self) -> None:
        """Unregister the ``gc.callbacks`` hook (idempotent)."""
        if self._closed:
            return
        self._closed = True
        gc.callbacks.remove(self._on_gc)
