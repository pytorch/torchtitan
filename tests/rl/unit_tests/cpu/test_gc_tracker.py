# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import gc
from unittest.mock import patch

from torchtitan.rl.observability.metrics import GCPauseTracker, MetricsProcessor


def test_gc_pause_tracker_accumulates_flushes_and_unregisters() -> None:
    callbacks_before = len(gc.callbacks)
    tracker = GCPauseTracker("controller")
    assert len(gc.callbacks) == callbacks_before + 1

    # Two synthetic pauses: 12.0 ms and 5.0 ms.
    times = iter([1.000, 1.012, 2.000, 2.005])
    with patch(
        "torchtitan.rl.observability.metrics.gc_tracker.time.perf_counter",
        side_effect=lambda: next(times),
    ):
        tracker._on_gc("start", {"generation": 2})
        tracker._on_gc("stop", {"generation": 2})
        tracker._on_gc("start", {"generation": 0})
        tracker._on_gc("stop", {"generation": 0})

    reduced = MetricsProcessor._aggregate_metrics(tracker.flush())
    assert abs(reduced["controller/gc_pause_ms/sum"] - 17.0) < 1e-6
    assert abs(reduced["controller/gc_pause_ms/max"] - 12.0) < 1e-6
    assert reduced["controller/gc_collections/sum"] == 2.0

    # Second flush after reset reports zeros.
    reduced_empty = MetricsProcessor._aggregate_metrics(tracker.flush())
    assert reduced_empty["controller/gc_pause_ms/sum"] == 0.0
    assert reduced_empty["controller/gc_pause_ms/max"] == 0.0
    assert reduced_empty["controller/gc_collections/sum"] == 0.0

    tracker.close()
    tracker.close()  # idempotent
    assert len(gc.callbacks) == callbacks_before
