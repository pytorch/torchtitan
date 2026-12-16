# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import gc
import time

from .types import Max, Mean, Metric


class GarbageCollectionTime:
    """Measure how long Python's garbage collector runs in this process.

    A collection holds the GIL, so no other Python code in the process runs until it ends. A
    full collection visits every list, dict and object the process holds, so it takes longer
    as they grow.

    Example:

        garbage_collection_time = GarbageCollectionTime("generator")
        ...  # over 10 s, Python runs three collections: 2 ms, 3 ms and 900 ms
        garbage_collection_time.flush()
        # -> [Metric("generator/gc_collect_ms", Max(900.0)),  # the longest collection
        #     Metric("generator/gc_collect_ms_per_s", Mean(905.0, count=10.0))]
        #     # 90.5 ms of each second went to collections
        garbage_collection_time.flush()
        # -> Max and Mean 0 when no collection ran since: each flush starts over
        garbage_collection_time.close()

    Args:
        role: The kind of process, used as the key's first part: "generator" ->
            `generator/gc_collect_ms`.
    """

    def __init__(self, role: str) -> None:
        self._key = f"{role}/gc_collect_ms"
        self._collection_start_time = time.monotonic()
        self._max_collection_s = 0.0
        self._total_collection_s = 0.0
        self._flush_time = time.monotonic()
        gc.callbacks.append(self._on_collection)

    def _on_collection(self, phase: str, info: dict[str, int]) -> None:
        # Python calls this at the start and at the stop of every collection, automatic or
        # `gc.collect()`, on the thread that triggered it. No lock and no logging here: the
        # code the collection interrupted may hold the same lock.
        if phase == "start":
            self._collection_start_time = time.monotonic()
            return

        collection_s = time.monotonic() - self._collection_start_time

        # No call from here on, so a `flush` on another thread can't run in the middle.
        if collection_s > self._max_collection_s:
            self._max_collection_s = collection_s
        self._total_collection_s += collection_s

    def flush(self) -> list[Metric]:
        """Return the collection time since the last flush, then reset."""
        now = time.monotonic()

        # Each read and its reset have no call in between. CPython starts a collection or switches
        # threads only at a call or a loop, so no collection time falls between them and is lost.
        max_collection_s, self._max_collection_s = self._max_collection_s, 0.0
        total_collection_s, self._total_collection_s = self._total_collection_s, 0.0
        elapsed_s, self._flush_time = now - self._flush_time, now

        return [
            Metric(self._key, Max(1000 * max_collection_s)),
            # count = the seconds covered, so across flushes and processes the Mean is ms per second.
            Metric(
                f"{self._key}_per_s", Mean(1000 * total_collection_s, count=elapsed_s)
            ),
        ]

    def close(self) -> None:
        gc.callbacks.remove(self._on_collection)
