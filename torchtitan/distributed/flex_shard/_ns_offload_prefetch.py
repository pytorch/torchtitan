# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bounded CPU-to-accelerator staging for Newton-Schulz compute windows."""

import math
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor


@dataclass
class _OffloadJob:
    shape: torch.Size | tuple[int, ...]
    dtype: torch.dtype
    prepare: Callable[[Tensor], None]
    compute: Callable[[Tensor], None]
    finalize: Callable[[Tensor], None]


@dataclass
class _StagingSlot:
    ready: Any
    computed: Any
    done: Any
    buffers: dict[torch.dtype, tuple[Tensor, Tensor]] = field(default_factory=dict)
    device_buffer: Tensor | None = None


class _NsOffloadPrefetcher:
    """Use two staging slots; consume each result before its slot is reused."""

    _device: torch.device

    def __init__(self, device: torch.device) -> None:
        # pyrefly: ignore [read-only]
        self._device = device
        self.handle = torch.get_device_module(device)
        with self.handle.device(device):
            self.h2d = self.handle.Stream()
            self.compute = self.handle.Stream()
            self.d2h = self.handle.Stream()
            self.slots = tuple(
                _StagingSlot(
                    self.handle.Event(), self.handle.Event(), self.handle.Event()
                )
                for _ in range(2)
            )

    @torch.no_grad()
    def run(self, jobs: Sequence[_OffloadJob]) -> None:
        if not jobs:
            return
        capacities: dict[torch.dtype, int] = {}
        for job in jobs:
            capacities[job.dtype] = max(
                capacities.get(job.dtype, 0), math.prod(job.shape)
            )
        pending = deque()

        @torch.no_grad()
        def stage(index: int) -> tuple[_StagingSlot, Tensor, Tensor]:
            job = jobs[index]
            slot = self.slots[index % 2]
            with self.handle.device(self._device):
                if index >= 2:
                    slot.done.synchronize()
                capacity = capacities[job.dtype]
                buffers = slot.buffers.get(job.dtype)
                if buffers is None or buffers[0].numel() < capacity:
                    buffers = (
                        torch.empty(capacity, dtype=job.dtype, pin_memory=True),
                        torch.empty(capacity, dtype=job.dtype, pin_memory=True),
                    )
                    slot.buffers[job.dtype] = buffers
                device = slot.device_buffer
                if (
                    device is None
                    or device.dtype != job.dtype
                    or device.numel() < capacity
                ):
                    with self.handle.stream(self.h2d):
                        device = torch.empty(
                            capacity, dtype=job.dtype, device=self._device
                        )
                    slot.device_buffer = device
                size = math.prod(job.shape)
                source, output = (b[:size].view(job.shape) for b in buffers)
                device = device[:size].view(job.shape)
                job.prepare(source)
                with self.handle.stream(self.h2d):
                    device.copy_(source, non_blocking=True)
                    slot.ready.record(self.h2d)
                return slot, output, device

        def finish() -> None:
            job, slot, output = pending.popleft()
            slot.done.synchronize()
            job.finalize(output)

        # The executor is drained before buffers or callback captures can die.
        with self.handle.device(self._device), ThreadPoolExecutor(
            max_workers=1
        ) as worker:
            self.h2d.wait_stream(self.handle.current_stream(self._device))
            future = worker.submit(stage, 0)
            try:
                for index, job in enumerate(jobs):
                    assert future is not None
                    slot, output, device = future.result()
                    future = (
                        worker.submit(stage, index + 1)
                        if index + 1 < len(jobs)
                        else None
                    )
                    with self.handle.stream(self.compute):
                        self.compute.wait_event(slot.ready)
                        job.compute(device)
                        slot.computed.record(self.compute)
                    with self.handle.stream(self.d2h):
                        self.d2h.wait_event(slot.computed)
                        output.copy_(device, non_blocking=True)
                        slot.done.record(self.d2h)
                    pending.append((job, slot, output))
                    if len(pending) == 2:
                        finish()
                while pending:
                    finish()
            finally:
                try:
                    if future is not None:
                        future.result()
                finally:
                    # Also cover an exception between H2D and recording done.
                    self.h2d.synchronize()
                    self.compute.synchronize()
                    self.d2h.synchronize()

    def release(self) -> None:
        """Keep pinned host capacity, releasing accelerator storage after step."""
        for slot in self.slots:
            slot.device_buffer = None
