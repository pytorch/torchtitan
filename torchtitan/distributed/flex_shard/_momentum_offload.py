# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stage host momentum without moving Muon's parameters or compute buffers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor


@dataclass
class _MomentumSlot:
    ready: Any
    prepared: Any
    stored: Any
    buffer: Tensor | None = None


class MomentumOffload:
    """Two-slot DMA pipeline, consumed in the runtime's prepare order.

    All methods run on the caller thread. A failed step is fatal, as it may
    already have changed parameters or momentum.
    """

    def __init__(
        self,
        parameters: Sequence[DTensor],
        *,
        fraction: float,
        prepare_order: Sequence[DTensor],
    ) -> None:
        device = parameters[0].to_local().device
        if device.type == "cpu":
            raise ValueError("momentum CPU offload requires accelerator parameters")
        # pyrefly: ignore [read-only]
        self.device = device
        self.handle = torch.get_device_module(device)
        self.all_parameters = tuple(parameters)
        self.momenta: dict[DTensor, DTensor] = {}
        target_bytes = fraction * sum(param.to_local().nbytes for param in parameters)
        offloaded_bytes = 0
        for param in parameters:
            if offloaded_bytes >= target_bytes:
                break
            local = param.to_local()
            if not local.is_contiguous():
                raise ValueError("momentum CPU offload requires contiguous shards")
            if not local.numel():
                continue
            self.momenta[param] = cast(
                DTensor,
                torch.zeros_like(
                    param,
                    device="cpu",
                    pin_memory=True,
                    memory_format=torch.preserve_format,
                ),
            )
            offloaded_bytes += local.nbytes
        self.parameters = tuple(
            param for param in prepare_order if param in self.momenta
        )
        self.capacity = max(
            (param.to_local().nbytes for param in self.parameters), default=0
        )
        with self.handle.device(device):
            self.h2d = self.handle.Stream()
            self.d2h = self.handle.Stream()
            self.slots = tuple(
                _MomentumSlot(
                    self.handle.Event(), self.handle.Event(), self.handle.Event()
                )
                for _ in range(2)
            )

    def restore_state(self, state: dict[Tensor, Any]) -> None:
        # Initialize empty shards too, so init_optim_state does not trigger a
        # partial step; Muon requires every gradient when stepping.
        for param in self.all_parameters:
            if param in self.momenta:
                state[param]["momentum_buffer"] = self.momenta[param]
            elif "momentum_buffer" not in state[param]:
                state[param]["momentum_buffer"] = torch.zeros_like(
                    param, memory_format=torch.preserve_format
                )

    def begin(self) -> None:
        self.index = 0
        caller = self.handle.current_stream(self.device)
        for slot in self.slots:
            slot.buffer = torch.empty(
                self.capacity, dtype=torch.uint8, device=self.device
            )
            slot.buffer.record_stream(self.h2d)
            slot.buffer.record_stream(self.d2h)
        self.h2d.wait_stream(caller)
        self._load(0)
        self._load(1)

    def _view(self, index: int) -> Tensor:
        host = self.momenta[self.parameters[index]].to_local()
        buffer = self.slots[index % 2].buffer
        assert buffer is not None
        return buffer[: host.nbytes].view(host.dtype).view(host.shape)

    def _load(self, index: int) -> None:
        if index >= len(self.parameters):
            return
        slot = self.slots[index % 2]
        with self.handle.stream(self.h2d):
            if index >= 2:
                self.h2d.wait_event(slot.stored)
            self._view(index).copy_(
                self.momenta[self.parameters[index]].to_local(), non_blocking=True
            )
            slot.ready.record(self.h2d)

    def acquire(self, param: DTensor) -> Tensor:
        if (
            self.index >= len(self.parameters)
            or self.parameters[self.index] is not param
        ):
            raise RuntimeError("momentum prefetch does not match runtime prepare order")
        slot = self.slots[self.index % 2]
        current = self.handle.current_stream(self.device)
        current.wait_event(slot.ready)
        return self._view(self.index)

    def store(self) -> None:
        index = self.index
        slot = self.slots[index % 2]
        slot.prepared.record(self.handle.current_stream(self.device))
        with self.handle.stream(self.d2h):
            self.d2h.wait_event(slot.prepared)
            self.momenta[self.parameters[index]].to_local().copy_(
                self._view(index), non_blocking=True
            )
            slot.stored.record(self.d2h)
        self._load(index + 2)
        self.index += 1

    def finish(self) -> None:
        self.handle.current_stream(self.device).wait_stream(self.d2h)
        for slot in self.slots:
            slot.buffer = None

    @torch.no_grad()
    def prepare_load(
        self, state_dict: dict[str, Any], param_groups: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.d2h.synchronize()
        state = dict(state_dict["state"])
        for saved_group, group in zip(
            state_dict["param_groups"], param_groups, strict=True
        ):
            for saved_id, param in zip(
                saved_group["params"], group["params"], strict=True
            ):
                if param not in self.momenta:
                    continue
                saved = dict(state.get(saved_id, {}))
                source = saved.pop("momentum_buffer", None)
                target = self.momenta[param].to_local()
                if source is None:
                    target.zero_()
                else:
                    if isinstance(source, DTensor) and (
                        source.shape != param.shape
                        or source.placements != param.placements
                        or source.device_mesh != param.device_mesh
                    ):
                        raise ValueError(
                            "loaded momentum layout does not match its parameter"
                        )
                    source = (
                        source.to_local() if isinstance(source, DTensor) else source
                    )
                    if source.shape != target.shape:
                        raise ValueError(
                            "loaded momentum shape does not match its shard"
                        )
                    if (
                        source.data_ptr() != target.data_ptr()
                        or source.dtype != target.dtype
                    ):
                        target.copy_(source)
                # The standard loader would move CPU momentum to the parameter
                # device. Restore the existing pinned tensor after it loads groups.
                state[saved_id] = saved
        return {**state_dict, "state": state}
