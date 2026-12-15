# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Asynchronous layer-wise CPU parameter and optimizer state offload manager.

Purpose and Design Rationale
----------------------------
Realizes ``StateResidency.cpu_offload = True`` cleanly without blocking GPU compute:
master parameters and optimizer states reside in pinned CPU memory, weights are
prefetched asynchronously onto GPU via a dedicated H2D CUDA stream prior to layer
forward/backward execution, and accumulated gradients are streamed asynchronously back
to CPU over a dedicated D2H stream so the CPU optimizer update overlaps subsequent GPU
computation.

Academic Background and Formal Definitions
------------------------------------------
- **ZeRO-Offload / Layer-Wise State Streaming**: Reduces persistent GPU HBM footprint of
  model states `(theta, g, m, v)` from `O(L)` to `O(1)` active layers by double-buffering
  pinned host-to-device parameter prefetches and device-to-host gradient reductions.

Public API Overview
-------------------
- ``OffloadedStateSlot``: Pinned CPU master parameters, CPU gradient buffers, and active
  CUDA event handles for one `StateId`.
- ``CpuStateOffloadManager``: Coordinates async H2D weight prefetch, GPU parameter
  binding, async D2H gradient offload, and CPU AdamW/SGD optimizer stepping.
  - ``register_state(state_id, module, lr, weight_decay)``
  - ``prefetch_to_gpu_async(state_id)``
  - ``wait_gpu_ready(state_id, compute_stream)``
  - ``offload_grads_and_release_gpu(state_id, compute_stream)``
  - ``step_cpu_optimizers()``

Example
-------
>>> import torch, torch.nn as nn
>>> from torchtitan.distributed.execution_plan.runtime.cpu_state_offload import CpuStateOffloadManager
>>> mgr = CpuStateOffloadManager(device=torch.device("cpu"))
>>> mgr.register_state(0, nn.Linear(8, 8))
>>> 0 in mgr.slots
True

References
----------
- Ren et al., "ZeRO-Offload: Democratizing Billion-Scale Model Training," USENIX ATC 2021.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(slots=True)
class OffloadedStateSlot:
    """Pinned host master parameters, CPU gradients, and stream handoff events for one state."""

    state_id: int
    module: nn.Module
    cpu_params: list[nn.Parameter]
    optimizer: torch.optim.Optimizer
    h2d_event: torch.cuda.Event | None = None
    d2h_event: torch.cuda.Event | None = None
    resident_on_gpu: bool = False


class CpuStateOffloadManager:
    """Manages async layer-wise CPU parameter/optimizer offload with overlapped H2D/D2H."""

    def __init__(self, *, device: torch.device) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.h2d_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        self.d2h_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        self.slots: dict[int, OffloadedStateSlot] = {}

    def register_state(
        self,
        state_id: int,
        module: nn.Module,
        *,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
    ) -> OffloadedStateSlot:
        """Bind `module`'s parameters to pinned CPU master storage and a CPU AdamW optimizer."""
        cpu_params: list[nn.Parameter] = []
        for param in module.parameters():
            host_data = param.detach().to(device="cpu", dtype=torch.float32)
            if self.is_cuda:
                host_data = host_data.pin_memory()
            cpu_p = nn.Parameter(host_data, requires_grad=param.requires_grad)
            cpu_params.append(cpu_p)
            if self.is_cuda:
                # Release persistent GPU storage until prefetched.
                param.data = torch.empty(0, dtype=param.dtype, device=self.device)

        opt = torch.optim.AdamW(cpu_params, lr=lr, weight_decay=weight_decay)
        slot = OffloadedStateSlot(
            state_id=state_id,
            module=module,
            cpu_params=cpu_params,
            optimizer=opt,
        )
        self.slots[state_id] = slot
        return slot

    def prefetch_to_gpu_async(self, state_id: int) -> None:
        """Asynchronously copy pinned host weights for `state_id` onto the target GPU."""
        slot = self.slots[state_id]
        if slot.resident_on_gpu:
            return
        if not self.is_cuda:
            for gpu_p, cpu_p in zip(slot.module.parameters(), slot.cpu_params, strict=True):
                gpu_p.data = cpu_p.data.to(dtype=gpu_p.dtype, device=self.device)
            slot.resident_on_gpu = True
            return

        assert self.h2d_stream is not None
        with torch.cuda.stream(self.h2d_stream):
            for gpu_p, cpu_p in zip(slot.module.parameters(), slot.cpu_params, strict=True):
                gpu_buf = torch.empty(cpu_p.shape, dtype=gpu_p.dtype, device=self.device)
                gpu_buf.copy_(cpu_p.data.to(dtype=gpu_p.dtype), non_blocking=True)
                gpu_p.data = gpu_buf
            ev = torch.cuda.Event()
            ev.record(self.h2d_stream)
            slot.h2d_event = ev
        slot.resident_on_gpu = True

    def wait_gpu_ready(
        self,
        state_id: int,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Ensure `compute_stream` waits for `state_id`'s H2D weight prefetch to finish."""
        slot = self.slots[state_id]
        if not slot.resident_on_gpu:
            self.prefetch_to_gpu_async(state_id)
        if self.is_cuda and slot.h2d_event is not None:
            stream = compute_stream or torch.cuda.current_stream(self.device)
            stream.wait_event(slot.h2d_event)

    def offload_grads_and_release_gpu(
        self,
        state_id: int,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Copy GPU gradients for `state_id` back to CPU buffers and release GPU parameter buffers."""
        slot = self.slots[state_id]
        if not slot.resident_on_gpu:
            return

        if not self.is_cuda:
            for gpu_p, cpu_p in zip(slot.module.parameters(), slot.cpu_params, strict=True):
                if gpu_p.grad is not None:
                    g_fp32 = gpu_p.grad.detach().to(device="cpu", dtype=torch.float32)
                    if cpu_p.grad is None:
                        cpu_p.grad = g_fp32.clone()
                    else:
                        cpu_p.grad.add_(g_fp32)
                    gpu_p.grad = None
            slot.resident_on_gpu = False
            return

        assert self.d2h_stream is not None
        prod_stream = compute_stream or torch.cuda.current_stream(self.device)
        done_ev = torch.cuda.Event()
        done_ev.record(prod_stream)
        self.d2h_stream.wait_event(done_ev)
        with torch.cuda.stream(self.d2h_stream):
            for gpu_p, cpu_p in zip(slot.module.parameters(), slot.cpu_params, strict=True):
                if gpu_p.grad is not None:
                    g_host = torch.empty(
                        gpu_p.grad.shape,
                        dtype=gpu_p.grad.dtype,
                        device="cpu",
                        pin_memory=True,
                    )
                    g_host.copy_(gpu_p.grad, non_blocking=True)
                    gpu_p.grad = None
                    self.d2h_stream.synchronize()
                    g_fp32 = g_host.to(dtype=torch.float32)
                    if cpu_p.grad is None:
                        cpu_p.grad = g_fp32
                    else:
                        cpu_p.grad.add_(g_fp32)
                gpu_p.data = torch.empty(0, dtype=gpu_p.dtype, device=self.device)
            ev = torch.cuda.Event()
            ev.record(self.d2h_stream)
            slot.d2h_event = ev
        slot.resident_on_gpu = False

    def step_cpu_optimizers(self) -> None:
        """Run CPU optimizer steps for all registered offloaded states and clear CPU grads."""
        for slot in self.slots.values():
            if self.is_cuda and slot.d2h_event is not None:
                slot.d2h_event.synchronize()
            slot.optimizer.step()
            slot.optimizer.zero_grad(set_to_none=True)
