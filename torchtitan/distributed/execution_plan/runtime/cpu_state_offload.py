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

from dataclasses import dataclass, field
import math
import os

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    register_unified_pool_stream,
)


@dataclass(slots=True)
class OffloadedStateSlot:
    """Pinned host master parameters (full or `1/S` sharded), CPU grads, and stream events."""

    state_id: int
    module: nn.Module
    cpu_params: list[nn.Parameter]
    param_shapes: list[tuple[int, ...]]
    param_numels: list[int]
    shard_chunk_sizes: list[int]
    optimizer: torch.optim.Optimizer
    shard_group: dist.ProcessGroup | None = None
    shard_world: int = 1
    shard_rank: int = 0
    h2d_event: torch.cuda.Event | None = None
    d2h_event: torch.cuda.Event | None = None
    pending_d2h_grads: list[tuple[int, torch.Tensor, bool]] = field(default_factory=list)
    d2h_staging_buffers: dict[int, torch.Tensor] = field(default_factory=dict)
    cpu_grad_buffers: dict[int, torch.Tensor] = field(default_factory=dict)
    resident_on_gpu: bool = False


class CpuStateOffloadManager:
    """Manages async layer-wise CPU parameter/optimizer offload with optional `dp_shard` sharding."""

    def __init__(self, *, device: torch.device) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.h2d_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        self.d2h_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        if self.is_cuda:
            register_unified_pool_stream(device, self.h2d_stream)
            register_unified_pool_stream(device, self.d2h_stream)
        self.slots: dict[int, OffloadedStateSlot] = {}
        self._pinned_bytes: int = 0
        self._pin_budget_bytes: int = self._compute_pin_budget_bytes()

    def _compute_pin_budget_bytes(self) -> int:
        if not self.is_cuda:
            return 0
        try:
            page_sz = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            total_host = page_sz * phys_pages
        except (AttributeError, ValueError, OSError):
            total_host = 64 * (1 << 30)
        local_ws = max(
            1,
            int(os.environ.get("LOCAL_WORLD_SIZE", str(max(1, torch.cuda.device_count())))),
        )
        return min(64 * (1 << 30), max(256 * (1 << 20), total_host // (4 * local_ws)))

    def _can_pin(self, nbytes: int) -> bool:
        return self.is_cuda and nbytes > 0 and (self._pinned_bytes + nbytes <= self._pin_budget_bytes)

    def _maybe_pin(self, tensor: torch.Tensor) -> torch.Tensor:
        nbytes = int(tensor.nbytes)
        if self._can_pin(nbytes):
            pinned = tensor.pin_memory()
            self._pinned_bytes += nbytes
            return pinned
        return tensor

    def _make_slot_optimizer(
        self,
        cpu_params: list[nn.Parameter],
        *,
        optimizer_kind: str,
        lr: float,
        weight_decay: float,
    ) -> torch.optim.Optimizer:
        can_fuse = all(
            p.dtype in (torch.float32, torch.bfloat16, torch.float16) for p in cpu_params
        )
        kind = optimizer_kind.lower()
        if kind == "adamw":
            return torch.optim.AdamW(
                cpu_params, lr=lr, weight_decay=weight_decay, fused=can_fuse
            )
        if kind == "adam":
            return torch.optim.Adam(
                cpu_params, lr=lr, weight_decay=weight_decay, fused=can_fuse
            )
        return torch.optim.SGD(cpu_params, lr=lr, weight_decay=weight_decay)

    def register_state(
        self,
        state_id: int,
        module: nn.Module,
        *,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        shard_group: dist.ProcessGroup | None = None,
        optimizer_kind: str = "SGD",
    ) -> OffloadedStateSlot:
        """Bind `module`'s parameters to host CPU storage (optionally sharded across `shard_group`)."""
        shard_world = (
            dist.get_world_size(group=shard_group)
            if (shard_group is not None and dist.is_initialized())
            else 1
        )
        shard_rank = (
            dist.get_rank(group=shard_group)
            if (shard_group is not None and dist.is_initialized())
            else 0
        )
        eff_group = shard_group if shard_world > 1 else None

        cpu_params: list[nn.Parameter] = []
        param_shapes: list[tuple[int, ...]] = []
        param_numels: list[int] = []
        shard_chunk_sizes: list[int] = []

        for param in module.parameters():
            shape = tuple(param.shape)
            numel = int(param.numel())
            param_shapes.append(shape)
            param_numels.append(numel)
            if shard_world > 1:
                chunk = max(1, math.ceil(numel / shard_world))
                shard_chunk_sizes.append(chunk)
                flat = param.detach().to(device="cpu", dtype=param.dtype).reshape(-1)
                start = shard_rank * chunk
                end = min(start + chunk, numel)
                host_data = torch.zeros(chunk, dtype=param.dtype, device="cpu")
                if start < end:
                    host_data[: end - start].copy_(flat[start:end])
                del flat
            else:
                shard_chunk_sizes.append(numel)
                host_data = param.detach().to(device="cpu", dtype=param.dtype).clone()
            host_data = self._maybe_pin(host_data)
            cpu_p = nn.Parameter(host_data, requires_grad=param.requires_grad)
            cpu_params.append(cpu_p)
            if self.is_cuda:
                # Release persistent GPU storage until prefetched.
                param.data = torch.empty(0, dtype=param.dtype, device=self.device)

        if self.is_cuda:
            for buf in module.buffers():
                if buf.device != self.device:
                    buf.data = buf.data.to(device=self.device)

        opt = self._make_slot_optimizer(
            cpu_params,
            optimizer_kind=optimizer_kind,
            lr=lr,
            weight_decay=weight_decay,
        )

        slot = OffloadedStateSlot(
            state_id=state_id,
            module=module,
            cpu_params=cpu_params,
            param_shapes=param_shapes,
            param_numels=param_numels,
            shard_chunk_sizes=shard_chunk_sizes,
            optimizer=opt,
            shard_group=eff_group,
            shard_world=shard_world,
            shard_rank=shard_rank,
        )
        self.slots[state_id] = slot
        return slot

    def _flush_pending_d2h(self, slot: OffloadedStateSlot) -> None:
        if not slot.pending_d2h_grads:
            return
        if self.is_cuda and slot.d2h_event is not None:
            slot.d2h_event.synchronize()
            slot.d2h_event = None
        for idx, g_host, direct_into_grad in slot.pending_d2h_grads:
            cpu_p = slot.cpu_params[idx]
            if direct_into_grad:
                cpu_p.grad = g_host
                continue
            g_typed = g_host if g_host.dtype == cpu_p.dtype else g_host.to(dtype=cpu_p.dtype)
            if cpu_p.grad is None:
                grad_buf = slot.cpu_grad_buffers.get(idx)
                if grad_buf is None or grad_buf.shape != cpu_p.shape or grad_buf.dtype != cpu_p.dtype:
                    grad_buf = torch.empty_like(cpu_p.data)
                    slot.cpu_grad_buffers[idx] = grad_buf
                grad_buf.copy_(g_typed)
                cpu_p.grad = grad_buf
            else:
                cpu_p.grad.add_(g_typed)
        slot.pending_d2h_grads.clear()

    def _all_gather_shard(
        self,
        slot: OffloadedStateSlot,
        local_shard: torch.Tensor,
        numel: int,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        assert slot.shard_group is not None
        if self.is_cuda:
            full_padded = torch.empty(
                slot.shard_world * local_shard.numel(),
                dtype=local_shard.dtype,
                device=self.device,
            )
            dist.all_gather_into_tensor(full_padded, local_shard, group=slot.shard_group)
        else:
            gathered = [torch.empty_like(local_shard) for _ in range(slot.shard_world)]
            dist.all_gather(gathered, local_shard.contiguous(), group=slot.shard_group)
            full_padded = torch.cat(gathered, dim=0)
        return full_padded[:numel].view(shape).contiguous()

    def _reduce_scatter_grad(
        self,
        slot: OffloadedStateSlot,
        grad: torch.Tensor,
        chunk: int,
    ) -> torch.Tensor:
        assert slot.shard_group is not None
        total = slot.shard_world * chunk
        flat = grad.reshape(-1)
        if flat.numel() < total:
            padded = torch.zeros(total, dtype=grad.dtype, device=grad.device)
            padded[: flat.numel()].copy_(flat)
        else:
            padded = flat.contiguous()
        if self.is_cuda:
            shard_out = torch.empty(chunk, dtype=grad.dtype, device=grad.device)
            dist.reduce_scatter_tensor(
                shard_out,
                padded,
                op=dist.ReduceOp.AVG,
                group=slot.shard_group,
            )
            return shard_out
        dist.all_reduce(padded, op=dist.ReduceOp.AVG, group=slot.shard_group)
        start = slot.shard_rank * chunk
        return padded[start : start + chunk].clone()

    def prefetch_to_gpu_async(self, state_id: int) -> None:
        """Asynchronously copy pinned host weights (or `1/S` shards + AllGather) onto `self.device`."""
        slot = self.slots[state_id]
        if slot.resident_on_gpu:
            return
        params = list(slot.module.parameters())
        if not self.is_cuda:
            for gpu_p, cpu_p, shape, numel in zip(
                params, slot.cpu_params, slot.param_shapes, slot.param_numels, strict=True
            ):
                if slot.shard_group is not None:
                    local = cpu_p.data.to(dtype=gpu_p.dtype, device=self.device)
                    gpu_p.data = self._all_gather_shard(slot, local, numel, shape)
                else:
                    gpu_p.data = cpu_p.data.to(dtype=gpu_p.dtype, device=self.device)
            slot.resident_on_gpu = True
            return

        assert self.h2d_stream is not None
        with torch.cuda.stream(self.h2d_stream):
            for gpu_p, cpu_p, shape, numel in zip(
                params, slot.cpu_params, slot.param_shapes, slot.param_numels, strict=True
            ):
                gpu_buf = torch.empty(cpu_p.shape, dtype=gpu_p.dtype, device=self.device)
                gpu_buf.copy_(cpu_p.data.to(dtype=gpu_p.dtype), non_blocking=True)
                if slot.shard_group is not None:
                    gpu_p.data = self._all_gather_shard(slot, gpu_buf, numel, shape)
                else:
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

    def release_gpu_weights(
        self,
        state_id: int,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Release transient GPU weight buffers asynchronously without blocking host CPU."""
        slot = self.slots[state_id]
        if not slot.resident_on_gpu:
            return
        if self.is_cuda:
            stream = compute_stream or torch.cuda.current_stream(self.device)
            for gpu_p in slot.module.parameters():
                if gpu_p.data.numel() > 0:
                    gpu_p.data.record_stream(stream)
                gpu_p.data = torch.empty(0, dtype=gpu_p.dtype, device=self.device)
        slot.resident_on_gpu = False

    def offload_grads_and_release_gpu(
        self,
        state_id: int,
        compute_stream: torch.cuda.Stream | None = None,
        *,
        step_layer_now: bool = False,
    ) -> None:
        """Asynchronously ReduceScatter (if sharded) and D2H-offload GPU gradients to CPU."""
        slot = self.slots[state_id]
        if not slot.resident_on_gpu:
            return

        params = list(slot.module.parameters())
        if not self.is_cuda:
            for idx, (gpu_p, cpu_p, chunk) in enumerate(
                zip(params, slot.cpu_params, slot.shard_chunk_sizes, strict=True)
            ):
                if gpu_p.grad is not None:
                    grad_src = (
                        self._reduce_scatter_grad(slot, gpu_p.grad.detach(), chunk)
                        if slot.shard_group is not None
                        else gpu_p.grad.detach()
                    )
                    g_cpu = grad_src.to(device="cpu", dtype=cpu_p.dtype)
                    if cpu_p.grad is None:
                        cpu_p.grad = g_cpu.clone()
                    else:
                        cpu_p.grad.add_(g_cpu)
                    gpu_p.grad = None
            if step_layer_now:
                slot.optimizer.step()
                slot.optimizer.zero_grad(set_to_none=True)
            slot.resident_on_gpu = False
            return

        assert self.d2h_stream is not None
        # Ensure any previous microbatch's D2H copy into this slot's reusable staging
        # buffers has completed before reusing those pre-faulted pinned host buffers.
        self._flush_pending_d2h(slot)
        prod_stream = compute_stream or torch.cuda.current_stream(self.device)
        done_ev = torch.cuda.Event()
        done_ev.record(prod_stream)
        self.d2h_stream.wait_event(done_ev)

        with torch.cuda.stream(self.d2h_stream):
            for idx, (gpu_p, cpu_p, chunk) in enumerate(
                zip(params, slot.cpu_params, slot.shard_chunk_sizes, strict=True)
            ):
                if gpu_p.grad is not None:
                    g_dev = (
                        self._reduce_scatter_grad(slot, gpu_p.grad, chunk)
                        if slot.shard_group is not None
                        else gpu_p.grad
                    )
                    direct_into_grad = cpu_p.grad is None and g_dev.dtype == cpu_p.dtype
                    buf_map = slot.cpu_grad_buffers if direct_into_grad else slot.d2h_staging_buffers
                    g_host = buf_map.get(idx)
                    if (
                        g_host is None
                        or g_host.shape != g_dev.shape
                        or g_host.dtype != g_dev.dtype
                    ):
                        nbytes = int(g_dev.numel()) * int(g_dev.element_size())
                        use_pin = self._can_pin(nbytes)
                        g_host = torch.empty(
                            g_dev.shape,
                            dtype=g_dev.dtype,
                            device="cpu",
                            pin_memory=use_pin,
                        )
                        if use_pin:
                            self._pinned_bytes += nbytes
                        buf_map[idx] = g_host
                    g_host.copy_(g_dev, non_blocking=g_host.is_pinned())
                    g_dev.record_stream(self.d2h_stream)
                    gpu_p.grad.record_stream(self.d2h_stream)
                    gpu_p.grad = None
                    slot.pending_d2h_grads.append((idx, g_host, direct_into_grad))
                if gpu_p.data.numel() > 0:
                    gpu_p.data.record_stream(prod_stream)
                gpu_p.data = torch.empty(0, dtype=gpu_p.dtype, device=self.device)
            ev = torch.cuda.Event()
            ev.record(self.d2h_stream)
            slot.d2h_event = ev

        if step_layer_now:
            self._flush_pending_d2h(slot)
            slot.optimizer.step()
            slot.optimizer.zero_grad(set_to_none=True)
        slot.resident_on_gpu = False

    def configure_optimizers(
        self,
        *,
        optimizer_kind: str | None = None,
        lr: float | None = None,
        weight_decay: float | None = None,
    ) -> None:
        """Synchronize user optimizer kind and hyperparameters onto all CPU offload slots."""
        for slot in self.slots.values():
            cur_kind = type(slot.optimizer).__name__
            if optimizer_kind is not None and cur_kind.lower() != optimizer_kind.lower():
                cur_lr = float(lr if lr is not None else slot.optimizer.param_groups[0].get("lr", 1e-4))
                cur_wd = float(
                    weight_decay
                    if weight_decay is not None
                    else slot.optimizer.param_groups[0].get("weight_decay", 0.0)
                )
                slot.optimizer = self._make_slot_optimizer(
                    slot.cpu_params,
                    optimizer_kind=optimizer_kind,
                    lr=cur_lr,
                    weight_decay=cur_wd,
                )
                continue
            for group in slot.optimizer.param_groups:
                if lr is not None and "lr" in group:
                    group["lr"] = float(lr)
                if weight_decay is not None and "weight_decay" in group:
                    group["weight_decay"] = float(weight_decay)

    def _cpu_opt_num_threads(self) -> int:
        local_ws = max(
            1,
            int(
                os.environ.get(
                    "LOCAL_WORLD_SIZE",
                    str(torch.cuda.device_count() if self.is_cuda else 1),
                )
            ),
        )
        return max(1, min(16, (os.cpu_count() or 8) // local_ws))

    def step_cpu_optimizers(self) -> None:
        """Flush staged D2H gradients and run multi-threaded CPU optimizer steps."""
        prev_threads = torch.get_num_threads()
        target_threads = self._cpu_opt_num_threads()
        if target_threads > prev_threads:
            torch.set_num_threads(target_threads)
        try:
            for slot in self.slots.values():
                self._flush_pending_d2h(slot)
                if any(p.grad is not None for p in slot.cpu_params):
                    slot.optimizer.step()
                    slot.optimizer.zero_grad(set_to_none=True)
        finally:
            if target_threads > prev_threads:
                torch.set_num_threads(prev_threads)
