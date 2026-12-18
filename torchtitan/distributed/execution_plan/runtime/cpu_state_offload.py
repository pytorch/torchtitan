# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Asynchronous flat-buffer layer-wise CPU parameter and optimizer state offload manager.

Purpose and Design Rationale
----------------------------
Realizes ``StateResidency.cpu_offload = True`` cleanly without blocking GPU compute or
suffering per-parameter PCIe/NCCL launch storms on many-expert MoE architectures:
all parameters of a ``StateId`` sharing the same dtype are coalesced into a single flat
pinned host tensor (either full or ``1/S`` sharded across ``dp_shard``). Prefetching
issues one non-blocking H2D DMA + one flat ``AllGather`` per dtype bucket and binds GPU
parameters as zero-copy views; backward packs gradients via ``torch._foreach_copy_``,
issues one flat ``ReduceScatter`` + one pinned D2H DMA on a dedicated D2H stream, and
hands gradient accumulation and multi-threaded fused CPU AdamW/SGD to a background host
worker thread so CPU optimizer updates overlap subsequent GPU backward passes.

Academic Background and Formal Definitions
------------------------------------------
- **ZeRO-Offload / Flat-Buffer Layer-Wise State Streaming**: Reduces persistent GPU HBM
  footprint of model states ``(theta, g, m, v)`` from ``O(L)`` to ``O(1)`` active layers
  while collapsing ``O(E)`` per-expert DMA/collective launches per layer into ``O(1)``
  flat-buffer transfers.

Public API Overview
-------------------
- ``FlatDtypeBucket``: Contiguous pinned CPU master shard, reusable pinned D2H buffers,
  and zero-copy parameter view layout for one dtype within a ``StateId``.
- ``OffloadedStateSlot``: Flat dtype buckets, optimizer handle, and stream/worker events
  for one ``StateId``.
- ``CpuStateOffloadManager``: Coordinates async flat H2D weight prefetch, GPU parameter
  view binding, async flat D2H gradient offload, and overlapped background CPU stepping.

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
- Rajbhandari et al., "ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep
  Learning," SC 2021.
"""

from dataclasses import dataclass, field
import math
import os
import queue
import threading

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    register_unified_pool_stream,
)
from torchtitan.distributed.execution_plan.topology_discovery import (
    detect_host_dram_bytes,
)


@dataclass(slots=True)
class FlatDtypeBucket:
    """Coalesced 1D pinned CPU shard (full or `1/S`) for all parameters of one dtype."""

    dtype: torch.dtype
    param_indices: list[int]
    param_offsets: list[int]
    param_numels: list[int]
    param_shapes: list[tuple[int, ...]]
    total_numel: int
    shard_numel: int
    padded_total: int
    cpu_shard: nn.Parameter
    cpu_grad_buf: torch.Tensor | None = None
    active_gpu_full: torch.Tensor | None = None


@dataclass(slots=True)
class OffloadedStateSlot:
    """Flat-bucket pinned host master parameters, CPU grad buffers, and async events."""

    state_id: int
    module: nn.Module
    buckets: list[FlatDtypeBucket]
    optimizer: torch.optim.Optimizer | None
    shard_group: dist.ProcessGroup | None = None
    shard_world: int = 1
    shard_rank: int = 0
    h2d_event: torch.cuda.Event | None = None
    d2h_event: torch.cuda.Event | None = None
    # `(bucket_idx, grad_view, backing_host_buf, direct_into_grad)`
    pending_d2h_grads: list[tuple[int, torch.Tensor, torch.Tensor, bool]] = field(
        default_factory=list
    )
    host_done: threading.Event = field(default_factory=threading.Event)
    resident_on_gpu: bool = False

    def __post_init__(self) -> None:
        self.host_done.set()

    @property
    def cpu_params(self) -> list[nn.Parameter]:
        """Flat pinned CPU master shard parameters (one per dtype bucket)."""
        return [b.cpu_shard for b in self.buckets]

    def export_state_dict(self, prefix: str, param_names: list[str]) -> dict[str, torch.Tensor]:
        """Export logical parameter tensors (unsharded) or local flat shards (sharded)."""
        out: dict[str, torch.Tensor] = {}
        if self.shard_world == 1:
            for bucket in self.buckets:
                flat = bucket.cpu_shard.detach()
                for idx, off, numel, shape in zip(
                    bucket.param_indices,
                    bucket.param_offsets,
                    bucket.param_numels,
                    bucket.param_shapes,
                    strict=True,
                ):
                    out[f"{prefix}.{param_names[idx]}"] = flat[off : off + numel].view(shape)
        else:
            for b_idx, bucket in enumerate(self.buckets):
                out[f"{prefix}.__cpu_shard_{b_idx}"] = bucket.cpu_shard.detach()
        return out

    def load_state_dict(
        self,
        prefix: str,
        param_names: list[str],
        state_dict: dict[str, torch.Tensor],
    ) -> None:
        """Restore logical parameter tensors or flat shards into this slot's pinned buffers."""
        with torch.no_grad():
            for b_idx, bucket in enumerate(self.buckets):
                shard_key = f"{prefix}.__cpu_shard_{b_idx}"
                if shard_key in state_dict:
                    bucket.cpu_shard.copy_(
                        state_dict[shard_key].to(device="cpu", dtype=bucket.dtype)
                    )
                    continue
                shard_start = self.shard_rank * bucket.shard_numel
                shard_end = shard_start + bucket.shard_numel
                for idx, off, numel in zip(
                    bucket.param_indices,
                    bucket.param_offsets,
                    bucket.param_numels,
                    strict=True,
                ):
                    key = f"{prefix}.{param_names[idx]}"
                    if key not in state_dict:
                        continue
                    lo = max(off, shard_start)
                    hi = min(off + numel, shard_end)
                    if lo < hi:
                        src_flat = (
                            state_dict[key]
                            .detach()
                            .to(device="cpu", dtype=bucket.dtype)
                            .reshape(-1)
                        )
                        bucket.cpu_shard.data[lo - shard_start : hi - shard_start].copy_(
                            src_flat[lo - off : hi - off]
                        )


class CpuStateOffloadManager:
    """Manages async flat-buffer CPU parameter/optimizer offload with optional `dp_shard` sharding."""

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
        # Reserve dedicated pinned headroom for O(1) H2D/D2H DMA staging arenas so large
        # 300B-700B offloaded models that fill the parameter-pin budget never starve DMA
        # staging into synchronous pageable copies.
        self._staging_pin_reserve_bytes: int = min(
            8 * (1 << 30), self._pin_budget_bytes // 4
        )
        self._param_pin_budget_bytes: int = max(
            0, self._pin_budget_bytes - self._staging_pin_reserve_bytes
        )
        # Reusable double-buffered GPU and Host staging arenas per dtype so repeated
        # `O(1 GiB)` offload transfers never churn GPU HBM or bloat host DRAM to `O(L)`.
        self._gpu_buf_pool: dict[torch.dtype, list[tuple[torch.Tensor, torch.cuda.Event | None]]] = {}
        self._host_buf_pool: dict[torch.dtype, list[torch.Tensor]] = {}
        self._h2d_stage_pool: dict[
            torch.dtype, list[tuple[torch.Tensor, torch.cuda.Event | None]]
        ] = {}
        self._host_buf_lock = threading.Lock()
        self._worker_queue: queue.Queue[tuple[OffloadedStateSlot, bool] | None] = queue.Queue()
        self._worker_error: BaseException | None = None
        self._worker_thread: threading.Thread | None = None
        if self.is_cuda:
            self._worker_thread = threading.Thread(
                target=self._host_worker_loop,
                name="ep-cpu-offload-opt",
                daemon=True,
            )
            self._worker_thread.start()

    def _host_worker_loop(self) -> None:
        """Background worker that overlaps D2H grad accumulation & CPU AdamW with GPU backward."""
        if self.is_cuda:
            torch.cuda.set_device(self.device)
        target_threads = self._cpu_opt_num_threads()
        if target_threads > torch.get_num_threads():
            torch.set_num_threads(target_threads)
        while True:
            item = self._worker_queue.get()
            if item is None:
                self._worker_queue.task_done()
                return
            slot, step_layer_now = item
            try:
                self._flush_pending_d2h(slot)
                if (
                    step_layer_now
                    and slot.optimizer is not None
                    and any(b.cpu_shard.grad is not None for b in slot.buckets)
                ):
                    slot.optimizer.step()
                    slot.optimizer.zero_grad(set_to_none=True)
                    self._release_slot_grad_bufs(slot)
            except BaseException as exc:  # noqa: BLE001
                self._worker_error = exc
            finally:
                slot.host_done.set()
                self._worker_queue.task_done()

    def _check_worker_error(self) -> None:
        if self._worker_error is not None:
            exc = self._worker_error
            self._worker_error = None
            raise exc

    def wait_slot_host_done(self, state_id: int) -> None:
        """Block until any in-flight background D2H flush/optimizer step for `state_id` finishes."""
        slot = self.slots[state_id]
        slot.host_done.wait()
        self._check_worker_error()

    def wait_all_host_done(self) -> None:
        """Drain all queued background D2H flush and CPU optimizer tasks."""
        if self._worker_thread is not None:
            self._worker_queue.join()
        self._check_worker_error()

    def _acquire_gpu_buf(
        self,
        dtype: torch.dtype,
        numel: int,
        stream: torch.cuda.Stream,
    ) -> torch.Tensor:
        """Acquire a reusable 1D GPU buffer of at least `numel` elements for `stream`."""
        pool = self._gpu_buf_pool.get(dtype)
        if pool:
            best_idx = -1
            best_cap = 0
            for i, (buf, _ev) in enumerate(pool):
                cap = int(buf.numel())
                if cap >= numel and (best_idx < 0 or cap < best_cap):
                    best_idx = i
                    best_cap = cap
            if best_idx >= 0:
                buf, ev = pool.pop(best_idx)
                if ev is not None:
                    stream.wait_event(ev)
                return buf
        return torch.empty(numel, dtype=dtype, device=self.device)

    def _release_gpu_buf(
        self,
        buf: torch.Tensor,
        stream: torch.cuda.Stream,
    ) -> None:
        """Return a transient GPU weight buffer to the dtype double-buffer arena."""
        pool = self._gpu_buf_pool.setdefault(buf.dtype, [])
        ev = torch.cuda.Event()
        ev.record(stream)
        if len(pool) < 4:
            pool.append((buf, ev))
            return
        smallest_idx = min(range(len(pool)), key=lambda i: int(pool[i][0].numel()))
        if int(buf.numel()) > int(pool[smallest_idx][0].numel()):
            pool[smallest_idx] = (buf, ev)
            return
        buf.record_stream(stream)

    def _acquire_host_buf(self, dtype: torch.dtype, numel: int) -> torch.Tensor:
        """Acquire a reusable 1D host staging buffer of at least `numel` elements."""
        with self._host_buf_lock:
            pool = self._host_buf_pool.get(dtype)
            if pool:
                best_idx = -1
                best_cap = 0
                for i, buf in enumerate(pool):
                    cap = int(buf.numel())
                    if cap >= numel and (best_idx < 0 or cap < best_cap):
                        best_idx = i
                        best_cap = cap
                if best_idx >= 0:
                    return pool.pop(best_idx)
            elem_bytes = int(torch.empty(0, dtype=dtype).element_size())
            nbytes = int(numel) * elem_bytes
            use_pin = self._can_pin(nbytes)
            if use_pin:
                self._pinned_bytes += nbytes
        return torch.empty(numel, dtype=dtype, device="cpu", pin_memory=use_pin)

    def _release_host_buf(self, buf: torch.Tensor) -> None:
        """Return a transient host D2H staging/gradient buffer to the O(1) host arena."""
        with self._host_buf_lock:
            if self.is_cuda and not buf.is_pinned():
                return
            pool = self._host_buf_pool.setdefault(buf.dtype, [])
            if len(pool) < 4:
                pool.append(buf)
                return
            # Retain the largest buffers so heterogeneous models (small dense/embed + large MoE)
            # converge to 100% arena reuse with zero repeated `cudaHostAlloc` thrashing.
            smallest_idx = min(range(len(pool)), key=lambda i: int(pool[i].numel()))
            if int(buf.numel()) > int(pool[smallest_idx].numel()):
                evicted = pool[smallest_idx]
                pool[smallest_idx] = buf
                if evicted.is_pinned():
                    self._pinned_bytes = max(0, self._pinned_bytes - int(evicted.nbytes))
                return
            if buf.is_pinned():
                self._pinned_bytes = max(0, self._pinned_bytes - int(buf.nbytes))

    def _acquire_h2d_stage_buf(self, dtype: torch.dtype, numel: int) -> torch.Tensor:
        """Acquire a reusable event-gated pinned host staging buffer for async H2D DMA."""
        reused: tuple[torch.Tensor, torch.cuda.Event | None] | None = None
        with self._host_buf_lock:
            pool = self._h2d_stage_pool.get(dtype)
            if pool:
                best_idx = -1
                best_cap = 0
                for i, (buf, _ev) in enumerate(pool):
                    cap = int(buf.numel())
                    if cap >= numel and (best_idx < 0 or cap < best_cap):
                        best_idx = i
                        best_cap = cap
                if best_idx >= 0:
                    reused = pool.pop(best_idx)
            if reused is None:
                elem_bytes = int(torch.empty(0, dtype=dtype).element_size())
                nbytes = int(numel) * elem_bytes
                use_pin = self._can_pin(nbytes)
                if use_pin:
                    self._pinned_bytes += nbytes
        if reused is not None:
            buf, ev = reused
            if ev is not None:
                ev.synchronize()
            return buf
        return torch.empty(numel, dtype=dtype, device="cpu", pin_memory=use_pin)

    def _release_h2d_stage_buf(
        self,
        buf: torch.Tensor,
        stream: torch.cuda.Stream,
    ) -> None:
        """Return an H2D pinned host staging buffer once `stream` finishes reading it."""
        ev = torch.cuda.Event()
        ev.record(stream)
        evicted: tuple[torch.Tensor, torch.cuda.Event | None] | None = None
        with self._host_buf_lock:
            pool = self._h2d_stage_pool.setdefault(buf.dtype, [])
            if len(pool) < 4:
                pool.append((buf, ev))
                return
            smallest_idx = min(range(len(pool)), key=lambda i: int(pool[i][0].numel()))
            if int(buf.numel()) > int(pool[smallest_idx][0].numel()):
                evicted = pool[smallest_idx]
                pool[smallest_idx] = (buf, ev)
        if evicted is not None:
            ev_buf, ev_ev = evicted
            if ev_ev is not None:
                ev_ev.synchronize()
            if ev_buf.is_pinned():
                with self._host_buf_lock:
                    self._pinned_bytes = max(0, self._pinned_bytes - int(ev_buf.nbytes))
            return
        ev.synchronize()
        if buf.is_pinned():
            with self._host_buf_lock:
                self._pinned_bytes = max(0, self._pinned_bytes - int(buf.nbytes))

    def _release_slot_grad_bufs(self, slot: OffloadedStateSlot) -> None:
        """Recycle per-bucket host gradient buffers back to the O(1) host arena after step."""
        for bucket in slot.buckets:
            if bucket.cpu_grad_buf is not None:
                buf = bucket.cpu_grad_buf
                bucket.cpu_grad_buf = None
                if not self.is_cuda or buf.is_pinned():
                    self._release_host_buf(buf)

    def close(self) -> None:
        """Cleanly terminate the background CPU optimizer worker thread and free staging pools."""
        if self._worker_thread is not None:
            self._worker_queue.join()
            self._worker_queue.put(None)
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None
        self._gpu_buf_pool.clear()
        with self._host_buf_lock:
            self._host_buf_pool.clear()
            self._h2d_stage_pool.clear()

    def _compute_pin_budget_bytes(self) -> int:
        if not self.is_cuda:
            return 0
        total_host = detect_host_dram_bytes()
        local_ws = max(
            1,
            int(os.environ.get("LOCAL_WORLD_SIZE", str(max(1, torch.cuda.device_count())))),
        )
        return min(64 * (1 << 30), max(256 * (1 << 20), total_host // (3 * local_ws)))

    def _can_pin(self, nbytes: int) -> bool:
        return self.is_cuda and nbytes > 0 and (self._pinned_bytes + nbytes <= self._pin_budget_bytes)

    def _can_pin_param(self, nbytes: int) -> bool:
        return (
            self.is_cuda
            and nbytes > 0
            and (self._pinned_bytes + nbytes <= self._param_pin_budget_bytes)
        )

    def _maybe_pin(self, tensor: torch.Tensor) -> torch.Tensor:
        nbytes = int(tensor.nbytes)
        if self._can_pin_param(nbytes):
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
    ) -> torch.optim.Optimizer | None:
        if not cpu_params:
            return None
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
        seed: int = 42,
    ) -> OffloadedStateSlot:
        """Coalesce `module`'s parameters by dtype into flat pinned CPU shards.

        Supports `meta` modules directly: initializes only each rank's local `1 / S` shard
        without ever materializing unsharded full-model tensors in host RAM.
        """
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

        named_params = list(module.named_parameters())
        params = [p for _, p in named_params]
        param_names = [n for n, _ in named_params]
        param_owners: list[tuple[nn.Module, str]] = []
        for pname in param_names:
            if "." in pname:
                sub_path, attr = pname.rsplit(".", 1)
                param_owners.append((module.get_submodule(sub_path), attr))
            else:
                param_owners.append((module, pname))
        grouped: dict[torch.dtype, list[tuple[int, nn.Parameter]]] = {}
        for idx, param in enumerate(params):
            grouped.setdefault(param.dtype, []).append((idx, param))

        buckets: list[FlatDtypeBucket] = []
        for b_idx, (dtype, entries) in enumerate(grouped.items()):
            elem_bytes = max(1, int(entries[0][1].element_size()))
            # 128-byte alignment satisfies cuBLAS / CUTLASS / Hopper TMA Tensor Core requirements
            # even when a layer mixes odd-sized scalars/mHC weights with 2D/3D GEMM tensors.
            align_elems = max(1, 128 // elem_bytes)
            param_indices: list[int] = []
            param_offsets: list[int] = []
            param_numels: list[int] = []
            param_shapes: list[tuple[int, ...]] = []
            running_off = 0
            any_requires_grad = False
            any_meta = False
            for idx, p in entries:
                numel = int(p.numel())
                param_indices.append(idx)
                param_offsets.append(running_off)
                param_numels.append(numel)
                param_shapes.append(tuple(p.shape))
                running_off += ((numel + align_elems - 1) // align_elems) * align_elems
                any_requires_grad = any_requires_grad or bool(p.requires_grad)
                any_meta = any_meta or bool(p.is_meta)

            total_numel = running_off
            raw_shard = max(1, math.ceil(total_numel / shard_world)) if total_numel > 0 else 0
            shard_numel = (
                ((raw_shard + align_elems - 1) // align_elems) * align_elems
                if raw_shard > 0
                else 0
            )
            padded_total = shard_numel * shard_world
            shard_start = shard_rank * shard_numel
            shard_end = shard_start + shard_numel

            host_shard = torch.zeros(shard_numel, dtype=dtype, device="cpu")
            if any_meta and shard_numel > 0 and dtype.is_floating_point:
                # Fast shard-only initialization (GPU RNG + D2H when on CUDA, else multi-threaded CPU)
                # so 100B-700B offloaded models initialize in milliseconds with 1/S peak host RAM.
                init_seed = int(seed) + 10007 * int(b_idx) + 97 * int(shard_rank)
                if self.is_cuda:
                    gen = torch.Generator(device=self.device).manual_seed(init_seed)
                    tmp = torch.empty(shard_numel, dtype=dtype, device=self.device)
                    tmp.normal_(0.0, 0.02, generator=gen)
                    host_shard.copy_(tmp)
                    del tmp
                else:
                    gen = torch.Generator(device="cpu").manual_seed(init_seed)
                    host_shard.normal_(0.0, 0.02, generator=gen)

            for (idx, p), off, numel in zip(entries, param_offsets, param_numels, strict=True):
                lo = max(off, shard_start)
                hi = min(off + numel, shard_end)
                if lo < hi:
                    if p.is_meta:
                        pname = param_names[idx].lower()
                        if p.ndim == 1 and dtype.is_floating_point:
                            if "bias" in pname:
                                host_shard[lo - shard_start : hi - shard_start].zero_()
                            elif "norm" in pname or "scale" in pname or "weight" in pname:
                                host_shard[lo - shard_start : hi - shard_start].fill_(1.0)
                    else:
                        flat_p = p.detach().to(device="cpu", dtype=dtype).reshape(-1)
                        host_shard[lo - shard_start : hi - shard_start].copy_(
                            flat_p[lo - off : hi - off]
                        )
                        del flat_p
                target_dev = self.device if self.is_cuda else torch.device("cpu")
                if p.is_meta:
                    # Meta parameters cannot accept `.data = real_tensor`; replace the Parameter
                    # on its owning submodule with an empty 0-element shell on `target_dev`.
                    owner_sub, owner_attr = param_owners[idx]
                    shell = nn.Parameter(
                        torch.empty(0, dtype=p.dtype, device=target_dev),
                        requires_grad=p.requires_grad,
                    )
                    owner_sub._parameters[owner_attr] = shell
                    params[idx] = shell
                elif self.is_cuda:
                    # Release persistent GPU storage until prefetched.
                    p.data = torch.empty(0, dtype=p.dtype, device=self.device)

            host_shard = self._maybe_pin(host_shard)
            cpu_shard_param = nn.Parameter(host_shard, requires_grad=any_requires_grad)
            buckets.append(
                FlatDtypeBucket(
                    dtype=dtype,
                    param_indices=param_indices,
                    param_offsets=param_offsets,
                    param_numels=param_numels,
                    param_shapes=param_shapes,
                    total_numel=total_numel,
                    shard_numel=shard_numel,
                    padded_total=padded_total,
                    cpu_shard=cpu_shard_param,
                )
            )

        for sub in module.modules():
            for b_name, buf in list(sub._buffers.items()):
                if buf is None:
                    continue
                if buf.is_meta:
                    filled = torch.zeros(buf.shape, dtype=buf.dtype, device=self.device)
                    if "inv_freq" in b_name and buf.ndim == 1 and buf.numel() > 0:
                        dim = max(2, buf.numel() * 2)
                        inv = 1.0 / (
                            10000.0
                            ** (
                                torch.arange(0, dim, 2, dtype=torch.float32, device=self.device)
                                / dim
                            )
                        )
                        filled.copy_(inv[: buf.numel()].to(dtype=buf.dtype))
                    elif "scalar" in b_name and buf.dtype.is_floating_point:
                        filled.fill_(1.0)
                    sub._buffers[b_name] = filled
                elif self.is_cuda and buf.device != self.device:
                    buf.data = buf.data.to(device=self.device)

        opt = self._make_slot_optimizer(
            [b.cpu_shard for b in buckets],
            optimizer_kind=optimizer_kind,
            lr=lr,
            weight_decay=weight_decay,
        )

        slot = OffloadedStateSlot(
            state_id=state_id,
            module=module,
            buckets=buckets,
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
        for b_idx, g_host, raw_host, direct_into_grad in slot.pending_d2h_grads:
            bucket = slot.buckets[b_idx]
            cpu_p = bucket.cpu_shard
            if direct_into_grad:
                bucket.cpu_grad_buf = raw_host
                cpu_p.grad = g_host
                continue
            g_typed = g_host if g_host.dtype == cpu_p.dtype else g_host.to(dtype=cpu_p.dtype)
            if cpu_p.grad is None:
                if (
                    bucket.cpu_grad_buf is None
                    or bucket.cpu_grad_buf.numel() < bucket.shard_numel
                    or bucket.cpu_grad_buf.dtype != cpu_p.dtype
                ):
                    # Persistent per-layer accumulated gradients live in regular pageable host RAM
                    # so `O(L)` accumulated gradients never exhaust the `O(1)` pinned DMA pool.
                    bucket.cpu_grad_buf = torch.empty(
                        bucket.shard_numel, dtype=cpu_p.dtype, device="cpu"
                    )
                dst_grad = bucket.cpu_grad_buf[: bucket.shard_numel]
                dst_grad.copy_(g_typed)
                cpu_p.grad = dst_grad
            else:
                cpu_p.grad.add_(g_typed)
            self._release_host_buf(raw_host)
        slot.pending_d2h_grads.clear()

    def _all_gather_flat_bucket(
        self,
        slot: OffloadedStateSlot,
        bucket: FlatDtypeBucket,
        local_shard: torch.Tensor,
    ) -> torch.Tensor:
        assert slot.shard_group is not None
        if self.is_cuda:
            full_padded = torch.empty(
                bucket.padded_total,
                dtype=bucket.dtype,
                device=self.device,
            )
            dist.all_gather_into_tensor(full_padded, local_shard, group=slot.shard_group)
            return full_padded
        gathered = [torch.empty_like(local_shard) for _ in range(slot.shard_world)]
        dist.all_gather(gathered, local_shard.contiguous(), group=slot.shard_group)
        return torch.cat(gathered, dim=0)

    def _reduce_scatter_flat_bucket(
        self,
        slot: OffloadedStateSlot,
        bucket: FlatDtypeBucket,
        flat_grad: torch.Tensor,
    ) -> torch.Tensor:
        assert slot.shard_group is not None
        if self.is_cuda:
            shard_out = torch.empty(bucket.shard_numel, dtype=bucket.dtype, device=self.device)
            dist.reduce_scatter_tensor(
                shard_out,
                flat_grad,
                op=dist.ReduceOp.AVG,
                group=slot.shard_group,
            )
            return shard_out
        dist.all_reduce(flat_grad, op=dist.ReduceOp.AVG, group=slot.shard_group)
        start = slot.shard_rank * bucket.shard_numel
        return flat_grad[start : start + bucket.shard_numel].clone()

    def _bind_bucket_views(
        self,
        params: list[nn.Parameter],
        bucket: FlatDtypeBucket,
        gpu_full: torch.Tensor,
    ) -> None:
        bucket.active_gpu_full = gpu_full
        for idx, off, numel, shape in zip(
            bucket.param_indices,
            bucket.param_offsets,
            bucket.param_numels,
            bucket.param_shapes,
            strict=True,
        ):
            params[idx].data = gpu_full[off : off + numel].view(shape)

    def prefetch_to_gpu_async(self, state_id: int) -> None:
        """Asynchronously copy flat pinned host shards (+ 1 AllGather/dtype) onto `self.device`."""
        slot = self.slots[state_id]
        if slot.resident_on_gpu:
            return
        self.wait_slot_host_done(state_id)
        params = list(slot.module.parameters())
        if not self.is_cuda:
            for bucket in slot.buckets:
                if bucket.total_numel == 0:
                    continue
                local = bucket.cpu_shard.data.to(device=self.device, dtype=bucket.dtype)
                full = (
                    self._all_gather_flat_bucket(slot, bucket, local)
                    if slot.shard_group is not None
                    else local
                )
                self._bind_bucket_views(params, bucket, full)
            slot.resident_on_gpu = True
            return

        assert self.h2d_stream is not None
        with torch.cuda.stream(self.h2d_stream):
            for bucket in slot.buckets:
                if bucket.total_numel == 0:
                    continue
                staged_buf: torch.Tensor | None = None
                if bucket.cpu_shard.data.is_pinned():
                    src_host = bucket.cpu_shard.data
                else:
                    # Stage pageable host shards (beyond `_param_pin_budget_bytes` on 300B+ models)
                    # through the O(1) pinned H2D staging arena so PCIe DMA stays 100% async.
                    staged_buf = self._acquire_h2d_stage_buf(bucket.dtype, bucket.shard_numel)
                    src_host = staged_buf[: bucket.shard_numel]
                    src_host.copy_(bucket.cpu_shard.data)
                if slot.shard_group is not None:
                    gpu_shard = self._acquire_gpu_buf(
                        bucket.dtype, bucket.shard_numel, self.h2d_stream
                    )
                    gpu_shard_view = gpu_shard[: bucket.shard_numel]
                    gpu_shard_view.copy_(
                        src_host,
                        non_blocking=src_host.is_pinned(),
                    )
                    if staged_buf is not None:
                        self._release_h2d_stage_buf(staged_buf, self.h2d_stream)
                    gpu_full = self._acquire_gpu_buf(
                        bucket.dtype, bucket.padded_total, self.h2d_stream
                    )
                    dist.all_gather_into_tensor(
                        gpu_full[: bucket.padded_total],
                        gpu_shard_view,
                        group=slot.shard_group,
                    )
                    self._release_gpu_buf(gpu_shard, self.h2d_stream)
                else:
                    gpu_full = self._acquire_gpu_buf(
                        bucket.dtype, bucket.shard_numel, self.h2d_stream
                    )
                    gpu_full[: bucket.shard_numel].copy_(
                        src_host,
                        non_blocking=src_host.is_pinned(),
                    )
                    if staged_buf is not None:
                        self._release_h2d_stage_buf(staged_buf, self.h2d_stream)
                self._bind_bucket_views(params, bucket, gpu_full)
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
        """Release transient flat GPU weight buffers asynchronously without blocking host CPU."""
        slot = self.slots[state_id]
        if not slot.resident_on_gpu:
            return
        if self.is_cuda:
            stream = compute_stream or torch.cuda.current_stream(self.device)
            for gpu_p in slot.module.parameters():
                gpu_p.data = torch.empty(0, dtype=gpu_p.dtype, device=self.device)
            for bucket in slot.buckets:
                if bucket.active_gpu_full is not None:
                    self._release_gpu_buf(bucket.active_gpu_full, stream)
                    bucket.active_gpu_full = None
        slot.resident_on_gpu = False

    def _pack_bucket_grads(
        self,
        params: list[nn.Parameter],
        bucket: FlatDtypeBucket,
        out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Coalesce all parameter gradients in `bucket` into one contiguous flat GPU/CPU tensor."""
        has_any = any(params[idx].grad is not None for idx in bucket.param_indices)
        if not has_any:
            return None
        if (
            out_buf is not None
            and out_buf.numel() == bucket.padded_total
            and out_buf.dtype == bucket.dtype
            and out_buf.device == self.device
        ):
            flat_grad = out_buf
        else:
            flat_grad = torch.empty(bucket.padded_total, dtype=bucket.dtype, device=self.device)
        dst_views: list[torch.Tensor] = []
        src_grads: list[torch.Tensor] = []
        for idx, off, numel, shape in zip(
            bucket.param_indices,
            bucket.param_offsets,
            bucket.param_numels,
            bucket.param_shapes,
            strict=True,
        ):
            g = params[idx].grad
            dst = flat_grad[off : off + numel].view(shape)
            if g is None:
                dst.zero_()
            elif g.dtype == bucket.dtype:
                dst_views.append(dst)
                src_grads.append(g)
            else:
                dst.copy_(g.to(dtype=bucket.dtype))
        if dst_views:
            torch._foreach_copy_(dst_views, src_grads)
        if bucket.total_numel < bucket.padded_total:
            flat_grad[bucket.total_numel :].zero_()
        return flat_grad

    def offload_grads_and_release_gpu(
        self,
        state_id: int,
        compute_stream: torch.cuda.Stream | None = None,
        *,
        step_layer_now: bool = False,
    ) -> None:
        """Asynchronously pack, ReduceScatter (if sharded), and D2H-offload flat bucket gradients."""
        slot = self.slots[state_id]
        if not slot.resident_on_gpu:
            return

        params = list(slot.module.parameters())
        if not self.is_cuda:
            for bucket in slot.buckets:
                flat_grad = self._pack_bucket_grads(params, bucket)
                for idx in bucket.param_indices:
                    params[idx].grad = None
                if flat_grad is None:
                    continue
                shard_grad = (
                    self._reduce_scatter_flat_bucket(slot, bucket, flat_grad)
                    if slot.shard_group is not None
                    else flat_grad
                )
                g_cpu = shard_grad.to(device="cpu", dtype=bucket.dtype)
                if bucket.cpu_shard.grad is None:
                    bucket.cpu_shard.grad = g_cpu.clone()
                else:
                    bucket.cpu_shard.grad.add_(g_cpu)
            if step_layer_now and slot.optimizer is not None:
                if any(b.cpu_shard.grad is not None for b in slot.buckets):
                    slot.optimizer.step()
                    slot.optimizer.zero_grad(set_to_none=True)
                    self._release_slot_grad_bufs(slot)
            slot.resident_on_gpu = False
            return

        assert self.d2h_stream is not None
        # Ensure any previous microbatch's background host flush for this slot has
        # finished before reusing its pre-faulted pinned staging buffers.
        self.wait_slot_host_done(state_id)
        self._flush_pending_d2h(slot)
        prod_stream = compute_stream or torch.cuda.current_stream(self.device)
        done_ev = torch.cuda.Event()
        done_ev.record(prod_stream)
        self.d2h_stream.wait_event(done_ev)

        with torch.cuda.stream(self.d2h_stream):
            for b_idx, bucket in enumerate(slot.buckets):
                # Detach module parameter views first; when sharded gradient packing is needed,
                # reuse `active_gpu_full` in-place on `d2h_stream` (already fenced after
                # `prod_stream`) so gradient reduce-scatter allocates ZERO extra full-layer HBM.
                for idx in bucket.param_indices:
                    params[idx].data = torch.empty(0, dtype=params[idx].dtype, device=self.device)
                reuse_buf = bucket.active_gpu_full
                bucket.active_gpu_full = None

                has_any_grad = any(params[idx].grad is not None for idx in bucket.param_indices)
                if not has_any_grad:
                    if reuse_buf is not None:
                        self._release_gpu_buf(reuse_buf, prod_stream)
                    continue

                # Only keep a pinned DMA staging buffer as `bucket.cpu_grad_buf` when the
                # layer steps immediately (`step_layer_now=True`), so multi-microbatch
                # accumulation across 60+ layers never pins `O(L)` gradient buffers.
                direct_into_grad = bool(step_layer_now and bucket.cpu_shard.grad is None)
                if (
                    direct_into_grad
                    and bucket.cpu_grad_buf is not None
                    and bucket.cpu_grad_buf.numel() >= bucket.shard_numel
                    and bucket.cpu_grad_buf.dtype == bucket.dtype
                    and bucket.cpu_grad_buf.is_pinned()
                ):
                    raw_host = bucket.cpu_grad_buf
                else:
                    raw_host = self._acquire_host_buf(bucket.dtype, bucket.shard_numel)
                g_host = raw_host[: bucket.shard_numel]

                if slot.shard_group is None:
                    if reuse_buf is not None:
                        self._release_gpu_buf(reuse_buf, prod_stream)
                    # Unsharded (`shard_world == 1`): DMA each parameter grad straight into its
                    # flat pinned host slice with ZERO temporary GPU pack buffer allocation.
                    non_blocking = g_host.is_pinned()
                    for idx, off, numel, shape in zip(
                        bucket.param_indices,
                        bucket.param_offsets,
                        bucket.param_numels,
                        bucket.param_shapes,
                        strict=True,
                    ):
                        g = params[idx].grad
                        dst_slice = g_host[off : off + numel].view(shape)
                        if g is None:
                            dst_slice.zero_()
                        else:
                            g_src = g if g.dtype == bucket.dtype else g.to(dtype=bucket.dtype)
                            dst_slice.copy_(g_src, non_blocking=non_blocking)
                            g_src.record_stream(self.d2h_stream)
                            g.record_stream(self.d2h_stream)
                            params[idx].grad = None
                    if bucket.total_numel < bucket.shard_numel:
                        g_host[bucket.total_numel :].zero_()
                    slot.pending_d2h_grads.append((b_idx, g_host, raw_host, direct_into_grad))
                else:
                    flat_grad = self._pack_bucket_grads(params, bucket, out_buf=reuse_buf)
                    reused_in_place = reuse_buf is not None and flat_grad is reuse_buf
                    if reuse_buf is not None and not reused_in_place:
                        self._release_gpu_buf(reuse_buf, prod_stream)
                    for idx in bucket.param_indices:
                        if params[idx].grad is not None:
                            params[idx].grad.record_stream(self.d2h_stream)
                            params[idx].grad = None
                    if flat_grad is not None:
                        shard_grad = self._reduce_scatter_flat_bucket(slot, bucket, flat_grad)
                        g_host.copy_(shard_grad, non_blocking=g_host.is_pinned())
                        shard_grad.record_stream(self.d2h_stream)
                        if reused_in_place:
                            self._release_gpu_buf(flat_grad, self.d2h_stream)
                        else:
                            flat_grad.record_stream(self.d2h_stream)
                        slot.pending_d2h_grads.append((b_idx, g_host, raw_host, direct_into_grad))
                    elif not direct_into_grad or raw_host is not bucket.cpu_grad_buf:
                        self._release_host_buf(raw_host)
            ev = torch.cuda.Event()
            ev.record(self.d2h_stream)
            slot.d2h_event = ev

        slot.resident_on_gpu = False
        if self._worker_thread is not None and (slot.pending_d2h_grads or step_layer_now):
            slot.host_done.clear()
            self._worker_queue.put((slot, step_layer_now))
        elif step_layer_now and slot.optimizer is not None:
            self._flush_pending_d2h(slot)
            if any(b.cpu_shard.grad is not None for b in slot.buckets):
                slot.optimizer.step()
                slot.optimizer.zero_grad(set_to_none=True)
                self._release_slot_grad_bufs(slot)

    def configure_optimizers(
        self,
        *,
        optimizer_kind: str | None = None,
        lr: float | None = None,
        weight_decay: float | None = None,
    ) -> None:
        """Synchronize user optimizer kind and hyperparameters onto all CPU offload slots."""
        self.wait_all_host_done()
        for slot in self.slots.values():
            if slot.optimizer is None:
                continue
            cur_kind = type(slot.optimizer).__name__
            if optimizer_kind is not None and cur_kind.lower() != optimizer_kind.lower():
                cur_lr = float(
                    lr if lr is not None else slot.optimizer.param_groups[0].get("lr", 1e-4)
                )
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
        """Drain overlapped background CPU optimizer tasks and step any deferred slots."""
        self.wait_all_host_done()
        pending_slots = [
            slot
            for slot in self.slots.values()
            if slot.optimizer is not None
            and (slot.pending_d2h_grads or any(b.cpu_shard.grad is not None for b in slot.buckets))
        ]
        if not pending_slots:
            return
        prev_threads = torch.get_num_threads()
        target_threads = self._cpu_opt_num_threads()
        if target_threads > prev_threads:
            torch.set_num_threads(target_threads)
        try:
            for slot in pending_slots:
                self._flush_pending_d2h(slot)
                assert slot.optimizer is not None
                if any(b.cpu_shard.grad is not None for b in slot.buckets):
                    slot.optimizer.step()
                    slot.optimizer.zero_grad(set_to_none=True)
                    self._release_slot_grad_bufs(slot)
        finally:
            if target_threads > prev_threads:
                torch.set_num_threads(prev_threads)
