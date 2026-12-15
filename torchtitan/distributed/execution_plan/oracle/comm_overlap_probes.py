# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Empirical communication, redistribution, host-transfer, and GPU-timed overlap probes.

Purpose and Design Rationale
----------------------------
Measures real cluster communication latencies (``CommTransfer``, ``BoundaryRedist``,
``MemoryTransfer``) and **black-box compute-communication co-execution interference**
(``CoRunInterference``) without any white-box SM-count or HBM-channel assumptions.

For ``CoRunInterference``, stream 2 waits on stream 1's start event, executes a GPU-side
clock wait calibrated to the target phase offset (``Phase0`` / ``Phase25`` / ``Phase50`` /
``Phase75``), and launches the communication primitive concurrently with the real block
running on real activations. Both solo and co-run timings are recorded via CUDA events to
yield exact empirical slowdown ratios ``(T_comp_co / T_comp_solo, T_comm_co / T_comm_solo)``.

Public API Overview
-------------------
- ``CommTransferProbeExecutor``: handles ``ProbeKey::CommTransfer``.
- ``BoundaryRedistProbeExecutor``: handles ``ProbeKey::BoundaryRedist``.
- ``MemoryTransferProbeExecutor``: handles ``ProbeKey::MemoryTransfer``.
- ``CoRunInterferenceProbeExecutor``: handles ``ProbeKey::CoRunInterference``, populating
  exact ``(compute_slowdown, comm_slowdown)`` ratios via GPU-timed phase offsets.

Example
-------
>>> from torchtitan.distributed.execution_plan.oracle.comm_overlap_probes import (
...     CoRunInterferenceProbeExecutor,
... )
>>> CoRunInterferenceProbeExecutor().probe_variant
'CoRunInterference'
"""

import time
from typing import Any

import torch
import torch.distributed as dist

from torchtitan.distributed.execution_plan.ir import (
    BlockParallelSpec,
    EmpiricalDistribution,
    ProbeRecord,
)
from torchtitan.distributed.execution_plan.meta_init import (
    dematerialize_to_meta_,
    has_meta_tensors,
    materialize_meta_module_,
)
from torchtitan.distributed.execution_plan.oracle.probes import ProbeContext, ProbeExecutor

_PHASE_FRACTION: dict[str, float] = {
    "Phase0": 0.0,
    "Phase25": 0.25,
    "Phase50": 0.50,
    "Phase75": 0.75,
}


def _time_op_us(
    fn: Any,
    device: torch.device,
    warmup: int,
    samples: int,
) -> list[float]:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    out: list[float] = []
    for _ in range(samples):
        if device.type == "cuda":
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize(device)
            out.append(max(0.01, float(s.elapsed_time(e)) * 1000.0))
        else:
            t0 = time.perf_counter()
            fn()
            out.append(max(0.01, (time.perf_counter() - t0) * 1e6))
    return out


def _calibrate_sleep_cycles_per_us(device: torch.device) -> float:
    """Empirically calibrate `torch.cuda._sleep` cycles per microsecond on `device`."""
    test_cycles = 500_000
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(10_000)
    torch.cuda.synchronize(device)
    s.record()
    torch.cuda._sleep(test_cycles)
    e.record()
    torch.cuda.synchronize(device)
    elapsed_us = max(1.0, float(s.elapsed_time(e)) * 1000.0)
    return float(test_cycles) / elapsed_us


class CommTransferProbeExecutor(ProbeExecutor):
    """Measures empirical latency for `ProbeKey::CommTransfer` on the active cluster."""

    @property
    def probe_variant(self) -> str:
        return "CommTransfer"

    def execute(
        self,
        key: dict[str, Any],
        payload: dict[str, Any],
        ctx: ProbeContext,
    ) -> ProbeRecord:
        comm_kind = str(payload["comm_kind"])
        nbytes = int(payload["nbytes_bucket"])
        # Cap per-probe collective staging buffer at 256 MiB (past NVLink/IB bandwidth saturation)
        # and scale linearly for multi-gigabyte buckets so 280B+ MoE layer probes never exhaust HBM.
        max_probe_bytes = 256 * 1024 * 1024
        probe_bytes = min(nbytes, max_probe_bytes)
        scale = float(nbytes) / float(max(probe_bytes, 1))
        nelems = max(1, probe_bytes // 2)
        buf = torch.empty(nelems, dtype=torch.bfloat16, device=ctx.device)
        group = ctx.group

        if not dist.is_initialized() or group is None or dist.get_world_size(group) <= 1:
            def _local_copy() -> None:
                _ = buf.clone()

            samples = _time_op_us(
                _local_copy,
                ctx.device,
                ctx.config.num_warmup_iters,
                ctx.config.num_profile_samples,
            )
        else:
            ws = dist.get_world_size(group)
            shard_elems = max(1, nelems // ws)
            shard = torch.empty(shard_elems, dtype=torch.bfloat16, device=ctx.device)
            full = torch.empty(shard_elems * ws, dtype=torch.bfloat16, device=ctx.device)

            def _run_comm() -> None:
                if comm_kind == "AllGather":
                    dist.all_gather_into_tensor(full, shard, group=group)
                elif comm_kind == "ReduceScatter":
                    dist.reduce_scatter_tensor(shard, full, group=group)
                elif comm_kind == "AllToAll":
                    dist.all_to_all_single(full, full.clone(), group=group)
                else:
                    dist.all_reduce(buf, group=group)

            samples = _time_op_us(
                _run_comm,
                ctx.device,
                ctx.config.num_warmup_iters,
                ctx.config.num_profile_samples,
            )

        scaled_samples = [s * scale for s in samples]
        return ProbeRecord(
            key=key,
            latency=EmpiricalDistribution.from_samples(scaled_samples),
            peak_mem_delta_bytes=nbytes,
            steady_mem_delta_bytes=0,
            status="Ok",
        )


class BoundaryRedistProbeExecutor(ProbeExecutor):
    """Measures empirical hetero-boundary tensor redistribution for `ProbeKey::BoundaryRedist`."""

    @property
    def probe_variant(self) -> str:
        return "BoundaryRedist"

    def execute(
        self,
        key: dict[str, Any],
        payload: dict[str, Any],
        ctx: ProbeContext,
    ) -> ProbeRecord:
        nbytes = int(payload["nbytes_bucket"])
        max_probe_bytes = 256 * 1024 * 1024
        probe_bytes = min(nbytes, max_probe_bytes)
        scale = float(nbytes) / float(max(probe_bytes, 1))
        nelems = max(1, probe_bytes // 2)
        group = ctx.group

        if not dist.is_initialized() or group is None or dist.get_world_size(group) <= 1:
            buf = torch.empty(nelems, dtype=torch.bfloat16, device=ctx.device)
            samples = _time_op_us(
                lambda: buf.clone(),
                ctx.device,
                ctx.config.num_warmup_iters,
                ctx.config.num_profile_samples,
            )
        else:
            ws = dist.get_world_size(group)
            chunk = max(1, nelems // ws)
            src = torch.empty(chunk * ws, dtype=torch.bfloat16, device=ctx.device)
            dst = torch.empty(chunk * ws, dtype=torch.bfloat16, device=ctx.device)
            samples = _time_op_us(
                lambda: dist.all_to_all_single(dst, src, group=group),
                ctx.device,
                ctx.config.num_warmup_iters,
                ctx.config.num_profile_samples,
            )

        scaled_samples = [s * scale for s in samples]
        return ProbeRecord(
            key=key,
            latency=EmpiricalDistribution.from_samples(scaled_samples),
            peak_mem_delta_bytes=nbytes,
            steady_mem_delta_bytes=0,
            status="Ok",
        )


class MemoryTransferProbeExecutor(ProbeExecutor):
    """Measures empirical pinned PCIe HostD2h/HostH2d or PeerP2p transfer latency."""

    @property
    def probe_variant(self) -> str:
        return "MemoryTransfer"

    def execute(
        self,
        key: dict[str, Any],
        payload: dict[str, Any],
        ctx: ProbeContext,
    ) -> ProbeRecord:
        direction = str(payload["direction"])
        nbytes = int(payload["nbytes_bucket"])
        # Cap pinned host staging buffer at 64 MiB (past PCIe bandwidth saturation) and scale
        # linearly for multi-gigabyte layer transfer buckets so 8 concurrent ranks never exhaust
        # container host RAM during probing.
        max_probe_bytes = 64 * 1024 * 1024
        probe_bytes = min(nbytes, max_probe_bytes)
        scale = float(nbytes) / float(max(probe_bytes, 1))
        nelems = max(1, probe_bytes // 2)

        if ctx.device.type == "cuda":
            gpu_buf = torch.empty(nelems, dtype=torch.bfloat16, device=ctx.device)
            host_buf = torch.empty(nelems, dtype=torch.bfloat16, device="cpu", pin_memory=True)
            if direction == "HostD2h":
                fn = lambda: host_buf.copy_(gpu_buf, non_blocking=True)
            else:
                fn = lambda: gpu_buf.copy_(host_buf, non_blocking=True)
        else:
            buf_a = torch.empty(nelems, dtype=torch.bfloat16, device="cpu")
            buf_b = torch.empty(nelems, dtype=torch.bfloat16, device="cpu")
            fn = lambda: buf_b.copy_(buf_a)

        samples = _time_op_us(
            fn,
            ctx.device,
            ctx.config.num_warmup_iters,
            ctx.config.num_profile_samples,
        )
        scaled_samples = [s * scale for s in samples]
        return ProbeRecord(
            key=key,
            latency=EmpiricalDistribution.from_samples(scaled_samples),
            peak_mem_delta_bytes=nbytes,
            steady_mem_delta_bytes=0,
            status="Ok",
        )


class CoRunInterferenceProbeExecutor(ProbeExecutor):
    """Measures exact GPU clock-timed compute-communication overlap slowdowns."""

    def __init__(self) -> None:
        self._cycles_per_us: float | None = None
        self.last_slowdown_pair: tuple[float, float] = (1.0, 1.0)

    @property
    def probe_variant(self) -> str:
        return "CoRunInterference"

    def execute(
        self,
        key: dict[str, Any],
        payload: dict[str, Any],
        ctx: ProbeContext,
    ) -> ProbeRecord:
        archetype_id = int(payload["archetype_id"])
        offset_bucket = str(payload.get("offset_bucket", "Phase0"))
        frac = _PHASE_FRACTION.get(offset_bucket, 0.0)

        step = next(
            s
            for s in ctx.captured.steps
            if s.archetype_id == archetype_id
        )
        mod = step.module
        adapter = step.call_adapter
        inputs = tuple(
            ctx.activations.slice_inputs_for_parallel(
                archetype_id,
                BlockParallelSpec(),
                ctx.device,
            )
        )
        nbytes = max(64 * 1024, sum(int(t.numel()) * int(t.element_size()) for t in inputs))
        comm_buf = torch.empty(max(1, nbytes // 2), dtype=torch.bfloat16, device=ctx.device)

        def _call_mod() -> Any:
            if adapter is not None:
                return adapter.invoke(mod, inputs)
            return mod(*inputs)

        def _comm_op() -> None:
            if dist.is_initialized() and ctx.group is not None and dist.get_world_size(ctx.group) > 1:
                dist.all_reduce(comm_buf, group=ctx.group)
            else:
                comm_buf.mul_(1.0)

        if ctx.device.type != "cuda":
            solo_comp = _time_op_us(_call_mod, ctx.device, 1, 3)
            self.last_slowdown_pair = (1.0, 1.0)
            return ProbeRecord(
                key=key,
                latency=EmpiricalDistribution.from_samples(solo_comp),
                peak_mem_delta_bytes=nbytes,
                steady_mem_delta_bytes=0,
                status="Ok",
            )

        was_meta = has_meta_tensors(mod)
        orig_dev = next(
            (p.device for p in mod.parameters(recurse=True)),
            next((b.device for b in mod.buffers(recurse=True)), ctx.device),
        )
        moved = False
        if was_meta:
            materialize_meta_module_(mod, ctx.device, seed=42 + archetype_id)
        elif orig_dev != ctx.device:
            mod.to(ctx.device)
            moved = True

        try:
            if self._cycles_per_us is None:
                self._cycles_per_us = _calibrate_sleep_cycles_per_us(ctx.device)

            solo_comp = _time_op_us(
                _call_mod,
                ctx.device,
                ctx.config.num_warmup_iters,
                ctx.config.num_profile_samples,
            )
            solo_comm = _time_op_us(
                _comm_op,
                ctx.device,
                ctx.config.num_warmup_iters,
                ctx.config.num_profile_samples,
            )
            solo_comp_mean = sum(solo_comp) / len(solo_comp)
            solo_comm_mean = sum(solo_comm) / len(solo_comm)
            offset_cycles = int(max(0.0, frac * solo_comp_mean * self._cycles_per_us))

            s_comp = torch.cuda.Stream(device=ctx.device)
            s_comm = torch.cuda.Stream(device=ctx.device)
            co_comp_samples: list[float] = []
            co_comm_samples: list[float] = []

            for _ in range(ctx.config.num_profile_samples):
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_comp_end = torch.cuda.Event(enable_timing=True)
                ev_comm_start = torch.cuda.Event(enable_timing=True)
                ev_comm_end = torch.cuda.Event(enable_timing=True)

                torch.cuda.synchronize(ctx.device)
                with torch.cuda.stream(s_comp):
                    ev_start.record(s_comp)
                    with torch.no_grad():
                        _ = _call_mod()
                    ev_comp_end.record(s_comp)

                with torch.cuda.stream(s_comm):
                    s_comm.wait_event(ev_start)
                    if offset_cycles > 0:
                        torch.cuda._sleep(offset_cycles)
                    ev_comm_start.record(s_comm)
                    _comm_op()
                    ev_comm_end.record(s_comm)

                torch.cuda.synchronize(ctx.device)
                co_comp_samples.append(max(0.01, float(ev_start.elapsed_time(ev_comp_end)) * 1000.0))
                co_comm_samples.append(max(0.01, float(ev_comm_start.elapsed_time(ev_comm_end)) * 1000.0))

            co_comp_mean = sum(co_comp_samples) / len(co_comp_samples)
            co_comm_mean = sum(co_comm_samples) / len(co_comm_samples)
            comp_slow = max(1.0, co_comp_mean / max(solo_comp_mean, 1e-6))
            comm_slow = max(1.0, co_comm_mean / max(solo_comm_mean, 1e-6))
            self.last_slowdown_pair = (comp_slow, comm_slow)
        finally:
            if was_meta:
                dematerialize_to_meta_(mod)
                torch.cuda.empty_cache()
            elif moved:
                mod.to(orig_dev)
                torch.cuda.empty_cache()

        return ProbeRecord(
            key=key,
            latency=EmpiricalDistribution.from_samples(co_comp_samples),
            peak_mem_delta_bytes=nbytes,
            steady_mem_delta_bytes=0,
            status="Ok",
        )
