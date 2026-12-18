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

import os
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
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    register_unified_pool_stream,
)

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


def _local_world_size(world_size: int, device: torch.device) -> int:
    env_lws = os.environ.get("LOCAL_WORLD_SIZE")
    if env_lws is not None and env_lws.isdigit():
        lws = int(env_lws)
        if lws > 0 and world_size % lws == 0:
            return lws
    if device.type == "cuda":
        cnt = torch.cuda.device_count()
        if cnt > 0 and world_size % min(world_size, cnt) == 0:
            return min(world_size, cnt)
    return world_size


_GLOBAL_PROBE_DOMAIN_GROUPS: dict[tuple[int, int, int], dist.ProcessGroup] = {}


def _resolve_domain_group(
    ctx: ProbeContext,
    domain_id: int,
    group_size: int,
) -> tuple[dist.ProcessGroup | None, int | None]:
    """Resolve the physical subgroup and P2P peer rank matching `(domain_id, group_size)`.

    On multi-node clusters (`num_nodes > 1`), `domain_id >= 1` targets an intra-node NVLink
    domain while `domain_id == 0` targets a cross-node domain (same-rail subgroup when
    `group_size <= num_nodes`, or multi-node collective subgroup otherwise). All ranks create
    disjoint partition groups in identical canonical order so communicator init never deadlocks.
    """
    if not dist.is_initialized() or ctx.group is None:
        return None, None
    world = dist.get_world_size(ctx.group)
    if world <= 1:
        return ctx.group, None
    rank = dist.get_rank(ctx.group)
    lws = _local_world_size(world, ctx.device)
    num_nodes = max(1, world // lws)
    is_intra_node = (num_nodes == 1) or (domain_id >= 1)

    if is_intra_node:
        eff_size = max(1, min(int(group_size), lws))
        # Clamp to largest divisor of lws <= eff_size so disjoint intra-node partitions cover all ranks.
        while eff_size > 1 and lws % eff_size != 0:
            eff_size -= 1
        peer = (rank ^ 1) if (lws >= 2 and (rank ^ 1) < world) else None
        if eff_size == world:
            return ctx.group, peer
        cache_key = (1, eff_size)
        g_key = (id(ctx.group), 1, eff_size)
        if cache_key not in ctx.domain_groups:
            cached_pg = _GLOBAL_PROBE_DOMAIN_GROUPS.get(g_key)
            if cached_pg is None:
                my_pg: dist.ProcessGroup | None = None
                for node_idx in range(num_nodes):
                    node_base = node_idx * lws
                    for off in range(0, lws, eff_size):
                        ranks = list(range(node_base + off, node_base + off + eff_size))
                        pg = dist.new_group(ranks=ranks)
                        if rank in ranks:
                            my_pg = pg
                assert my_pg is not None
                _GLOBAL_PROBE_DOMAIN_GROUPS[g_key] = my_pg
                cached_pg = my_pg
            ctx.domain_groups[cache_key] = cached_pg
        return ctx.domain_groups[cache_key], peer

    # Cross-node domain (`domain_id == 0`, `num_nodes > 1`).
    node_id = rank // lws
    local_r = rank % lws
    peer_node = node_id ^ 1
    peer = (peer_node * lws + local_r) if peer_node < num_nodes else None
    eff_size = max(1, min(int(group_size), world))
    if eff_size == world:
        return ctx.group, peer
    if eff_size <= num_nodes and num_nodes % eff_size == 0:
        # Same-rail cross-node subgroup `[local_r + node*lws]` (HSDP replica / cross-node PP rail).
        cache_key = (0, eff_size)
        g_key = (id(ctx.group), 0, eff_size)
        if cache_key not in ctx.domain_groups:
            cached_pg = _GLOBAL_PROBE_DOMAIN_GROUPS.get(g_key)
            if cached_pg is None:
                my_pg = None
                for rail in range(lws):
                    for n_off in range(0, num_nodes, eff_size):
                        ranks = [rail + (n_off + k) * lws for k in range(eff_size)]
                        pg = dist.new_group(ranks=ranks)
                        if rank in ranks:
                            my_pg = pg
                assert my_pg is not None
                _GLOBAL_PROBE_DOMAIN_GROUPS[g_key] = my_pg
                cached_pg = my_pg
            ctx.domain_groups[cache_key] = cached_pg
        return ctx.domain_groups[cache_key], peer

    while eff_size > 1 and world % eff_size != 0:
        eff_size -= 1
    if eff_size == world:
        return ctx.group, peer
    cache_key = (2, eff_size)
    g_key = (id(ctx.group), 2, eff_size)
    if cache_key not in ctx.domain_groups:
        cached_pg = _GLOBAL_PROBE_DOMAIN_GROUPS.get(g_key)
        if cached_pg is None:
            my_pg = None
            for off in range(0, world, eff_size):
                ranks = list(range(off, off + eff_size))
                pg = dist.new_group(ranks=ranks)
                if rank in ranks:
                    my_pg = pg
            assert my_pg is not None
            _GLOBAL_PROBE_DOMAIN_GROUPS[g_key] = my_pg
            cached_pg = my_pg
        ctx.domain_groups[cache_key] = cached_pg
    return ctx.domain_groups[cache_key], peer


def _build_variable_all_to_all_callable(
    probe_bytes: int,
    ctx: ProbeContext,
    group: dist.ProcessGroup,
    *,
    include_metadata_sync: bool = True,
) -> Any:
    """Build a realistic variable-split AllToAll callable matching MoE EP / hetero redist.

    Measures the exact NCCL variable-split SendRecv path (`output_split_sizes` /
    `input_split_sizes`) plus the `int64` split-count metadata exchange and device-to-host
    sync used by `NcclAllToAllBackend`, rather than the equal-split fast path.
    """
    nelems = max(1, probe_bytes // 2)
    ws = dist.get_world_size(group)
    chunk = max(1, nelems // ws)
    src = torch.empty(chunk * ws, dtype=torch.bfloat16, device=ctx.device)
    dst = torch.empty(chunk * ws, dtype=torch.bfloat16, device=ctx.device)
    splits = [chunk] * ws
    meta_s = torch.full((ws, 8), chunk, dtype=torch.int64, device=ctx.device)
    meta_r = torch.empty_like(meta_s)

    def _run_var_a2a() -> None:
        if include_metadata_sync:
            dist.all_to_all_single(meta_r, meta_s, group=group)
            _ = meta_r.sum(dim=1).tolist()
        dist.all_to_all_single(
            dst,
            src,
            output_split_sizes=splits,
            input_split_sizes=splits,
            group=group,
        )

    return _run_var_a2a


def _build_comm_callable(
    comm_kind: str,
    probe_bytes: int,
    ctx: ProbeContext,
    group: dist.ProcessGroup | None,
    peer_rank: int | None,
    *,
    include_a2a_metadata_sync: bool = True,
) -> Any:
    nelems = max(1, probe_bytes // 2)
    buf = torch.empty(nelems, dtype=torch.bfloat16, device=ctx.device)
    if not dist.is_initialized() or group is None or dist.get_world_size(group) <= 1:
        if comm_kind == "P2pSendRecv" and dist.is_initialized() and peer_rank is not None:
            recv_buf = torch.empty(nelems, dtype=torch.bfloat16, device=ctx.device)

            def _run_p2p_only() -> None:
                works = dist.batch_isend_irecv(
                    [
                        dist.P2POp(dist.isend, buf, peer_rank),
                        dist.P2POp(dist.irecv, recv_buf, peer_rank),
                    ]
                )
                for w in works:
                    w.wait()

            return _run_p2p_only
        return lambda: buf.clone()

    if comm_kind == "P2pSendRecv":
        recv_buf = torch.empty(nelems, dtype=torch.bfloat16, device=ctx.device)
        ws_grp = dist.get_world_size(group)
        if ws_grp > 2:
            # Multi-rank ring P2P (ZigZag Ring Attention / multi-node pipeline ring).
            grp_ranks = dist.get_process_group_ranks(group)
            my_pos = dist.get_rank(group)
            send_dst = grp_ranks[(my_pos + 1) % ws_grp]
            recv_src = grp_ranks[(my_pos - 1 + ws_grp) % ws_grp]

            def _run_ring_p2p() -> None:
                works = dist.batch_isend_irecv(
                    [
                        dist.P2POp(dist.isend, buf, send_dst, group=group),
                        dist.P2POp(dist.irecv, recv_buf, recv_src, group=group),
                    ]
                )
                for w in works:
                    w.wait()

            return _run_ring_p2p
        if peer_rank is not None:
            def _run_p2p() -> None:
                works = dist.batch_isend_irecv(
                    [
                        dist.P2POp(dist.isend, buf, peer_rank),
                        dist.P2POp(dist.irecv, recv_buf, peer_rank),
                    ]
                )
                for w in works:
                    w.wait()

            return _run_p2p

    if comm_kind == "AllToAll":
        return _build_variable_all_to_all_callable(
            probe_bytes,
            ctx,
            group,
            include_metadata_sync=include_a2a_metadata_sync,
        )

    ws = dist.get_world_size(group)
    shard_elems = max(1, nelems // ws)
    shard = torch.empty(shard_elems, dtype=torch.bfloat16, device=ctx.device)
    full = torch.empty(shard_elems * ws, dtype=torch.bfloat16, device=ctx.device)

    def _run_comm() -> None:
        if comm_kind == "AllGather":
            dist.all_gather_into_tensor(full, shard, group=group)
        elif comm_kind == "ReduceScatter":
            dist.reduce_scatter_tensor(shard, full, group=group)
        else:
            dist.all_reduce(buf, group=group)

    return _run_comm


class CommTransferProbeExecutor(ProbeExecutor):
    """Measures empirical latency for `ProbeKey::CommTransfer` on the exact physical domain."""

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
        domain_id = int(payload.get("domain_id", 0))
        group_size = int(payload.get("group_size", 1))
        nbytes = int(payload["nbytes_bucket"])
        # Cap per-probe collective staging buffer at 256 MiB (past NVLink/IB bandwidth saturation)
        # and scale linearly for multi-gigabyte buckets so 280B+ MoE layer probes never exhaust HBM.
        max_probe_bytes = 256 * 1024 * 1024
        probe_bytes = min(nbytes, max_probe_bytes)
        scale = float(nbytes) / float(max(probe_bytes, 1))

        group, peer_rank = _resolve_domain_group(ctx, domain_id, group_size)
        run_fn = _build_comm_callable(comm_kind, probe_bytes, ctx, group, peer_rank)
        samples = _time_op_us(
            run_fn,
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
            _run_var_a2a = _build_variable_all_to_all_callable(
                probe_bytes,
                ctx,
                group,
                include_metadata_sync=True,
            )
            samples = _time_op_us(
                _run_var_a2a,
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
        self._streams_by_dev: dict[int, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}

    def _get_corun_streams(
        self, device: torch.device
    ) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        pair = self._streams_by_dev.get(dev_idx)
        if pair is None:
            s_comp = torch.cuda.Stream(device=device)
            s_comm = torch.cuda.Stream(device=device)
            register_unified_pool_stream(device, s_comp)
            register_unified_pool_stream(device, s_comm)
            pair = (s_comp, s_comm)
            self._streams_by_dev[dev_idx] = pair
        return pair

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
        comm_kind = str(payload.get("comm_kind", "AllReduce"))
        domain_id = int(payload.get("domain_id", 0))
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
        world = dist.get_world_size(ctx.group) if (dist.is_initialized() and ctx.group is not None) else 1
        lws = _local_world_size(world, ctx.device)
        default_gs = lws if domain_id >= 1 else world
        group, peer_rank = _resolve_domain_group(ctx, domain_id, default_gs)

        def _call_mod() -> Any:
            with torch.no_grad():
                if adapter is not None:
                    return adapter.invoke(mod, inputs)
                return mod(*inputs)

        _comm_op = _build_comm_callable(
            comm_kind,
            min(nbytes, 64 * 1024 * 1024),
            ctx,
            group,
            peer_rank,
            include_a2a_metadata_sync=False,
        )

        if ctx.device.type != "cuda":
            was_meta_cpu = has_meta_tensors(mod)
            if was_meta_cpu:
                materialize_meta_module_(mod, ctx.device, seed=42 + archetype_id)
            try:
                solo_comp = _time_op_us(_call_mod, ctx.device, 1, 3)
            finally:
                if was_meta_cpu:
                    dematerialize_to_meta_(mod)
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
            # Cap GPU sleep cycles to 25 ms (< INT32_MAX even at 5 GHz) so long uncompiled
            # blocks can never overflow `torch.cuda._sleep` or stall NCCL co-run streams.
            max_sleep_cycles = int(25_000.0 * self._cycles_per_us)
            offset_cycles = min(
                int(max(0.0, frac * solo_comp_mean * self._cycles_per_us)),
                max_sleep_cycles,
            )

            s_comp, s_comm = self._get_corun_streams(ctx.device)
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
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.last_slowdown_pair = (1.0, 1.0)
            return ProbeRecord(
                key=key,
                latency=EmpiricalDistribution.from_samples([1.0]),
                peak_mem_delta_bytes=0,
                steady_mem_delta_bytes=0,
                status="Oom",
            )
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
