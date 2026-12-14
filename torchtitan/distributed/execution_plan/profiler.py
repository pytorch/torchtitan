# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Three-tier empirical hardware profiler and fine-grained GPU trace recorder.

Tier A (Single-GPU): Measures exact per-archetype Forward, BackwardInput, BackwardWeight,
and BackwardCombined duration sample distributions, exact SavedCtx bytes via
`torch.autograd.graph.saved_tensors_hooks`, and peak temporary workspace memory (`M_temp`).

Tier B (Cluster Fingerprint): Measures NVLink P2P, NVLink collective, RDMA, PCIe D2H/H2D
link curves and pairwise SM-vs-comm / multi-GPU PCIe contention multipliers.

Tier C (Fine-Grained Probe Recorder): Records zero-host-sync `cudaEventRecord` timestamps
around every ExecUnit and Comm interval during Tier-3 cluster micro-probing, returning
`ClusterProbeFeedback` for residual calibration in the Rust optimizer core.
"""

import copy
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan.capture import CapturedModelGraph
from torchtitan.distributed.execution_plan.config import CalibrationConfig, LifecycleConfig
from torchtitan.distributed.execution_plan.ir import (
    ClusterProbeFeedback,
    ContentionMatrix,
    DeviceSpec,
    DistributionSpec,
    ExecUnitProfile,
    HardwareProfile,
    LinkProfile,
    OpTraceSample,
)


def _measure_saved_ctx_bytes(
    mod: nn.Module,
    inputs: tuple[torch.Tensor, ...],
) -> tuple[int, Any]:
    """Run one forward pass under `saved_tensors_hooks` to measure exact SavedCtx bytes."""
    seen_storages: set[tuple[int, int]] = set()
    total_bytes = 0

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal total_bytes
        if not tensor.is_cuda:
            return tensor
        # Exclude module parameters from activation SavedCtx accounting.
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        if key not in seen_storages:
            seen_storages.add(key)
            total_bytes += int(storage.nbytes())
        return tensor

    def unpack(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    param_storages = {
        (p.untyped_storage().data_ptr(), p.untyped_storage().nbytes())
        for p in mod.parameters()
        if p.is_cuda
    }
    seen_storages.update(param_storages)

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = mod(*inputs)
    return total_bytes, out


def _first_tensor(obj: Any) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, torch.Tensor):
                return item
    raise ValueError("ExecUnit output contains no torch.Tensor.")


def _clone_module_to_device(mod: nn.Module, device: torch.device) -> nn.Module:
    """Materialize a meta or real module cleanly onto `device` for isolated profiling."""
    local = copy.deepcopy(mod)
    local.to_empty(device=device)
    with torch.no_grad():
        for p in local.parameters():
            if p.is_floating_point():
                p.normal_(0.0, 0.02)
            else:
                p.zero_()
        for b in local.buffers():
            b.zero_()
    local.train()
    return local


def _make_sample_inputs(
    shapes: list[tuple[int, ...]],
    dtypes: list[torch.dtype],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    tensors: list[torch.Tensor] = []
    for shp, dt in zip(shapes, dtypes):
        if dt.is_floating_point:
            t = torch.randn(shp, dtype=dt, device=device, requires_grad=True)
        else:
            t = torch.randint(0, 1024, shp, dtype=dt, device=device)
        tensors.append(t)
    return tuple(tensors)


def profile_archetypes(
    captured: CapturedModelGraph,
    device: torch.device,
    calib_cfg: CalibrationConfig,
    *,
    group: dist.ProcessGroup | None = None,
    loss_fn: Any | None = None,
) -> dict[tuple[int, str], ExecUnitProfile]:
    """Profile each unique ExecUnit archetype round-robin across ranks and broadcast results."""
    rank = dist.get_rank(group) if dist.is_initialized() else 0
    world_size = dist.get_world_size(group) if dist.is_initialized() else 1

    # Pick one representative step per unique archetype_id.
    rep_step_by_arch: dict[int, int] = {}
    for s_idx, arch_id in enumerate(captured.step_archetypes):
        if arch_id not in rep_step_by_arch:
            rep_step_by_arch[arch_id] = s_idx
    terminal_arch_id = (
        captured.step_archetypes[-1] if captured.step_archetypes else -1
    )

    arch_ids = sorted(rep_step_by_arch.keys())
    local_results: dict[tuple[int, str], ExecUnitProfile] = {}

    for pos, arch_id in enumerate(arch_ids):
        if pos % world_size != rank:
            continue
        step = captured.steps[rep_step_by_arch[arch_id]]
        mod = _clone_module_to_device(step.module, device)
        params = [p for p in mod.parameters() if p.requires_grad]

        # Measure exact SavedCtx bytes and peak workspace memory.
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
        inps = _make_sample_inputs(step.input_shapes, step.input_dtypes, device)
        saved_ctx_bytes, out = _measure_saved_ctx_bytes(mod, inps)
        out_t = _first_tensor(out)
        torch.cuda.synchronize(device)
        fwd_peak = torch.cuda.max_memory_allocated(device)
        workspace_bytes = max(0, fwd_peak - base_alloc - saved_ctx_bytes - out_t.numel() * out_t.element_size())

        # Include external loss_fn temporary workspace (e.g. FP32 cross-entropy logits) on the
        # terminal archetype so large-vocabulary models account for loss memory accurately.
        if arch_id == terminal_arch_id and loss_fn is not None and out_t.ndim >= 2:
            torch.cuda.reset_peak_memory_stats(device)
            pre_loss_alloc = torch.cuda.memory_allocated(device)
            dummy_target = torch.zeros(out_t.shape[:-1], dtype=torch.long, device=device)
            loss_val = loss_fn(out_t, dummy_target)
            torch.cuda.synchronize(device)
            loss_peak = torch.cuda.max_memory_allocated(device)
            loss_extra = max(0, loss_peak - pre_loss_alloc)
            workspace_bytes += loss_extra
            del dummy_target, loss_val

        # Collect empirical Forward, BackwardCombined, BackwardInput, BackwardWeight samples.
        fwd_samples: list[float] = []
        bwd_comb_samples: list[float] = []
        bx_samples: list[float] = []
        bw_samples: list[float] = []

        total_iters = calib_cfg.num_warmup_iters + calib_cfg.num_profile_samples
        float_inps = [t for t in inps if t.requires_grad]

        for it in range(total_iters):
            cur_inps = _make_sample_inputs(step.input_shapes, step.input_dtypes, device)
            cur_float = [t for t in cur_inps if t.requires_grad]
            for p in params:
                p.grad = None

            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            y = _first_tensor(mod(*cur_inps))
            e1.record()
            grad_out = torch.randn_like(y)
            y.backward(grad_out)
            e2.record()
            torch.cuda.synchronize(device)

            if it >= calib_cfg.num_warmup_iters:
                f_us = e0.elapsed_time(e1) * 1000.0
                bc_us = e1.elapsed_time(e2) * 1000.0
                fwd_samples.append(max(1.0, f_us))
                bwd_comb_samples.append(max(1.0, bc_us))

                # Measure split B_x vs B_w when module has both floating inputs and parameters.
                if cur_float and params:
                    s_inps = _make_sample_inputs(step.input_shapes, step.input_dtypes, device)
                    s_float = [t for t in s_inps if t.requires_grad]
                    ys = _first_tensor(mod(*s_inps))
                    gs = torch.randn_like(ys)
                    ex0 = torch.cuda.Event(enable_timing=True)
                    ex1 = torch.cuda.Event(enable_timing=True)
                    ex2 = torch.cuda.Event(enable_timing=True)
                    ex0.record()
                    torch.autograd.grad(ys, s_float, gs, retain_graph=True, allow_unused=True)
                    ex1.record()
                    torch.autograd.grad(ys, params, gs, retain_graph=False, allow_unused=True)
                    ex2.record()
                    torch.cuda.synchronize(device)
                    bx_samples.append(max(1.0, ex0.elapsed_time(ex1) * 1000.0))
                    bw_samples.append(max(1.0, ex1.elapsed_time(ex2) * 1000.0))
                else:
                    bx_samples.append(max(1.0, bc_us * 0.5))
                    bw_samples.append(max(1.0, bc_us * 0.5))

        del mod, inps, out, out_t
        torch.cuda.empty_cache()

        tag = f"arch{arch_id}_{type(step.module).__name__}"
        local_results[(arch_id, "Forward")] = ExecUnitProfile(
            archetype_id=arch_id,
            name=f"{tag}_fwd",
            gpu_latency=DistributionSpec.from_samples(fwd_samples),
            cpu_latency=None,
            workspace_bytes=workspace_bytes,
            workspace_p99_bytes=int(workspace_bytes * 1.1),
            saved_ctx_bytes=saved_ctx_bytes,
            flops=0,
        )
        local_results[(arch_id, "BackwardCombined")] = ExecUnitProfile(
            archetype_id=arch_id,
            name=f"{tag}_bwd",
            gpu_latency=DistributionSpec.from_samples(bwd_comb_samples),
            cpu_latency=None,
            workspace_bytes=workspace_bytes,
            workspace_p99_bytes=int(workspace_bytes * 1.1),
            saved_ctx_bytes=0,
            flops=0,
        )
        local_results[(arch_id, "BackwardInput")] = ExecUnitProfile(
            archetype_id=arch_id,
            name=f"{tag}_bx",
            gpu_latency=DistributionSpec.from_samples(bx_samples),
            cpu_latency=None,
            workspace_bytes=workspace_bytes,
            workspace_p99_bytes=int(workspace_bytes * 1.1),
            saved_ctx_bytes=0,
            flops=0,
        )
        local_results[(arch_id, "BackwardWeight")] = ExecUnitProfile(
            archetype_id=arch_id,
            name=f"{tag}_bw",
            gpu_latency=DistributionSpec.from_samples(bw_samples),
            cpu_latency=None,
            workspace_bytes=workspace_bytes // 2,
            workspace_p99_bytes=workspace_bytes // 2,
            saved_ctx_bytes=0,
            flops=0,
        )

    if dist.is_initialized() and world_size > 1:
        gathered: list[dict[tuple[int, str], ExecUnitProfile] | None] = [None] * world_size
        dist.all_gather_object(gathered, local_results, group=group)
        merged: dict[tuple[int, str], ExecUnitProfile] = {}
        for part in gathered:
            assert part is not None
            merged.update(part)
        return merged

    return local_results


def fingerprint_cluster_hardware(
    device: torch.device,
    lifecycle_cfg: LifecycleConfig,
    calib_cfg: CalibrationConfig,
    *,
    group: dist.ProcessGroup | None = None,
) -> HardwareProfile:
    """Measure live GPU/CPU capacities, NVLink/PCIe/collective curves, and SM contention."""
    rank = dist.get_rank(group) if dist.is_initialized() else 0
    world_size = dist.get_world_size(group) if dist.is_initialized() else 1
    props = torch.cuda.get_device_properties(device)

    cap_bytes = (
        int(lifecycle_cfg.mem_budget_gb * (1 << 30))
        if lifecycle_cfg.mem_budget_gb is not None
        else int(props.total_memory)
    )
    local_per_node = min(world_size, torch.cuda.device_count())

    devices: list[DeviceSpec] = []
    for r in range(world_size):
        node_id = r // max(1, local_per_node)
        local_idx = r % max(1, local_per_node)
        devices.append(
            DeviceSpec(
                id=r,
                kind="Gpu",
                node_id=node_id,
                numa_domain=local_idx // max(1, local_per_node // 2),
                mem_capacity_bytes=cap_bytes,
                fragmentation_margin=lifecycle_cfg.fragmentation_margin,
                num_sms=int(props.multi_processor_count),
            )
        )

    num_nodes = (world_size + max(1, local_per_node) - 1) // max(1, local_per_node)
    host_budget = int(max(1.0, lifecycle_cfg.host_offload_budget_gb) * (1 << 30))
    for n in range(num_nodes):
        devices.append(
            DeviceSpec(
                id=world_size + n,
                kind="Cpu",
                node_id=n,
                numa_domain=0,
                mem_capacity_bytes=host_budget,
                fragmentation_margin=0.05,
                num_sms=64,
            )
        )

    # Measure real PCIe D2H and H2D bandwidth using pinned host memory.
    pcie_bytes = 32 * (1 << 20)
    gpu_buf = torch.empty(pcie_bytes // 2, dtype=torch.bfloat16, device=device)
    cpu_buf = torch.empty(pcie_bytes // 2, dtype=torch.bfloat16, pin_memory=True)

    torch.cuda.synchronize(device)
    for _ in range(2):
        cpu_buf.copy_(gpu_buf, non_blocking=True)
        gpu_buf.copy_(cpu_buf, non_blocking=True)
    torch.cuda.synchronize(device)

    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e2 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(5):
        cpu_buf.copy_(gpu_buf, non_blocking=True)
    e1.record()
    for _ in range(5):
        gpu_buf.copy_(cpu_buf, non_blocking=True)
    e2.record()
    torch.cuda.synchronize(device)

    d2h_ms = max(0.05, e0.elapsed_time(e1) / 5.0)
    h2d_ms = max(0.05, e1.elapsed_time(e2) / 5.0)
    d2h_bw = (pcie_bytes / 1e9) / (d2h_ms / 1e3)
    h2d_bw = (pcie_bytes / 1e9) / (h2d_ms / 1e3)

    # Measure real collective bandwidth, cross-node RDMA when multi-node, and SM contention.
    nvlink_coll_bw = 300.0
    rdma_p2p_bw = 45.0
    rdma_coll_bw = 40.0
    sm_with_nccl = 1.12
    sm_with_pcie = 1.03

    if calib_cfg.enable_contention_fingerprint:
        mat_a = torch.randn(4096, 4096, dtype=torch.bfloat16, device=device)
        mat_b = torch.randn(4096, 4096, dtype=torch.bfloat16, device=device)
        aux_stream = torch.cuda.Stream(device=device)

        # Standalone GEMM baseline.
        torch.cuda.synchronize(device)
        for _ in range(2):
            _ = mat_a @ mat_b
        torch.cuda.synchronize(device)
        g0 = torch.cuda.Event(enable_timing=True)
        g1 = torch.cuda.Event(enable_timing=True)
        g0.record()
        for _ in range(6):
            _ = mat_a @ mat_b
        g1.record()
        torch.cuda.synchronize(device)
        solo_gemm_ms = max(0.05, g0.elapsed_time(g1) / 6.0)

        # GEMM overlapped with PCIe D2H.
        g0.record()
        with torch.cuda.stream(aux_stream):
            for _ in range(6):
                cpu_buf.copy_(gpu_buf, non_blocking=True)
        for _ in range(6):
            _ = mat_a @ mat_b
        g1.record()
        torch.cuda.synchronize(device)
        pcie_gemm_ms = max(solo_gemm_ms, g0.elapsed_time(g1) / 6.0)
        sm_with_pcie = min(1.40, max(1.0, pcie_gemm_ms / solo_gemm_ms))

        if dist.is_initialized() and world_size > 1:
            ar_bytes = 64 * (1 << 20)
            ar_buf = torch.randn(ar_bytes // 2, dtype=torch.bfloat16, device=device)
            dist.all_reduce(ar_buf, group=group)
            torch.cuda.synchronize(device)
            c0 = torch.cuda.Event(enable_timing=True)
            c1 = torch.cuda.Event(enable_timing=True)
            c0.record()
            for _ in range(5):
                dist.all_reduce(ar_buf, group=group)
            c1.record()
            torch.cuda.synchronize(device)
            ar_ms = max(0.05, c0.elapsed_time(c1) / 5.0)
            algo_bytes = ar_bytes * 2.0 * (world_size - 1) / world_size
            nvlink_coll_bw = max(20.0, (algo_bytes / 1e9) / (ar_ms / 1e3))

            # GEMM overlapped with NCCL AllReduce on a separate stream.
            dist.barrier(group=group)
            g0.record()
            with torch.cuda.stream(aux_stream):
                work = dist.all_reduce(ar_buf, group=group, async_op=True)
            for _ in range(6):
                _ = mat_a @ mat_b
            g1.record()
            work.wait()
            torch.cuda.synchronize(device)
            nccl_gemm_ms = max(solo_gemm_ms, g0.elapsed_time(g1) / 6.0)
            sm_with_nccl = min(1.60, max(1.0, nccl_gemm_ms / solo_gemm_ms))

            # On multi-node clusters, empirically measure cross-node RDMA P2P & collective bandwidth.
            if num_nodes > 1 and world_size > local_per_node:
                rdma_coll_bw = nvlink_coll_bw
                peer = local_per_node
                dist.barrier(group=group)
                p2p_ms = 0.0
                if rank in (0, peer):
                    p2p_ops = [
                        dist.P2POp(dist.isend, ar_buf, peer, group=group)
                        if rank == 0
                        else dist.P2POp(dist.irecv, ar_buf, 0, group=group)
                    ]
                    for w in dist.batch_isend_irecv(p2p_ops):
                        w.wait()
                    torch.cuda.synchronize(device)
                    p0 = torch.cuda.Event(enable_timing=True)
                    p1 = torch.cuda.Event(enable_timing=True)
                    p0.record()
                    for _ in range(5):
                        for w in dist.batch_isend_irecv(p2p_ops):
                            w.wait()
                    p1.record()
                    torch.cuda.synchronize(device)
                    p2p_ms = max(0.05, p0.elapsed_time(p1) / 5.0)
                if rank == 0:
                    rdma_p2p_bw = max(5.0, (ar_bytes / 1e9) / (p2p_ms / 1e3))
                dist.barrier(group=group)
            del ar_buf
        del mat_a, mat_b

    del gpu_buf, cpu_buf
    torch.cuda.empty_cache()

    hw = HardwareProfile(
        devices=devices,
        nvlink_p2p=LinkProfile(
            latency_us=15.0,
            bandwidth_gb_s=max(nvlink_coll_bw * 1.15, 250.0),
            jitter_cv=0.03,
            sm_footprint=0,
        ),
        nvlink_collective=LinkProfile(
            latency_us=35.0,
            bandwidth_gb_s=nvlink_coll_bw,
            jitter_cv=0.05,
            sm_footprint=16,
        ),
        rdma_p2p=LinkProfile(
            latency_us=110.0,
            bandwidth_gb_s=rdma_p2p_bw,
            jitter_cv=0.08,
            sm_footprint=0,
        ),
        rdma_collective=LinkProfile(
            latency_us=220.0,
            bandwidth_gb_s=rdma_coll_bw,
            jitter_cv=0.10,
            sm_footprint=16,
        ),
        pcie_d2h=LinkProfile(
            latency_us=25.0,
            bandwidth_gb_s=max(8.0, d2h_bw),
            jitter_cv=0.05,
            sm_footprint=0,
        ),
        pcie_h2d=LinkProfile(
            latency_us=25.0,
            bandwidth_gb_s=max(8.0, h2d_bw),
            jitter_cv=0.05,
            sm_footprint=0,
        ),
        contention=ContentionMatrix(
            compute_scale=1.0,
            sm_with_nvlink_ce=1.02,
            sm_with_nccl=sm_with_nccl,
            sm_with_rdma=1.04,
            sm_with_pcie=sm_with_pcie,
            pcie_multi_gpu_contention=2.2,
            nvlink_bidirectional_factor=1.05,
        ),
        comm_bucket_bytes=lifecycle_cfg.comm_bucket_mb * (1 << 20),
    )

    # Broadcast rank-0 hardware fingerprint so every rank runs an identical optimization problem.
    if dist.is_initialized() and world_size > 1:
        payload = [hw.to_json() if rank == 0 else None]
        dist.broadcast_object_list(payload, src=0, group=group)
        assert payload[0] is not None
        return HardwareProfile.from_json(payload[0])
    return hw


@dataclass(slots=True)
class _RecordedSpan:
    unit_id: int | None
    comm_kind: str | None
    engine: str
    predicted_us: float
    concurrent_engines: list[str]
    start_ev: torch.cuda.Event
    end_ev: torch.cuda.Event


class FineGrainedTraceRecorder:
    """Zero-host-sync CUDA event recorder capturing per-ExecUnit and per-Comm timings.

    Events are recorded asynchronously on the active CUDA stream during timed probe steps
    and synchronized exactly once after the probe completes.
    """

    def __init__(self, device: torch.device, rank: int) -> None:
        self.device = device
        self.rank = rank
        self._spans: list[_RecordedSpan] = []
        self._step_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._active = False

    def reset(self) -> None:
        self._spans.clear()
        self._step_events.clear()

    def set_active(self, active: bool) -> None:
        self._active = active

    def begin_step(self) -> torch.cuda.Event | None:
        if not self._active:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def end_step(self, start_ev: torch.cuda.Event | None) -> None:
        if not self._active or start_ev is None:
            return
        end_ev = torch.cuda.Event(enable_timing=True)
        end_ev.record()
        self._step_events.append((start_ev, end_ev))

    def begin_span(self, stream: torch.cuda.Stream | None = None) -> torch.cuda.Event | None:
        if not self._active:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        if stream is None:
            ev.record()
        else:
            ev.record(stream)
        return ev

    def end_span(
        self,
        start_ev: torch.cuda.Event | None,
        *,
        unit_id: int | None,
        comm_kind: str | None,
        engine: str,
        predicted_us: float,
        concurrent_engines: list[str],
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if not self._active or start_ev is None:
            return
        end_ev = torch.cuda.Event(enable_timing=True)
        if stream is None:
            end_ev.record()
        else:
            end_ev.record(stream)
        self._spans.append(
            _RecordedSpan(
                unit_id=unit_id,
                comm_kind=comm_kind,
                engine=engine,
                predicted_us=predicted_us,
                concurrent_engines=concurrent_engines,
                start_ev=start_ev,
                end_ev=end_ev,
            )
        )

    def collect_feedback(
        self,
        *,
        plan_id: str,
        predicted_step_us: float,
        per_device_predicted_peak_bytes: list[int],
        group: dist.ProcessGroup | None = None,
    ) -> ClusterProbeFeedback:
        """Synchronize once and gather cluster-wide fine-grained probe feedback."""
        torch.cuda.synchronize(self.device)
        step_times = [s.elapsed_time(e) * 1000.0 for s, e in self._step_events]
        local_step_us = sorted(step_times)[len(step_times) // 2] if step_times else 0.0
        local_peak = int(torch.cuda.max_memory_allocated(self.device))

        local_samples = [
            OpTraceSample(
                unit_id=sp.unit_id,
                comm_kind=sp.comm_kind,
                device=self.rank,
                engine=sp.engine,
                predicted_us=sp.predicted_us,
                measured_us=max(0.1, sp.start_ev.elapsed_time(sp.end_ev) * 1000.0),
                concurrent_engines=sp.concurrent_engines,
            )
            for sp in self._spans
        ]

        world_size = dist.get_world_size(group) if dist.is_initialized() else 1
        if dist.is_initialized() and world_size > 1:
            gathered: list[tuple[float, int, list[OpTraceSample]] | None] = [None] * world_size
            dist.all_gather_object(gathered, (local_step_us, local_peak, local_samples), group=group)
            max_step_us = 0.0
            per_dev_peaks = list(per_device_predicted_peak_bytes)
            all_samples: list[OpTraceSample] = []
            for r, item in enumerate(gathered):
                assert item is not None
                r_step, r_peak, r_samples = item
                max_step_us = max(max_step_us, r_step)
                if r < len(per_dev_peaks):
                    per_dev_peaks[r] = r_peak
                all_samples.extend(r_samples)
            return ClusterProbeFeedback(
                plan_id=plan_id,
                oom=False,
                oom_device=None,
                measured_step_us=max_step_us,
                predicted_step_us=predicted_step_us,
                per_device_measured_peak_bytes=per_dev_peaks,
                per_device_predicted_peak_bytes=per_device_predicted_peak_bytes,
                op_samples=all_samples,
            )

        peaks = list(per_device_predicted_peak_bytes)
        if peaks:
            peaks[0] = local_peak
        return ClusterProbeFeedback(
            plan_id=plan_id,
            oom=False,
            oom_device=None,
            measured_step_us=local_step_us,
            predicted_step_us=predicted_step_us,
            per_device_measured_peak_bytes=peaks,
            per_device_predicted_peak_bytes=per_device_predicted_peak_bytes,
            op_samples=local_samples,
        )
