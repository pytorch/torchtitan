# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Actionable Stage-1 to Stage-2 optimization and hotspot diagnostic report.

Purpose and Design Rationale
----------------------------
Bridges Stage-1 full-automatic optimization and Stage-2 surgical manual kernel
refinement: after planning (and optional live runtime telemetry), produces a structured
``OptimizationReport`` ranking every model archetype and component role by compute share,
showing active Stage-1/Stage-2 kernel backends, and printing exact ``@register_kernel``
injection targets for the top latency hotspots.

Public API Overview
-------------------
- ``HotspotEntry``: Frozen per-archetype latency and kernel-backend summary row.
- ``OptimizationReport``: Structured Stage-1/Stage-2 diagnostic summary with
  ``format_text()`` rendering.
- ``build_optimization_report``: Build an ``OptimizationReport`` from a planned runtime.

Example
-------
>>> from torchtitan.distributed.execution_plan.compiler.hotspot_report import (
...     HotspotEntry, OptimizationReport,
... )
>>> rep = OptimizationReport(
...     winner_seed="ddp",
...     expected_step_us=1000.0,
...     predicted_peak_hbm_gb=12.5,
...     predicted_bubble_pct=1.0,
...     predicted_exposed_comm_pct=0.5,
...     kernel_benchmarks=(),
...     hotspots=(
...         HotspotEntry(
...             archetype_id=0,
...             archetype_name="DecoderLayer",
...             role="transformer_layer",
...             num_instances=16,
...             estimated_compute_us=850.0,
...             share_of_step_pct=85.0,
...             active_kernel_backend="inductor",
...             recommended_override_target="role=ComponentRole.TRANSFORMER_LAYER",
...             parallel_summary="dp=8,tp=1,ep=1",
...             remat_mode="none",
...         ),
...     ),
... )
>>> "DecoderLayer" in rep.format_text()
True
"""

from dataclasses import dataclass
from typing import Any

from torchtitan.distributed.execution_plan.annotations import get_component_spec
from torchtitan.distributed.execution_plan.compiler.kernel_backends import (
    KernelBackendStatus,
)
from torchtitan.distributed.execution_plan.compiler.kernel_registry import (
    KernelBenchmarkResult,
)
from torchtitan.distributed.execution_plan.precision import PrecisionPolicyReport


@dataclass(frozen=True, slots=True)
class HotspotEntry:
    """Per-archetype compute share and Stage-2 kernel override target."""

    archetype_id: int
    archetype_name: str
    role: str
    num_instances: int
    estimated_compute_us: float
    share_of_step_pct: float
    active_kernel_backend: str
    recommended_override_target: str
    parallel_summary: str
    remat_mode: str


@dataclass(frozen=True, slots=True)
class CommProbeEntry:
    """One empirical intra-node or multi-node collective/P2P probe from ``OracleTable``."""

    comm_kind: str
    domain_id: int
    group_size: int
    nbytes: int
    mean_us: float
    algbw_gbs: float


@dataclass(frozen=True, slots=True)
class CoRunEntry:
    """One empirical compute-communication co-execution interference measurement."""

    comm_kind: str
    domain_id: int
    group_size: int
    phase: str
    compute_slowdown: float
    comm_slowdown: float


@dataclass(frozen=True, slots=True)
class OptimizationReport:
    """Structured Stage-1 diagnostic report guiding optional Stage-2 manual kernel work."""

    winner_seed: str
    expected_step_us: float
    predicted_peak_hbm_gb: float
    predicted_bubble_pct: float
    predicted_exposed_comm_pct: float
    kernel_benchmarks: tuple[KernelBenchmarkResult, ...]
    hotspots: tuple[HotspotEntry, ...]
    external_kernel_backends: tuple[KernelBackendStatus, ...] = ()
    precision_report: PrecisionPolicyReport | None = None
    selected_num_microbatches: int | None = None
    selected_microbatch_size: int | None = None
    comm_probes: tuple[CommProbeEntry, ...] = ()
    corun_interference: tuple[CoRunEntry, ...] = ()

    def format_text(self, *, top_k: int = 8) -> str:
        """Render a concise plain-text report suitable for terminals and logs."""
        lines = [
            f"ExecutionPlan Optimization Report (winner={self.winner_seed})",
            (
                f"  expected_step={self.expected_step_us / 1000.0:.2f} ms | "
                f"peak_hbm={self.predicted_peak_hbm_gb:.2f} GB | "
                f"bubble={self.predicted_bubble_pct:.2f}% | "
                f"exposed_comm={self.predicted_exposed_comm_pct:.2f}%"
            ),
        ]
        if self.selected_num_microbatches is not None and self.selected_microbatch_size is not None:
            lines.append(
                f"  Microbatch Config: M={self.selected_num_microbatches}, "
                f"mb_bsz={self.selected_microbatch_size}"
            )
        if self.precision_report is not None:
            pr = self.precision_report
            lines.append(
                f"  PrecisionPolicy ({pr.policy_name}, default={pr.default_mode}): "
                f"fp8={len(pr.fp8_modules)} modules, "
                f"fp32_protected={len(pr.fp32_modules)} modules, "
                f"bf16_protected={len(pr.protected_bf16_modules)} modules"
            )
        if self.external_kernel_backends:
            avail_parts = [
                f"{st.name}({'active' if st.active else 'available'}: {st.detail})"
                for st in self.external_kernel_backends
                if st.available
            ]
            if avail_parts:
                lines.append("  External Kernel Backends: " + ", ".join(avail_parts))
        if self.kernel_benchmarks:
            lines.append("  Stage-2 Kernel Benchmarks:")
            for b in self.kernel_benchmarks:
                if b.default_us is not None and b.override_us is not None:
                    lines.append(
                        f"    {b.module_fqn}: {b.override_name} "
                        f"({b.override_us:.1f} us vs default {b.default_us:.1f} us, "
                        f"{b.speedup:.2f}x) -> selected={b.selected}"
                    )
                else:
                    lines.append(f"    {b.module_fqn}: selected={b.selected}")
        lines.append("  Top Compute Hotspots (Stage-2 Manual Kernel Targets):")
        for h in self.hotspots[: max(1, top_k)]:
            lines.append(
                f"    [{h.share_of_step_pct:5.1f}%] {h.archetype_name} "
                f"(x{h.num_instances}, {h.estimated_compute_us / 1000.0:.2f} ms, "
                f"backend={h.active_kernel_backend}, {h.parallel_summary}, remat={h.remat_mode}) "
                f"-> @register_kernel({h.recommended_override_target})"
            )
        if self.comm_probes:
            lines.append("  Empirical Cluster Communication Probes (MeasurementOracle):")
            for cp in self.comm_probes[:16]:
                dom_label = "cross-node" if cp.domain_id == 0 else f"domain{cp.domain_id}"
                lines.append(
                    f"    {cp.comm_kind:13s} ({dom_label}, g={cp.group_size:2d}, "
                    f"{cp.nbytes / 1e6:7.2f} MB): {cp.mean_us / 1e3:7.3f} ms | "
                    f"algbw={cp.algbw_gbs:6.2f} GB/s"
                )
        if self.corun_interference:
            lines.append("  Empirical Compute-Comm Co-Run Interference:")
            for cr in self.corun_interference[:8]:
                dom_label = "cross-node" if cr.domain_id == 0 else f"domain{cr.domain_id}"
                lines.append(
                    f"    {cr.comm_kind:13s} ({dom_label}, g={cr.group_size:2d}, {cr.phase}): "
                    f"comp_slowdown={cr.compute_slowdown:.3f}x, comm_slowdown={cr.comm_slowdown:.3f}x"
                )
        return "\n".join(lines)


def build_optimization_report(
    planned: Any,
    *,
    kernel_benchmarks: tuple[KernelBenchmarkResult, ...] = (),
) -> OptimizationReport:
    """Construct an ``OptimizationReport`` from a ``PlannedExecution`` bundle."""
    compiled = planned.compiled_plan
    plan = compiled.get("plan", {})
    metrics = compiled.get("metrics", {})
    bottleneck = metrics.get("bottleneck", {})
    graph = planned.graph
    oracle_records = (
        planned.oracle_table.records if planned.oracle_table is not None else ()
    )

    expected_step_us = float(metrics.get("expected_step_us", 0.0))
    peak_bytes = float(bottleneck.get("memory_peak_bytes", 0.0))
    bubble_pct = float(bottleneck.get("bubble_fraction", 0.0)) * 100.0
    exposed_comm_us = float(bottleneck.get("exposed_comm_us", 0.0))
    exposed_comm_pct = (
        (exposed_comm_us / expected_step_us) * 100.0 if expected_step_us > 0.0 else 0.0
    )

    unit_bindings = plan.get("unit_bindings", [])
    value_lifecycles = plan.get("value_lifecycles", [])
    num_mbs = max(1, int(graph.wave.num_microbatches))

    arch_time_us: dict[int, float] = {}
    arch_instances: dict[int, int] = {}
    arch_sample_uid: dict[int, int] = {}
    unit_to_arch: dict[int, int] = {}
    for u in graph.units:
        aid = int(u.archetype_id)
        unit_to_arch[int(u.id)] = aid
        if u.kind == "Forward":
            arch_instances[aid] = arch_instances.get(aid, 0) + 1
            arch_sample_uid.setdefault(aid, int(u.id))
            arch_time_us.setdefault(aid, 0.0)

    # Prefer exact simulated compute spans from the winning plan's compiled timeline so
    # hotspot shares reflect the winning parallel/remat/recompute configuration directly.
    timeline = compiled.get("timeline", ())
    timeline_matched = False
    if timeline:
        all_devs: set[int] = set()
        for op in timeline:
            for d in op.get("devices", ()):
                all_devs.add(int(d))
        num_devices = max(1, len(all_devs))
        for op in timeline:
            kind = op.get("kind")
            if not isinstance(kind, dict) or "ExecUnit" not in kind:
                continue
            exec_info = kind["ExecUnit"]
            uid = int(exec_info.get("unit_id", -1))
            aid = unit_to_arch.get(uid)
            if aid is None:
                continue
            dur_us = max(0.0, float(op.get("end_us", 0.0)) - float(op.get("start_us", 0.0)))
            dev_weight = float(max(1, len(op.get("devices", ())))) / float(num_devices)
            arch_time_us[aid] = arch_time_us.get(aid, 0.0) + dur_us * dev_weight
            timeline_matched = True

    if not timeline_matched:
        # Fallback when a synthetic/unit-test plan omits timeline ops: index oracle records
        # using representative non-zero latencies per (archetype_id, unit_kind).
        time_by_arch_kind: dict[tuple[int, str], float] = {}
        for rec in oracle_records:
            raw_key = rec.key
            block_key = (
                (raw_key.get("BlockExec") or raw_key.get("Block"))
                if isinstance(raw_key, dict)
                else None
            )
            if not isinstance(block_key, dict):
                continue
            aid_raw = block_key.get("archetype_id")
            ukind_raw = block_key.get("kind") or block_key.get("unit_kind")
            if aid_raw is None or ukind_raw is None:
                continue
            mean_us = float(
                rec.latency.mean_us
                if hasattr(rec, "latency") and hasattr(rec.latency, "mean_us")
                else 0.0
            )
            if mean_us <= 0.0:
                continue
            key = (int(aid_raw), str(ukind_raw))
            if key not in time_by_arch_kind or mean_us > time_by_arch_kind[key]:
                time_by_arch_kind[key] = mean_us
        for u in graph.units:
            aid = int(u.archetype_id)
            kind_str = str(u.kind)
            est_single = time_by_arch_kind.get((aid, kind_str), 0.0)
            if est_single <= 0.0 and kind_str == "BackwardInput":
                est_single = time_by_arch_kind.get((aid, "BackwardCombined"), 0.0)
            arch_time_us[aid] = arch_time_us.get(aid, 0.0) + est_single * float(num_mbs)

    total_est_us = sum(arch_time_us.values())
    denom_us = max(total_est_us, expected_step_us, 1.0)

    arch_by_id = {int(a.id): a for a in graph.archetypes}
    hotspots: list[HotspotEntry] = []
    for aid, comp_us in sorted(arch_time_us.items(), key=lambda kv: -kv[1]):
        arch = arch_by_id.get(aid)
        arch_name = str(arch.name) if arch is not None else f"archetype_{aid}"
        sample_uid = arch_sample_uid.get(aid, 0)
        sample_fqn = graph.units[sample_uid].fqn if sample_uid < len(graph.units) else ""
        mod = planned.captured.fqn_to_module.get(sample_fqn)
        if mod is None:
            for st in planned.captured.steps:
                if int(st.archetype_id) == aid:
                    mod = st.module
                    break
        spec = get_component_spec(mod) if mod is not None else None
        role_str = spec.role.value if spec is not None else ("moe_layer" if (arch and arch.is_moe) else "block")

        backend = "inductor"
        if mod is not None:
            explicit_backend = getattr(mod, "_ep_kernel_backend", None)
            if isinstance(explicit_backend, str) and explicit_backend:
                backend = explicit_backend
            else:
                for sub in mod.modules():
                    sub_backend = getattr(sub, "_ep_kernel_backend", None)
                    if isinstance(sub_backend, str) and sub_backend:
                        backend = sub_backend
                        break
                    if getattr(sub, "_ep_sharded_experts", False):
                        backend = "inductor+grouped_mm_ep"

        binding = unit_bindings[sample_uid] if sample_uid < len(unit_bindings) else {}
        p = binding.get("parallel", {})
        par_summary = (
            f"dp={p.get('dp_shard', 1)}x{p.get('dp_replicate', 1)},"
            f"tp={p.get('tp', 1)},cp={p.get('cp', 1)},ep={p.get('ep', 1)}"
        )
        remat_mode = "none"
        if sample_uid < len(graph.units) and graph.units[sample_uid].outputs:
            out_vid = int(graph.units[sample_uid].outputs[0])
            if out_vid < len(value_lifecycles):
                lc = value_lifecycles[out_vid]
                if isinstance(lc, str):
                    remat_mode = "full" if lc == "Recompute" else "none"
                elif isinstance(lc, dict):
                    if "SelectiveRemat" in lc:
                        remat_mode = str(lc["SelectiveRemat"].get("mode", "selective"))
                    elif "BubbleRemat" in lc:
                        remat_mode = str(lc["BubbleRemat"].get("mode", "bubble_remat"))

        if spec is not None:
            target_hint = f"role=ComponentRole.{spec.role.name}"
        elif arch is not None and arch.is_moe:
            target_hint = "role=ComponentRole.MOE_EXPERTS"
        else:
            target_hint = f"matcher=lambda m: type(m).__name__ == {arch_name!r}"

        hotspots.append(
            HotspotEntry(
                archetype_id=aid,
                archetype_name=arch_name,
                role=role_str,
                num_instances=arch_instances.get(aid, 0),
                estimated_compute_us=comp_us,
                share_of_step_pct=(comp_us / denom_us) * 100.0,
                active_kernel_backend=backend,
                recommended_override_target=target_hint,
                parallel_summary=par_summary,
                remat_mode=remat_mode,
            )
        )

    comm_probes: list[CommProbeEntry] = []
    corun_entries: list[CoRunEntry] = []
    for rec in oracle_records:
        raw_key = rec.key
        if not isinstance(raw_key, dict):
            continue
        ct = raw_key.get("CommTransfer")
        if isinstance(ct, dict):
            mean_us = float(getattr(rec.latency, "mean_us", 0.0))
            nbytes = int(ct.get("nbytes_bucket", 0))
            if mean_us > 0.0 and nbytes > 0:
                algbw = (float(nbytes) / (mean_us * 1e-6)) / 1e9
                comm_probes.append(
                    CommProbeEntry(
                        comm_kind=str(ct.get("comm_kind", "?")),
                        domain_id=int(ct.get("domain_id", 0)),
                        group_size=int(ct.get("group_size", 1)),
                        nbytes=nbytes,
                        mean_us=mean_us,
                        algbw_gbs=round(algbw, 2),
                    )
                )
        cr = raw_key.get("CoRunInterference")
        if isinstance(cr, dict):
            corun_entries.append(
                CoRunEntry(
                    comm_kind=str(cr.get("comm_kind", "?")),
                    domain_id=int(cr.get("domain_id", 0)),
                    group_size=int(cr.get("group_size", 1)),
                    phase=str(cr.get("phase", "?")),
                    compute_slowdown=float(getattr(rec, "compute_slowdown", 1.0)),
                    comm_slowdown=float(getattr(rec, "comm_slowdown", 1.0)),
                )
            )
    comm_probes.sort(key=lambda e: (e.domain_id, -e.group_size, -e.nbytes, e.comm_kind))

    return OptimizationReport(
        winner_seed=str(plan.get("seed_name", "unknown")),
        expected_step_us=expected_step_us,
        predicted_peak_hbm_gb=peak_bytes / 1e9,
        predicted_bubble_pct=bubble_pct,
        predicted_exposed_comm_pct=exposed_comm_pct,
        kernel_benchmarks=tuple(kernel_benchmarks),
        hotspots=tuple(hotspots),
        external_kernel_backends=tuple(getattr(planned, "external_kernel_statuses", ())),
        precision_report=getattr(planned, "precision_report", None),
        selected_num_microbatches=getattr(planned, "selected_num_microbatches", None),
        selected_microbatch_size=getattr(planned, "selected_microbatch_size", None),
        comm_probes=tuple(comm_probes),
        corun_interference=tuple(corun_entries),
    )
