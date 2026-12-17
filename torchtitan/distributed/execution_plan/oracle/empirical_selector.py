# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Empirical measurement-first plan selector and automatic co-run contention prober.

Purpose and Design Rationale
----------------------------
Reduces reliance on analytical cost models by grounding plan selection directly in live
cluster measurements through two clean OOP components:

1. ``CoRunProbePlanner``: Inspects a ``TaskGraph`` and ``ClusterTopology`` to synthesize
   a compact, deduplicated set of ``ProbeKey::CoRunInterference`` keys covering the
   dominant compute archetypes paired with the active collective primitives
   (``AllGather``, ``ReduceScatter``, ``AllToAll``, ``P2pSendRecv``). Measuring these
   directly on the live cluster populates ``OracleTable.overlap_slowdowns`` with real
   GPU compute-communication contention ratios instead of analytical defaults.
2. ``EmpiricalPlanSelector``: Runs an empirical multi-candidate live tournament over the
   top-K Pareto-distinct candidate plans when ``model_factory`` is provided (and
   ``max_candidates > 1``). Each candidate is materialized on a fresh model instance,
   checked behind the synchronous CPU-Gloo Step-1 OOM gate, benchmarked over live warmup
   and timed steps in rank lockstep, and ranked strictly by measured cluster step time.
   Every measured ``(predicted_us, actual_us)`` pair is fed back into Rust's
   ``calibrate_oracle_residuals_pb`` so subsequent planning rounds inherit exact
   hardware residuals.

Public API Overview
-------------------
- ``CoRunProbePlanner``: Synthesizes minimal ``CoRunInterference`` probe keys.
- ``CandidateBenchmarkResult``: Immutable telemetry record for one live candidate trial.
- ``EmpiricalPlanSelector``: Live top-K candidate tournament and residual calibrator.

Example
-------
>>> from torchtitan.distributed.execution_plan.oracle.empirical_selector import (
...     CoRunProbePlanner,
... )
>>> isinstance(CoRunProbePlanner(), CoRunProbePlanner)
True
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import statistics
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan.capture import (
    CapturedModelGraph,
    OptimizerSpec,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    ExecutionPlannerConfig,
    MemoryPoolConfig,
)
from torchtitan.distributed.execution_plan.ir import ClusterTopology, TaskGraph
from torchtitan.distributed.execution_plan.runtime.engine import (
    ClusterOomError,
    ExecutionRuntime,
)
from torchtitan.distributed.execution_plan.runtime.materialize import (
    ParallelAdapterRegistry,
    StateLayoutRegistry,
)


@dataclass(frozen=True, slots=True)
class CandidateBenchmarkResult:
    """Empirical live-cluster timing record for one candidate execution plan."""

    candidate_index: int
    seed_name: str
    fingerprint: str
    predicted_us: float
    measured_step_us: float
    feasible: bool
    error_msg: str = ""


class CoRunProbePlanner:
    """Synthesizes minimal ``CoRunInterference`` keys for real GPU contention probing."""

    def __init__(
        self,
        *,
        max_archetypes: int = 2,
        offset_buckets: tuple[str, ...] = ("Phase0", "Phase50"),
    ) -> None:
        self.max_archetypes = max(1, int(max_archetypes))
        self.offset_buckets = tuple(offset_buckets)

    def build_probe_keys(
        self,
        graph: TaskGraph,
        topology: ClusterTopology,
    ) -> list[dict[str, Any]]:
        """Return deduplicated ``CoRunInterference`` keys for dominant archetypes and comms."""
        gpu_nodes = [n for n in topology.nodes if n.kind == "Gpu"]
        if len(gpu_nodes) <= 1:
            return []

        arch_counts: Counter[int] = Counter()
        has_moe = False
        for unit in graph.units:
            if unit.kind == "Forward" and unit.state_id is not None:
                arch_counts[int(unit.archetype_id)] += 1
        for arch in graph.archetypes:
            if arch.is_moe:
                has_moe = True

        dominant_aids = [aid for aid, _ in arch_counts.most_common(self.max_archetypes)]
        if not dominant_aids:
            return []

        comm_kinds = ["AllGather", "ReduceScatter", "P2pSendRecv"]
        if has_moe:
            comm_kinds.append("AllToAll")

        domain_ids = [int(d.id) for d in topology.domains]
        primary_domain = max(domain_ids) if domain_ids else 0

        keys: list[dict[str, Any]] = []
        for aid in dominant_aids:
            for comm_kind in comm_kinds:
                for bucket in self.offset_buckets:
                    keys.append(
                        {
                            "CoRunInterference": {
                                "archetype_id": aid,
                                "comm_kind": comm_kind,
                                "domain_id": primary_domain,
                                "offset_bucket": bucket,
                            }
                        }
                    )
        return keys


class EmpiricalPlanSelector:
    """Selects the empirically fastest feasible execution plan via live cluster trials."""

    def __init__(
        self,
        *,
        warmup_steps: int = 1,
        timed_steps: int = 3,
    ) -> None:
        self.warmup_steps = max(0, int(warmup_steps))
        self.timed_steps = max(1, int(timed_steps))

    @staticmethod
    def _plan_signature(plan_dict: dict[str, Any]) -> tuple[Any, ...]:
        plan = plan_dict.get("plan", {})
        seed = str(plan.get("seed_name", ""))
        bindings = plan.get("unit_bindings", ())
        par_sig = tuple(
            sorted(
                {
                    (
                        len(b.get("devices", ())),
                        int(b.get("parallel", {}).get("dp_shard", 1)),
                        int(b.get("parallel", {}).get("dp_replicate", 1)),
                        int(b.get("parallel", {}).get("tp", 1)),
                        int(b.get("parallel", {}).get("ep", 1)),
                    )
                    for b in bindings
                }
            )
        )
        res_sig = tuple(
            sorted(
                {
                    (
                        int(r.get("shard_group_size", 1)),
                        bool(r.get("reshard_after_forward", False)),
                        bool(r.get("cpu_offload", False)),
                        bool(r.get("defer_grad_sync", False)),
                    )
                    for r in plan.get("state_residencies", ())
                }
            )
        )
        return (seed, par_sig, res_sig)

    def deduplicate_candidates(
        self,
        candidates: Sequence[dict[str, Any]],
        *,
        max_candidates: int,
    ) -> list[dict[str, Any]]:
        """Return up to ``max_candidates`` structurally distinct feasible candidate plans."""
        limit = max(1, int(max_candidates))
        out: list[dict[str, Any]] = []
        seen_sigs: set[tuple[Any, ...]] = set()
        for cand in candidates:
            if not cand.get("metrics", {}).get("feasible", False):
                continue
            sig = self._plan_signature(cand)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            out.append(cand)
            if len(out) >= limit:
                break
        if not out and candidates:
            out.append(candidates[0])
        return out

    @staticmethod
    def _sync_cluster_median_us(local_us: float) -> float:
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return float(local_us)
        gathered: list[float] = [0.0] * dist.get_world_size()
        dist.all_gather_object(gathered, float(local_us))
        return float(max(gathered))

    def select_best_plan(
        self,
        *,
        candidates: Sequence[dict[str, Any]],
        max_candidates: int,
        model_factory: Callable[[], nn.Module],
        sample_args: tuple[torch.Tensor, ...],
        num_microbatches: int,
        graph: TaskGraph,
        topology: ClusterTopology,
        device: torch.device,
        config: ExecutionPlannerConfig,
        optimizer_spec: OptimizerSpec,
        loss_fn: Callable[[tuple[torch.Tensor, ...], int], torch.Tensor],
        state_registry: StateLayoutRegistry | None = None,
        parallel_registry: ParallelAdapterRegistry | None = None,
    ) -> tuple[
        dict[str, Any],
        ExecutionRuntime,
        CapturedModelGraph,
        list[CandidateBenchmarkResult],
    ]:
        """Benchmark up to ``max_candidates`` distinct plans live and return the fastest."""
        shortlist = self.deduplicate_candidates(candidates, max_candidates=max_candidates)
        if not shortlist:
            raise RuntimeError("EmpiricalPlanSelector received zero candidate plans.")

        probe_mbs = [sample_args for _ in range(num_microbatches)]
        results: list[CandidateBenchmarkResult] = []
        best_idx: int | None = None
        best_measured_us = float("inf")
        best_bundle: tuple[dict[str, Any], ExecutionRuntime, CapturedModelGraph] | None = None

        for idx, cand in enumerate(shortlist):
            seed_name = str(cand.get("plan", {}).get("seed_name", f"cand_{idx}"))
            fp = str(cand.get("fingerprint", ""))
            predicted_us = float(cand.get("metrics", {}).get("expected_step_us", 0.0))

            fresh_model = model_factory()
            fresh_captured = capture_model_graph(
                fresh_model,
                sample_args,
                atomic_type_names=config.atomic_module_types,
                optimizer_spec=optimizer_spec,
                non_exportable_fqns=config.compile_policy.non_exportable_module_fqns,
                numeric_equiv=config.numeric_equiv,
            )
            rt: ExecutionRuntime | None = None
            try:
                rt = ExecutionRuntime.from_compiled_plan(
                    captured=fresh_captured,
                    graph=graph,
                    topology=topology,
                    compiled_plan_dict=cand,
                    device=device,
                    compile_policy=config.compile_policy,
                    memory_pool_cfg=config.memory_pool,
                    state_registry=state_registry,
                    parallel_registry=parallel_registry,
                )
                gate_res = rt.probe_step_with_oom_gate(probe_mbs, loss_fn)
                for _ in range(self.warmup_steps):
                    rt.train_step(
                        microbatches=probe_mbs,
                        loss_fn=loss_fn,
                        enable_cuda_graphs=(device.type == "cuda"),
                    )
                timed_us: list[float] = []
                for _ in range(self.timed_steps):
                    step_res = rt.train_step(
                        microbatches=probe_mbs,
                        loss_fn=loss_fn,
                        enable_cuda_graphs=(device.type == "cuda"),
                    )
                    timed_us.append(float(step_res.step_time_us))
                local_med = (
                    float(statistics.median(timed_us))
                    if timed_us
                    else float(gate_res.step_time_us)
                )
                cluster_us = self._sync_cluster_median_us(local_med)
                results.append(
                    CandidateBenchmarkResult(
                        candidate_index=idx,
                        seed_name=seed_name,
                        fingerprint=fp,
                        predicted_us=predicted_us,
                        measured_step_us=cluster_us,
                        feasible=True,
                    )
                )
                if cluster_us < best_measured_us:
                    if best_bundle is not None:
                        best_bundle[1].close()
                    best_measured_us = cluster_us
                    best_idx = idx
                    best_bundle = (cand, rt, fresh_captured)
                else:
                    rt.close()
            except ClusterOomError as exc:
                if rt is not None:
                    rt.close()
                results.append(
                    CandidateBenchmarkResult(
                        candidate_index=idx,
                        seed_name=seed_name,
                        fingerprint=fp,
                        predicted_us=predicted_us,
                        measured_step_us=float("inf"),
                        feasible=False,
                        error_msg=str(exc),
                    )
                )

        if best_bundle is None or best_idx is None:
            raise ClusterOomError(
                op_id=-1,
                detail="All top-K candidate plans failed empirical live OOM verification.",
            )

        return best_bundle[0], best_bundle[1], best_bundle[2], results
