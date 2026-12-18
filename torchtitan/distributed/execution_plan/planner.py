# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Top-level ExecutionPlanner orchestrating Steps 1 through 6 end-to-end.

Purpose and Design Rationale
----------------------------
Connects every layer of TorchTitan's execution compiler into a single clean entry point:
1. **Early Static Cache Lookup**: Computes ``StaticPlanCacheKey`` from model structure,
   shape bucket, optimizer spec, and cluster hardware fingerprint (`<0.5s` hit with zero
   GPU probing).
2. **Zero-GPU Meta FX Capture**: Traces the model via ``capture_model_graph`` and lowers
   it to a parallelism-agnostic symbolic ``TaskGraph``.
3. **Topology Discovery**: Discovers the physical ``ClusterTopology`` graph.
4. **O(1) Streaming Real Activation Capture & Batch-Lazy Oracle Loop**: Captures real
   intermediate activations layer-by-layer to host RAM via
   ``stream_capture_real_activations``, queries Rust ``collect_seed_missing_probes`` ->
   GPU ``MeasurementOracle.batch_measure`` -> Rust ``optimize_execution_plan`` in a
   wall-clock-budgeted closed loop (measuring ONLY the exact `ProbeKey`s demanded by
   surviving candidates).
5. **Tier-3 Native Verification & OOM Auto-Replan**: Compiles the winner into native
   ``ep_plan_<hash>.so``, executes the unfused Step-1 OOM gate
   (``probe_step_with_oom_gate``), shrinks memory budget and retries on ``ClusterOomError``
   up to ``max_oom_retries``, and feeds real-GPU timing residuals back into Rust's online
   calibrator (``calibrate_oracle_residuals``).
6. **Cache Persistence**: Atomically persists the verified ``CompiledPlan`` and native
   ``.so`` path in ``PlanCacheStore`` and returns the live ``ExecutionRuntime``.

Public API Overview
-------------------
- ``PlannedExecution``: Result bundle holding ``compiled_plan``, ``runtime``, ``graph``,
  ``topology``, ``cache_hit``, and ``search_summary``.
- ``ExecutionPlanner``: Top-level Steps 1-6 compiler orchestrator.
  - ``plan_and_compile(...)``: Execute Steps 1-6 and return ``PlannedExecution``.

Example
-------
>>> from torchtitan.distributed.execution_plan.planner import ExecutionPlanner
>>> from torchtitan.distributed.execution_plan.config import ExecutionPlannerConfig
>>> planner = ExecutionPlanner(ExecutionPlannerConfig())
>>> planner.config.mode
'auto'
"""

import copy
import gc
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan.activation_stream import (
    ActivationSnapshotStore,
    stream_capture_real_activations,
)
from torchtitan.distributed.execution_plan.capture import (
    CapturedModelGraph,
    OptimizerSpec,
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.compiler.kernel_backends import (
    KernelBackendHub,
    KernelBackendStatus,
    get_default_kernel_hub,
)
from torchtitan.distributed.execution_plan.compiler.kernel_registry import (
    ChunkedCrossEntropyLoss,
    KernelBenchmarkResult,
    KernelRegistry,
    get_default_kernel_registry,
)
from torchtitan.distributed.execution_plan.config import ExecutionPlannerConfig, SearchConfig
from torchtitan.distributed.execution_plan.precision import (
    PrecisionPolicy,
    PrecisionPolicyReport,
)
from torchtitan.distributed.execution_plan.ir import (
    ClusterTopology,
    OracleTable,
    TaskGraph,
    load_rust_core,
)
from torchtitan.distributed.execution_plan.oracle.core import MeasurementOracle
from torchtitan.distributed.execution_plan.oracle.empirical_selector import (
    CoRunProbePlanner,
    EmpiricalPlanSelector,
)
from torchtitan.distributed.execution_plan.oracle.probes import ProbeContext
from torchtitan.distributed.execution_plan.plan_cache import (
    PlanCacheStore,
    StaticPlanCacheKey,
)
from torchtitan.distributed.execution_plan.runtime.engine import (
    ClusterOomError,
    ExecutionRuntime,
)
from torchtitan.distributed.execution_plan.runtime.materialize import (
    ParallelAdapterRegistry,
    StateLayoutRegistry,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    auto_install_unified_pool_if_ready,
    unified_pool_slab_bytes,
)
from torchtitan.distributed.execution_plan.schema.codec import load_proto_codec
from torchtitan.distributed.execution_plan.topology_discovery import (
    discover_cluster_topology,
    static_hardware_identity,
)


@dataclass(slots=True)
class PlannedExecution:
    """Compiled native execution plan, live runtime handle, and search telemetry."""

    compiled_plan: dict[str, Any]
    runtime: ExecutionRuntime | None
    captured: CapturedModelGraph
    graph: TaskGraph
    topology: ClusterTopology
    cache_hit: bool
    search_summary: dict[str, Any]
    oracle_table_json: str | None = None
    oracle_table_pb: bytes | None = None
    oracle_table: OracleTable | None = None
    kernel_benchmarks: tuple[KernelBenchmarkResult, ...] = ()
    external_kernel_statuses: tuple[KernelBackendStatus, ...] = ()
    precision_report: PrecisionPolicyReport | None = None
    selected_num_microbatches: int = 1
    selected_microbatch_size: int = 1
    microbatch_search_trials: tuple[dict[str, Any], ...] = ()


def _infer_sample_batch_size(sample_args: tuple[torch.Tensor, ...]) -> int:
    for arg in sample_args:
        if isinstance(arg, torch.Tensor) and arg.ndim >= 1:
            return max(1, int(arg.shape[0]))
    return 1


def _resize_sample_args(
    sample_args: tuple[torch.Tensor, ...],
    orig_bsz: int,
    target_bsz: int,
) -> tuple[torch.Tensor, ...]:
    """Resize batch-leading sample input tensors cleanly for global-batch-invariant microbatch search."""
    if target_bsz == orig_bsz:
        return sample_args
    resized: list[torch.Tensor] = []
    for arg in sample_args:
        if isinstance(arg, torch.Tensor) and arg.ndim >= 1 and int(arg.shape[0]) == orig_bsz:
            if target_bsz < orig_bsz:
                resized.append(arg[:target_bsz].contiguous())
            else:
                reps = (target_bsz + orig_bsz - 1) // orig_bsz
                rep_shape = (reps, *([1] * (arg.ndim - 1)))
                resized.append(arg.repeat(*rep_shape)[:target_bsz].contiguous())
        else:
            resized.append(arg)
    return tuple(resized)


def _enumerate_microbatch_candidates(
    orig_mb_bsz: int,
    orig_num_mbs: int,
    search_cfg: SearchConfig,
) -> list[tuple[int, int]]:
    """Enumerate global-batch-invariant ``(mb_bsz, num_microbatches)`` pairs."""
    if not search_cfg.auto_tune_microbatch and not search_cfg.microbatch_size_candidates:
        return [(orig_mb_bsz, orig_num_mbs)]
    total_local_bsz = max(1, orig_mb_bsz * orig_num_mbs)
    cands: list[tuple[int, int]] = []
    seen: set[int] = set()

    if search_cfg.microbatch_size_candidates:
        raw_bsz = list(search_cfg.microbatch_size_candidates)
        if orig_mb_bsz not in raw_bsz:
            raw_bsz.insert(0, orig_mb_bsz)
        for b in raw_bsz:
            bi = int(b)
            if bi > 0 and bi not in seen and total_local_bsz % bi == 0:
                seen.add(bi)
                cands.append((bi, total_local_bsz // bi))
    else:
        b = 1
        while b <= total_local_bsz:
            if total_local_bsz % b == 0 and b not in seen:
                seen.add(b)
                cands.append((b, total_local_bsz // b))
            b *= 2
        if orig_mb_bsz not in seen and total_local_bsz % orig_mb_bsz == 0:
            cands.append((orig_mb_bsz, orig_num_mbs))

    cands.sort(key=lambda pair: pair[0])
    return cands or [(orig_mb_bsz, orig_num_mbs)]


def _mark_fused_chunked_loss_on_graph(
    captured: CapturedModelGraph,
    graph: TaskGraph,
    loss_fn: Any,
) -> tuple[int | None, int]:
    """Zero out terminal LM-head logit materialization bytes when ChunkedCrossEntropyLoss is active."""
    if not isinstance(loss_fn, ChunkedCrossEntropyLoss):
        return None, 1024
    chunk_size = int(loss_fn.chunk_size)
    fwd_consumed_vids = {
        int(vid)
        for u in graph.units
        if u.kind == "Forward"
        for vid in u.inputs
    }
    val_by_id = {int(v.id): v for v in graph.values}
    for u in reversed(graph.units):
        if u.kind != "Forward" or not u.outputs:
            continue
        if any(int(v) in fwd_consumed_vids for v in u.outputs):
            continue
        mod_u = captured.fqn_to_module.get(u.fqn)
        if isinstance(mod_u, nn.Linear):
            for vid in u.outputs:
                vspec = val_by_id.get(int(vid))
                if vspec is not None:
                    vspec.nbytes = 0
            return int(u.archetype_id), chunk_size
    return None, chunk_size


class ExecutionPlanner:
    """Top-level Steps 1-6 compiler orchestrator for TorchTitan execution plans."""

    def __init__(
        self,
        config: ExecutionPlannerConfig,
        *,
        state_registry: StateLayoutRegistry | None = None,
        parallel_registry: ParallelAdapterRegistry | None = None,
    ) -> None:
        self.config = config
        self.state_registry = state_registry
        self.parallel_registry = parallel_registry
        self.cache_store = (
            PlanCacheStore(config.plan_cache_dir) if config.plan_cache_dir else None
        )

    def _broadcast_json(self, payload: str | None) -> str:
        if not dist.is_initialized() or dist.get_world_size() == 1:
            assert payload is not None
            return payload
        obj = [payload]
        dist.broadcast_object_list(obj, src=0)
        assert isinstance(obj[0], str)
        return obj[0]

    def _broadcast_bytes(self, payload: bytes | None) -> bytes:
        if not dist.is_initialized() or dist.get_world_size() == 1:
            assert payload is not None
            return payload
        obj = [payload]
        dist.broadcast_object_list(obj, src=0)
        assert isinstance(obj[0], (bytes, bytearray))
        return bytes(obj[0])

    def _broadcast_bool(self, value: bool) -> bool:
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return value
        obj = [bool(value)]
        dist.broadcast_object_list(obj, src=0)
        return bool(obj[0])

    def _run_batch_lazy_rust_search(
        self,
        *,
        captured: CapturedModelGraph,
        graph: TaskGraph,
        topology: ClusterTopology,
        sample_args: tuple[torch.Tensor, ...],
        device: torch.device,
        static_hw_id: str,
        mem_scale: float = 1.0,
        enable_gpu_probing: bool = True,
        fused_chunked_loss_archetype_id: int | None = None,
        fused_chunked_loss_chunk_size: int = 1024,
    ) -> tuple[dict[str, Any], MeasurementOracle]:
        core = load_rust_core()
        codec = load_proto_codec()
        rank = dist.get_rank() if dist.is_initialized() else 0
        wall_t0 = time.perf_counter()
        budget_s = float(self.config.oracle.compile_budget_s)

        eff_topo = copy.deepcopy(topology)
        if mem_scale < 1.0:
            for node in eff_topo.nodes:
                if node.kind == "Gpu":
                    node.mem_capacity_bytes = int(node.mem_capacity_bytes * mem_scale)

        max_host_bytes = int(self.config.oracle.max_host_activation_cache_gb * (1024**3))
        if enable_gpu_probing:
            act_store = stream_capture_real_activations(
                captured,
                [sample_args],
                device=device,
                max_host_bytes=max_host_bytes,
            )
        else:
            act_store = ActivationSnapshotStore(max_host_bytes=max_host_bytes)

        # Align the planner's per-GPU HBM budget with the exact physical single-slab capacity
        # when the process-global unified pool is active so compile-time verification never
        # assumes raw device `total_memory` beyond the actual allocatable slab.
        if device.type == "cuda":
            local_slab = unified_pool_slab_bytes(device)
            if local_slab > 0:
                if dist.is_initialized() and dist.get_world_size() > 1:
                    gathered: list[int] = [0] * dist.get_world_size()
                    dist.all_gather_object(gathered, local_slab)
                    positive = [b for b in gathered if b > 0]
                    eff_slab = min(positive) if positive else local_slab
                else:
                    eff_slab = local_slab
                scaled_slab = int(eff_slab * mem_scale)
                for node in eff_topo.nodes:
                    if node.kind == "Gpu":
                        node.mem_capacity_bytes = min(node.mem_capacity_bytes, scaled_slab)

        probe_ctx = ProbeContext(
            captured=captured,
            activations=act_store,
            device=device,
            config=self.config.oracle,
            group=dist.group.WORLD if dist.is_initialized() else None,
            fused_chunked_loss_archetype_id=fused_chunked_loss_archetype_id,
            fused_chunked_loss_chunk_size=fused_chunked_loss_chunk_size,
        )
        oracle = MeasurementOracle(probe_ctx, static_hw_id=static_hw_id)

        graph_pb = codec.encode_task_graph(graph)
        topo_pb = codec.encode_topology(eff_topo)

        # Batch-Lazy probe discovery for initial seed cohort (Rank-0 authoritative, Protobuf wire).
        if enable_gpu_probing:
            if rank == 0:
                missing_pb: bytes | None = core.collect_seed_missing_probes_pb(
                    graph_pb,
                    topo_pb,
                    codec.encode_oracle(oracle.to_oracle_table()),
                    self.config.memory_pool.initial_fragmentation_margin,
                )
            else:
                missing_pb = None
            missing_dicts = codec.decode_missing_probes(self._broadcast_bytes(missing_pb))
            if self.config.search.probe_corun_interference:
                corun_keys = CoRunProbePlanner().build_probe_keys(graph, eff_topo)
                missing_dicts = [*missing_dicts, *corun_keys]
            if missing_dicts:
                oracle.batch_measure(missing_dicts)

        remaining_ms = max(
            500,
            int((budget_s - (time.perf_counter() - wall_t0)) * 1000.0),
        )
        eff_use_seeds = (
            False
            if (self.config.constraints is not None and self.config.constraints.prefer_pure_rewrites)
            else self.config.search.use_seeds
        )
        opts_pb = codec.encode_search_options(
            self.config.search,
            compile_budget_ms=remaining_ms,
            fragmentation_margin=self.config.memory_pool.initial_fragmentation_margin,
            use_seeds=eff_use_seeds,
        )

        if rank == 0:
            opt_pb: bytes | None = core.optimize_execution_plan_pb(
                graph_pb,
                topo_pb,
                codec.encode_oracle(oracle.to_oracle_table()),
                opts_pb,
            )
        else:
            opt_pb = None
        opt_result = codec.decode_optimization_result(self._broadcast_bytes(opt_pb))

        # Up to 2 additional Batch-Lazy rounds when ALNS/rewrites discover new ProbeKeys.
        for _ in range(2):
            next_missing = opt_result.get("missing_probes", [])
            should_probe = self._broadcast_bool(
                enable_gpu_probing
                and bool(next_missing)
                and (time.perf_counter() - wall_t0) < budget_s * 0.85
            )
            if not should_probe:
                break
            oracle.batch_measure(next_missing)
            rem_next = max(500, int((budget_s - (time.perf_counter() - wall_t0)) * 1000.0))
            opts_pb_next = codec.encode_search_options(
                self.config.search,
                compile_budget_ms=rem_next,
                fragmentation_margin=self.config.memory_pool.initial_fragmentation_margin,
                use_seeds=eff_use_seeds,
            )
            if rank == 0:
                opt_pb_next: bytes | None = core.optimize_execution_plan_pb(
                    graph_pb,
                    topo_pb,
                    codec.encode_oracle(oracle.to_oracle_table()),
                    opts_pb_next,
                )
            else:
                opt_pb_next = None
            opt_result = codec.decode_optimization_result(self._broadcast_bytes(opt_pb_next))

        return opt_result, oracle

    def plan_and_compile(
        self,
        *,
        model: nn.Module,
        sample_args: tuple[torch.Tensor, ...],
        num_microbatches: int,
        device: torch.device,
        optimizer_spec: OptimizerSpec | None = None,
        loss_fn: Callable[[tuple[torch.Tensor, ...], int], torch.Tensor] | None = None,
        topology: ClusterTopology | None = None,
        enable_gpu_probing: bool = True,
        model_factory: Callable[[], nn.Module] | None = None,
    ) -> PlannedExecution:
        """Execute Steps 1-6 (Cache -> Capture -> Topology -> Search -> Native Runtime)."""
        if device.type == "cuda":
            auto_install_unified_pool_if_ready(
                hbm_fraction=min(
                    0.88,
                    max(0.10, 1.0 - float(self.config.memory_pool.initial_fragmentation_margin)),
                ),
                cache_dir=self.config.compile_policy.artifact_cache_dir,
                cxx_compiler=self.config.compile_policy.cxx_compiler,
            )
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        opt_spec = optimizer_spec or OptimizerSpec(kind="AdamW")

        # Stage-1 External Kernel Library Hub (FA3/cuDNN SDPA, DeepGEMM, causal_conv1d,
        # FLA, QuACK, Liger) + Stage-2 User KernelRegistry (user overrides always outrank
        # built-in adapters).
        base_kreg: KernelRegistry = (
            self.config.kernel_registry
            if self.config.kernel_registry is not None
            else get_default_kernel_registry()
        )
        effective_kreg = KernelRegistry()
        for ov in base_kreg.list_overrides():
            effective_kreg.register(ov)

        external_kernel_statuses: tuple[KernelBackendStatus, ...] = ()
        if self.config.enable_external_kernels:
            hub: KernelBackendHub = (
                self.config.kernel_hub
                if isinstance(self.config.kernel_hub, KernelBackendHub)
                else get_default_kernel_hub()
            )
            external_kernel_statuses = hub.activate_and_register(
                model,
                effective_kreg,
                device=device,
                register_module_overrides=bool(self.config.external_kernel_module_overrides),
            )

        # Declarative Component-Aware PrecisionPolicy (opt-in FP8 / FP32-protected router).
        precision_report: PrecisionPolicyReport | None = None
        eff_numeric_equiv = self.config.numeric_equiv
        if self.config.precision_policy is not None:
            policy = self.config.precision_policy
            if not isinstance(policy, PrecisionPolicy):
                raise TypeError(
                    f"config.precision_policy must be a PrecisionPolicy, got {type(policy)}."
                )
            precision_report = policy.apply(model)
            if precision_report.has_low_precision:
                eff_numeric_equiv = "ExplicitLowPrecision"
        elif any(
            getattr(m, "_ep_precision_mode", None) == "fp8"
            or type(m).__name__ in ("Fp8Linear", "Fp8GroupedExperts")
            for m in model.modules()
        ):
            eff_numeric_equiv = "ExplicitLowPrecision"

        kernel_benchmarks: tuple[KernelBenchmarkResult, ...] = ()
        if effective_kreg.list_overrides():
            forced_kernels = (
                self.config.constraints.forced_kernels_by_fqn(model)
                if self.config.constraints is not None
                else None
            )
            kernel_benchmarks = tuple(effective_kreg.apply(model, forced_by_fqn=forced_kernels))

        orig_mb_bsz = _infer_sample_batch_size(sample_args)
        mb_candidates = _enumerate_microbatch_candidates(
            orig_mb_bsz,
            num_microbatches,
            self.config.search,
        )

        # Steps 1-2: Zero-GPU FX capture + StaticPlanCacheKey (for baseline candidate first).
        captured = capture_model_graph(
            model,
            sample_args,
            atomic_type_names=self.config.atomic_module_types,
            optimizer_spec=opt_spec,
            non_exportable_fqns=self.config.compile_policy.non_exportable_module_fqns,
            numeric_equiv=eff_numeric_equiv,
        )
        graph = build_task_graph(
            captured,
            num_microbatches=num_microbatches,
            explicit_per_mb_limit=self.config.search.explicit_per_mb_limit,
            split_bw=True,
        )
        fused_lm_head_arch_id, fused_lm_head_chunk_size = _mark_fused_chunked_loss_on_graph(
            captured,
            graph,
            loss_fn,
        )
        topo = topology or discover_cluster_topology(world_size=world_size)
        hw_id = static_hardware_identity(device, world_size)

        static_key = StaticPlanCacheKey.from_static_inputs(
            graph,
            world_size=world_size,
            static_hw_id=hw_id,
            config_dict={
                "search": asdict(self.config.search),
                "memory_pool": asdict(self.config.memory_pool),
                "compile_policy": asdict(self.config.compile_policy),
                "expert_comm_backend": self.config.expert_comm_backend,
                "enable_external_kernels": self.config.enable_external_kernels,
                "precision_policy": (
                    precision_report.cache_key_payload()
                    if precision_report is not None
                    else None
                ),
                "fused_chunked_loss": (
                    (fused_lm_head_arch_id, fused_lm_head_chunk_size)
                    if fused_lm_head_arch_id is not None
                    else None
                ),
                "kernel_overrides": [
                    (b.module_fqn, b.selected) for b in kernel_benchmarks
                ],
                "constraints": (
                    {
                        "allowed_seeds": list(self.config.constraints.allowed_seeds),
                        "forbidden_seeds": list(self.config.constraints.forbidden_seeds),
                        "prefer_pure_rewrites": self.config.constraints.prefer_pure_rewrites,
                    }
                    if self.config.constraints is not None
                    else None
                ),
            },
            optimizer_kind=opt_spec.kind,
        )

        # Early Static Cache Hit (Rank-0 authoritative so all ranks agree cleanly).
        if self.cache_store is not None and self.config.mode in ("auto", "load_only"):
            cached_json: str | None = None
            if rank == 0:
                loaded = self.cache_store.load(static_key)
                cached_json = json.dumps(loaded) if loaded is not None else "null"
            cached = json.loads(self._broadcast_json(cached_json))
            if cached is not None:
                compiled_plan = cached["compiled_plan"]
                cached_m = int(compiled_plan.get("selected_num_microbatches", num_microbatches))
                cached_bsz = int(compiled_plan.get("selected_microbatch_size", orig_mb_bsz))
                if cached_bsz != orig_mb_bsz or cached_m != num_microbatches:
                    cand_args = _resize_sample_args(sample_args, orig_mb_bsz, cached_bsz)
                    captured = capture_model_graph(
                        model,
                        cand_args,
                        atomic_type_names=self.config.atomic_module_types,
                        optimizer_spec=opt_spec,
                        non_exportable_fqns=self.config.compile_policy.non_exportable_module_fqns,
                        numeric_equiv=eff_numeric_equiv,
                    )
                    graph = build_task_graph(
                        captured,
                        num_microbatches=cached_m,
                        explicit_per_mb_limit=self.config.search.explicit_per_mb_limit,
                        split_bw=True,
                    )
                    _mark_fused_chunked_loss_on_graph(captured, graph, loss_fn)
                runtime = ExecutionRuntime.from_compiled_plan(
                    captured=captured,
                    graph=graph,
                    topology=topo,
                    compiled_plan_dict=compiled_plan,
                    device=device,
                    compile_policy=self.config.compile_policy,
                    memory_pool_cfg=self.config.memory_pool,
                    state_registry=self.state_registry,
                    parallel_registry=self.parallel_registry,
                )
                return PlannedExecution(
                    compiled_plan=compiled_plan,
                    runtime=runtime,
                    captured=captured,
                    graph=graph,
                    topology=topo,
                    cache_hit=True,
                    search_summary={
                        "source": "static_cache",
                        "seed_name": compiled_plan["plan"]["seed_name"],
                        "selected_num_microbatches": cached_m,
                        "selected_microbatch_size": cached_bsz,
                    },
                    kernel_benchmarks=kernel_benchmarks,
                    external_kernel_statuses=external_kernel_statuses,
                    precision_report=precision_report,
                    selected_num_microbatches=cached_m,
                    selected_microbatch_size=cached_bsz,
                )
            if self.config.mode == "load_only":
                raise RuntimeError(
                    f"execution_plan.mode='load_only' cache miss for static key {static_key.digest()}."
                )

        # Steps 4-5: Multi-fidelity Batch-Lazy search (optionally joint over global-batch-invariant
        # `(mb_bsz, M)` splits) + Tier-3 unfused OOM verification with retry.
        mem_scale = 1.0
        max_retries = self.config.memory_pool.max_oom_retries
        shrink = self.config.memory_pool.oom_budget_shrink_factor

        for attempt in range(max_retries + 1):
            best_bundle: tuple[
                float,
                int,
                int,
                tuple[torch.Tensor, ...],
                CapturedModelGraph,
                TaskGraph,
                dict[str, Any],
                list[dict[str, Any]],
                OracleTable,
            ] | None = None
            mb_trials: list[dict[str, Any]] = []

            for cand_mb_bsz, cand_m in mb_candidates:
                if cand_mb_bsz == orig_mb_bsz and cand_m == num_microbatches:
                    cand_args = sample_args
                    cand_captured = captured
                    cand_graph = graph
                    cand_fused_arch = fused_lm_head_arch_id
                    cand_fused_chunk = fused_lm_head_chunk_size
                else:
                    cand_args = _resize_sample_args(sample_args, orig_mb_bsz, cand_mb_bsz)
                    cand_captured = capture_model_graph(
                        model,
                        cand_args,
                        atomic_type_names=self.config.atomic_module_types,
                        optimizer_spec=opt_spec,
                        non_exportable_fqns=self.config.compile_policy.non_exportable_module_fqns,
                        numeric_equiv=eff_numeric_equiv,
                    )
                    cand_graph = build_task_graph(
                        cand_captured,
                        num_microbatches=cand_m,
                        explicit_per_mb_limit=self.config.search.explicit_per_mb_limit,
                        split_bw=True,
                    )
                    cand_fused_arch, cand_fused_chunk = _mark_fused_chunked_loss_on_graph(
                        cand_captured,
                        cand_graph,
                        loss_fn,
                    )

                try:
                    opt_result, oracle = self._run_batch_lazy_rust_search(
                        captured=cand_captured,
                        graph=cand_graph,
                        topology=topo,
                        sample_args=cand_args,
                        device=device,
                        static_hw_id=hw_id,
                        mem_scale=mem_scale,
                        enable_gpu_probing=enable_gpu_probing,
                        fused_chunked_loss_archetype_id=cand_fused_arch,
                        fused_chunked_loss_chunk_size=cand_fused_chunk,
                    )
                except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
                    if len(mb_candidates) == 1:
                        raise
                    mb_trials.append(
                        {
                            "mb_bsz": cand_mb_bsz,
                            "num_microbatches": cand_m,
                            "feasible": False,
                            "error": str(exc)[:160],
                        }
                    )
                    continue

                oracle_table_cand = oracle.to_oracle_table()
                del oracle
                if len(mb_candidates) > 1:
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                cand_top_plans = opt_result.get("top_plans", [])
                if self.config.constraints is not None and cand_top_plans:
                    cand_top_plans = [
                        p
                        for p in cand_top_plans
                        if self.config.constraints.allows_seed(str(p["plan"]["seed_name"]))
                    ]
                    if not cand_top_plans and len(mb_candidates) == 1:
                        raise RuntimeError(
                            "PlanConstraints excluded all feasible candidate plans "
                            f"(allowed={self.config.constraints.allowed_seeds}, "
                            f"forbidden={self.config.constraints.forbidden_seeds})."
                        )

                if not cand_top_plans:
                    mb_trials.append(
                        {
                            "mb_bsz": cand_mb_bsz,
                            "num_microbatches": cand_m,
                            "feasible": False,
                        }
                    )
                    continue

                cand_winner = cand_top_plans[0]
                cand_obj = float(cand_winner["metrics"]["objective_us"])
                mb_trials.append(
                    {
                        "mb_bsz": cand_mb_bsz,
                        "num_microbatches": cand_m,
                        "feasible": True,
                        "seed_name": str(cand_winner["plan"]["seed_name"]),
                        "objective_us": cand_obj,
                        "expected_step_us": float(cand_winner["metrics"]["expected_step_us"]),
                        "peak_hbm_gb": float(
                            cand_winner["metrics"].get("bottleneck", {}).get("memory_peak_bytes", 0.0)
                        )
                        / 1e9,
                    }
                )
                if best_bundle is None or cand_obj < best_bundle[0]:
                    best_bundle = (
                        cand_obj,
                        cand_mb_bsz,
                        cand_m,
                        cand_args,
                        cand_captured,
                        cand_graph,
                        opt_result,
                        cand_top_plans,
                        oracle_table_cand,
                    )

            if best_bundle is None:
                raise RuntimeError(
                    f"ExecutionPlanner found zero feasible execution plans (attempt {attempt})."
                )

            (
                _best_obj,
                selected_mb_bsz,
                selected_m,
                selected_sample_args,
                selected_captured,
                selected_graph,
                opt_result,
                top_plans,
                oracle_table,
            ) = best_bundle
            winner = top_plans[0]
            winner["selected_num_microbatches"] = selected_m
            winner["selected_microbatch_size"] = selected_mb_bsz
            summary: dict[str, Any] = {
                "source": "batch_lazy_search",
                "attempt": attempt,
                "seed_name": winner["plan"]["seed_name"],
                "selected_num_microbatches": selected_m,
                "selected_microbatch_size": selected_mb_bsz,
                "microbatch_search_trials": mb_trials,
                "objective_us": winner["metrics"]["objective_us"],
                "expected_step_us": winner["metrics"]["expected_step_us"],
                "cvar95_step_us": winner["metrics"]["cvar95_step_us"],
                "total_candidates_evaluated": opt_result["total_candidates_evaluated"],
                "feasible_candidates_found": opt_result["feasible_candidates_found"],
                "elapsed_ms": opt_result["elapsed_ms"],
            }

            if self.config.mode == "plan_only":
                if self.cache_store is not None and rank == 0:
                    self.cache_store.save(static_key, winner)
                return PlannedExecution(
                    compiled_plan=winner,
                    runtime=None,
                    captured=selected_captured,
                    graph=selected_graph,
                    topology=topo,
                    cache_hit=False,
                    search_summary=summary,
                    oracle_table=oracle_table,
                    kernel_benchmarks=kernel_benchmarks,
                    external_kernel_statuses=external_kernel_statuses,
                    precision_report=precision_report,
                    selected_num_microbatches=selected_m,
                    selected_microbatch_size=selected_mb_bsz,
                    microbatch_search_trials=tuple(mb_trials),
                )

            try:
                codec = load_proto_codec()
                calibrated_oracle_pb = codec.encode_oracle(oracle_table)
                calibrated_oracle_json = oracle_table.to_json()

                if (
                    model_factory is not None
                    and loss_fn is not None
                    and not isinstance(loss_fn, ChunkedCrossEntropyLoss)
                    and self.config.search.empirical_top_k_eval > 1
                    and len(top_plans) > 1
                ):
                    selector = EmpiricalPlanSelector(
                        warmup_steps=min(1, self.config.oracle.tier3_warmup_steps),
                        timed_steps=min(3, self.config.oracle.tier3_timed_steps),
                    )
                    winner, runtime, selected_captured, trials = selector.select_best_plan(
                        candidates=top_plans,
                        max_candidates=self.config.search.empirical_top_k_eval,
                        model_factory=model_factory,
                        sample_args=selected_sample_args,
                        num_microbatches=selected_m,
                        graph=selected_graph,
                        topology=topo,
                        device=device,
                        config=self.config,
                        optimizer_spec=opt_spec,
                        loss_fn=loss_fn,
                        state_registry=self.state_registry,
                        parallel_registry=self.parallel_registry,
                    )
                    winner["selected_num_microbatches"] = selected_m
                    winner["selected_microbatch_size"] = selected_mb_bsz
                    summary["seed_name"] = winner["plan"]["seed_name"]
                    summary["empirical_tournament"] = [
                        {
                            "seed_name": t.seed_name,
                            "predicted_us": t.predicted_us,
                            "measured_step_us": t.measured_step_us,
                            "feasible": t.feasible,
                        }
                        for t in trials
                    ]
                    cal_samples = [
                        {
                            "predicted_us": float(t.predicted_us),
                            "actual_us": float(t.measured_step_us),
                            "moe_layer_skew_ratios": {},
                        }
                        for t in trials
                        if t.feasible and t.predicted_us > 0.0
                    ]
                    if cal_samples:
                        cal_resp_pb = load_rust_core().calibrate_oracle_residuals_pb(
                            calibrated_oracle_pb,
                            codec.encode_calibration_samples(cal_samples),
                        )
                        cal_resp = codec.decode_calibration_response(cal_resp_pb)
                        summary["tier3_calibration"] = cal_resp["summary"]
                        cal_oracle = cal_resp["oracle"]
                        calibrated_oracle_pb = codec.encode_oracle(cal_oracle)
                        calibrated_oracle_json = cal_oracle.to_json()
                else:
                    runtime = ExecutionRuntime.from_compiled_plan(
                        captured=selected_captured,
                        graph=selected_graph,
                        topology=topo,
                        compiled_plan_dict=winner,
                        device=device,
                        compile_policy=self.config.compile_policy,
                        memory_pool_cfg=self.config.memory_pool,
                        state_registry=self.state_registry,
                        parallel_registry=self.parallel_registry,
                    )
                    if loss_fn is not None and not isinstance(loss_fn, ChunkedCrossEntropyLoss):
                        probe_mbs = [selected_sample_args for _ in range(selected_m)]
                        step_res = runtime.probe_step_with_oom_gate(probe_mbs, loss_fn)
                        cal_samples_pb = codec.encode_calibration_samples(
                            [
                                {
                                    "predicted_us": float(winner["metrics"]["expected_step_us"]),
                                    "actual_us": float(step_res.step_time_us),
                                    "moe_layer_skew_ratios": {},
                                }
                            ]
                        )
                        cal_resp_pb = load_rust_core().calibrate_oracle_residuals_pb(
                            calibrated_oracle_pb,
                            cal_samples_pb,
                        )
                        cal_resp = codec.decode_calibration_response(cal_resp_pb)
                        summary["tier3_calibration"] = cal_resp["summary"]
                        cal_oracle = cal_resp["oracle"]
                        calibrated_oracle_pb = codec.encode_oracle(cal_oracle)
                        calibrated_oracle_json = cal_oracle.to_json()

                if self.cache_store is not None and rank == 0:
                    self.cache_store.save(
                        static_key,
                        winner,
                        native_so_path=str(runtime.plan_so_path),
                    )

                return PlannedExecution(
                    compiled_plan=winner,
                    runtime=runtime,
                    captured=selected_captured,
                    graph=selected_graph,
                    topology=topo,
                    cache_hit=False,
                    search_summary=summary,
                    oracle_table_json=calibrated_oracle_json,
                    oracle_table_pb=calibrated_oracle_pb,
                    oracle_table=oracle_table,
                    kernel_benchmarks=kernel_benchmarks,
                    external_kernel_statuses=external_kernel_statuses,
                    precision_report=precision_report,
                    selected_num_microbatches=selected_m,
                    selected_microbatch_size=selected_mb_bsz,
                    microbatch_search_trials=tuple(mb_trials),
                )
            except ClusterOomError:
                if attempt >= max_retries:
                    raise
                mem_scale *= shrink

        raise RuntimeError("ExecutionPlanner exhausted OOM auto-replan retries.")
