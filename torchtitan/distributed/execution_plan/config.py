# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration contracts for TorchTitan's unified execution planner and native engine.

Purpose and Design Rationale
----------------------------
Defines immutable, strictly validated dataclass schemas for the four orthogonal control
surfaces of the compiler and runtime:
1. ``OracleConfig``: controls Batch-Lazy empirical probing, O(1)-layer real activation
   streaming, content-addressed cache location, and compile-time wall-clock budget.
2. ``CompilePolicyConfig``: controls AOTAutograd F/Bx/Bw splitting, AOTInductor native
   block compilation, explicit non-exportable block annotations, and segment CUDA Graphs.
3. ``MemoryPoolConfig``: controls the unified lifetime-scoped GPU memory pool, host
   offload budget, and OOM retry margin step.
4. ``SearchConfig``: controls the multi-threaded Rust optimization funnel (beam width,
   Tier-2 CRN Monte Carlo trials, CVaR_95 risk weight, and Top-K selection).
5. ``ExecutionPlannerConfig``: top-level configuration attached to ``TrainingEngine``.

Every invalid parameter raises ``ValueError`` inside ``__post_init__`` immediately.
Optional features are represented via explicit typed literals or ``Config | None`` rather
than silent fallback toggles.

Public API Overview
-------------------
- ``ExecutionPlanMode``: ``Literal["auto", "plan_only", "load_only"]``.
- ``ExpertCommBackendKind``: ``Literal["nccl_all_to_all", "deepep"]``.
- ``NumericEquivKind``: ``Literal["StrictLossless", "ReassocEquiv", "ExplicitLowPrecision"]``.
- ``OracleConfig``: Batch-Lazy probing and streaming activation capture parameters.
  - ``__post_init__()``: validates sample counts, snapshot limits, and compile budget.
- ``CompilePolicyConfig``: native block and binary compilation parameters.
  - ``__post_init__()``: validates compiler executable and segment capture settings.
- ``MemoryPoolConfig``: unified pool, offload, and OOM auto-replan parameters.
  - ``__post_init__()``: validates memory budgets, margins, and retry limits.
- ``SearchConfig``: Rust multi-fidelity search parameters.
  - ``__post_init__()``: validates beam width, pool sizes, and CVaR weight.
- ``ExecutionPlannerConfig``: root ``Configurable.Config`` aggregating all sub-configs.
  - ``__post_init__()``: validates cache requirements for ``plan_only`` / ``load_only``.

Example
-------
>>> from torchtitan.distributed.execution_plan.config import ExecutionPlannerConfig
>>> cfg = ExecutionPlannerConfig(mode="auto", plan_cache_dir="/tmp/ep_cache")
>>> cfg.search.cvar_weight
0.15
"""

from dataclasses import dataclass, field
from typing import Any, Literal

from torchtitan.config.configurable import Configurable
from torchtitan.distributed.execution_plan.annotations import (
    ComponentRole,
    get_component_spec,
)

ExecutionPlanMode = Literal["auto", "plan_only", "load_only"]
ExpertCommBackendKind = Literal["nccl_all_to_all", "deepep", "auto"]
NumericEquivKind = Literal["StrictLossless", "ReassocEquiv", "ExplicitLowPrecision"]
BlockCompilePolicyKind = Literal["aot_inductor_cudagraph", "aot_inductor_eager"]


@dataclass(kw_only=True, slots=True)
class OracleConfig:
    """Controls Batch-Lazy empirical measurement and streaming real-activation capture."""

    num_warmup_iters: int = 2
    num_profile_samples: int = 8
    num_activation_snapshots: int = 2
    max_host_activation_cache_gb: float = 2.0
    tier3_warmup_steps: int = 3
    tier3_timed_steps: int = 5
    compile_budget_s: float = 60.0
    probe_cache_dir: str | None = None

    def __post_init__(self) -> None:
        if self.num_warmup_iters < 0:
            raise ValueError("num_warmup_iters must be >= 0.")
        if self.num_profile_samples <= 0:
            raise ValueError("num_profile_samples must be > 0.")
        if self.num_activation_snapshots <= 0:
            raise ValueError("num_activation_snapshots must be > 0.")
        if self.max_host_activation_cache_gb <= 0.0:
            raise ValueError("max_host_activation_cache_gb must be > 0.")
        if self.tier3_warmup_steps < 0:
            raise ValueError("tier3_warmup_steps must be >= 0.")
        if self.tier3_timed_steps <= 0:
            raise ValueError("tier3_timed_steps must be > 0.")
        if self.compile_budget_s <= 0.0:
            raise ValueError("compile_budget_s must be > 0.")


@dataclass(kw_only=True, slots=True)
class CompilePolicyConfig:
    """Controls native plan_<hash>.so codegen and AOTInductor block compilation."""

    block_compile_mode: BlockCompilePolicyKind = "aot_inductor_cudagraph"
    cxx_compiler: str = "g++"
    artifact_cache_dir: str = ".execution_plan_artifacts"
    non_exportable_module_fqns: tuple[str, ...] = ()
    per_block_compile_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if self.block_compile_mode not in (
            "aot_inductor_cudagraph",
            "aot_inductor_eager",
        ):
            raise ValueError(
                f"Unsupported block_compile_mode {self.block_compile_mode!r}."
            )
        if not self.cxx_compiler.strip():
            raise ValueError("cxx_compiler must be a non-empty executable name or path.")
        if not self.artifact_cache_dir.strip():
            raise ValueError("artifact_cache_dir must be non-empty.")
        if self.per_block_compile_timeout_s <= 0.0:
            raise ValueError("per_block_compile_timeout_s must be > 0.")


@dataclass(kw_only=True, slots=True)
class MemoryPoolConfig:
    """Controls unified lifetime-scoped GPU memory allocation, offload, and OOM retry."""

    mem_budget_gb: float | None = None
    initial_fragmentation_margin: float = 0.05
    host_offload_budget_gb: float = 128.0
    max_oom_retries: int = 3
    oom_budget_shrink_factor: float = 0.85
    comm_bucket_mb: int = 256
    use_cuda_vmm: bool = True

    def __post_init__(self) -> None:
        if self.mem_budget_gb is not None and self.mem_budget_gb <= 0.0:
            raise ValueError("mem_budget_gb must be > 0 when set.")
        if not (0.0 <= self.initial_fragmentation_margin < 0.5):
            raise ValueError("initial_fragmentation_margin must be in [0.0, 0.5).")
        if self.host_offload_budget_gb <= 0.0:
            raise ValueError("host_offload_budget_gb must be > 0.")
        if self.max_oom_retries < 0:
            raise ValueError("max_oom_retries must be >= 0.")
        if not (0.5 <= self.oom_budget_shrink_factor < 1.0):
            raise ValueError("oom_budget_shrink_factor must be in [0.5, 1.0).")
        if self.comm_bucket_mb <= 0:
            raise ValueError("comm_bucket_mb must be > 0.")


@dataclass(kw_only=True, slots=True)
class SearchConfig:
    """Controls the multi-threaded Rust stochastic compilation funnel."""

    num_iterations: int = 12
    beam_width: int = 16
    tier2_pool_size: int = 48
    tier2_mc_trials: int = 32
    top_k: int = 6
    cvar_weight: float = 0.15
    subproblem_budget_ms: int = 25
    random_seed: int = 42
    explicit_per_mb_limit: int = 128
    use_seeds: bool = True
    empirical_top_k_eval: int = 1
    probe_corun_interference: bool = True
    auto_tune_microbatch: bool = False
    microbatch_size_candidates: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.num_iterations < 0:
            raise ValueError("num_iterations must be >= 0.")
        if self.beam_width <= 0 or self.top_k <= 0:
            raise ValueError("beam_width and top_k must be > 0.")
        if self.tier2_pool_size < self.top_k:
            raise ValueError("tier2_pool_size must be >= top_k.")
        if self.tier2_mc_trials <= 0:
            raise ValueError("tier2_mc_trials must be > 0.")
        if self.cvar_weight < 0.0:
            raise ValueError("cvar_weight must be >= 0.")
        if self.subproblem_budget_ms <= 0:
            raise ValueError("subproblem_budget_ms must be > 0.")
        if self.explicit_per_mb_limit <= 0:
            raise ValueError("explicit_per_mb_limit must be > 0.")
        if self.empirical_top_k_eval <= 0:
            raise ValueError("empirical_top_k_eval must be > 0.")
        if any(int(c) <= 0 for c in self.microbatch_size_candidates):
            raise ValueError("All microbatch_size_candidates must be > 0.")


@dataclass(frozen=True, slots=True)
class LayerConstraint:
    """Declarative Stage-2 human-in-the-loop constraint pinning local layer decisions.

    Allows engineers to pin specific parallelism, recomputation, sharding, EP backend,
    or registered custom kernel choices on matching layers/components while the global
    Rust optimizer continues searching over all unconstrained degrees of freedom.
    """

    match_fqn_prefix: str | None = None
    match_role: ComponentRole | None = None
    match_archetype_name: str | None = None
    tp: int | None = None
    cp: int | None = None
    sp: int | None = None
    ep: int | None = None
    remat_mode: str | None = None
    reshard_after_forward: bool | None = None
    ep_backend: ExpertCommBackendKind | None = None
    kernel_name: str | None = None

    def __post_init__(self) -> None:
        if (
            self.match_fqn_prefix is None
            and self.match_role is None
            and self.match_archetype_name is None
        ):
            raise ValueError(
                "LayerConstraint requires at least one selector: "
                "match_fqn_prefix, match_role, or match_archetype_name."
            )
        for name, val in (
            ("tp", self.tp),
            ("cp", self.cp),
            ("sp", self.sp),
            ("ep", self.ep),
        ):
            if val is not None and val <= 0:
                raise ValueError(f"LayerConstraint.{name} must be > 0, got {val}.")


@dataclass(frozen=True, slots=True)
class PlanConstraints:
    """Top-level human-in-the-loop constraint set attached to ``ExecutionPlannerConfig``."""

    layers: tuple[LayerConstraint, ...] = ()
    allowed_seeds: tuple[str, ...] = ()
    forbidden_seeds: tuple[str, ...] = ()
    prefer_pure_rewrites: bool = False

    def allows_seed(self, seed_name: str) -> bool:
        """Return True if ``seed_name`` satisfies ``allowed_seeds`` and ``forbidden_seeds``."""
        if self.allowed_seeds and seed_name not in self.allowed_seeds:
            return False
        if seed_name in self.forbidden_seeds:
            return False
        return True

    def forced_kernels_by_fqn(self, model: Any) -> dict[str, str]:
        """Resolve ``fqn -> kernel_name`` pins for ``KernelRegistry.apply``."""
        forced: dict[str, str] = {}
        kernel_rules = [c for c in self.layers if c.kernel_name is not None]
        if not kernel_rules:
            return forced
        for fqn, mod in model.named_modules():
            if not fqn:
                continue
            spec = get_component_spec(mod)
            for rule in kernel_rules:
                if rule.match_fqn_prefix is not None and not fqn.startswith(rule.match_fqn_prefix):
                    continue
                if rule.match_role is not None and (spec is None or spec.role != rule.match_role):
                    continue
                if (
                    rule.match_archetype_name is not None
                    and type(mod).__name__ != rule.match_archetype_name
                ):
                    continue
                assert rule.kernel_name is not None
                forced[fqn] = rule.kernel_name
                break
        return forced


@dataclass(kw_only=True, slots=True)
class ExecutionPlannerConfig(Configurable.Config):
    """Top-level configuration for TorchTitan's unified execution planner."""

    mode: ExecutionPlanMode = "auto"
    plan_cache_dir: str | None = None
    save_plan_summary_file: str | None = "execution_plan/summary.json"
    expert_comm_backend: ExpertCommBackendKind = "nccl_all_to_all"
    numeric_equiv: NumericEquivKind = "StrictLossless"
    atomic_module_types: tuple[str, ...] = (
        "TransformerBlock",
        "Attention",
        "FeedForward",
        "MoE",
    )
    oracle: OracleConfig = field(default_factory=OracleConfig)
    compile_policy: CompilePolicyConfig = field(default_factory=CompilePolicyConfig)
    memory_pool: MemoryPoolConfig = field(default_factory=MemoryPoolConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    constraints: PlanConstraints | None = None
    kernel_registry: Any | None = None
    precision_policy: Any | None = None
    enable_external_kernels: bool = True
    external_kernel_module_overrides: bool = False
    kernel_hub: Any | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "plan_only", "load_only"):
            raise ValueError(f"Unsupported execution plan mode {self.mode!r}.")
        if self.mode in ("plan_only", "load_only") and not self.plan_cache_dir:
            raise ValueError(
                f"execution_plan.mode={self.mode!r} requires plan_cache_dir to be set."
            )
        if self.expert_comm_backend not in ("nccl_all_to_all", "deepep", "auto"):
            raise ValueError(
                f"Unsupported expert_comm_backend {self.expert_comm_backend!r}."
            )
        if self.numeric_equiv not in (
            "StrictLossless",
            "ReassocEquiv",
            "ExplicitLowPrecision",
        ):
            raise ValueError(f"Unsupported numeric_equiv {self.numeric_equiv!r}.")
        if not self.atomic_module_types:
            raise ValueError("atomic_module_types must contain at least one type name.")
