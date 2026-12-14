# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration schema for TorchTitan's unified two-level execution planner."""

from dataclasses import dataclass, field
from typing import Literal

from torchtitan.config.configurable import Configurable

ExecutionPlanMode = Literal["disabled", "auto", "plan_only", "load_only"]
MeshSearchMode = Literal["fixed", "auto"]
LifecyclePolicyMode = Literal["auto", "keep", "recompute", "host_offload", "peer_offload"]


@dataclass(kw_only=True, slots=True)
class CalibrationConfig:
    """Controls single-GPU, cluster-fingerprint, and Tier-3 real-cluster probing."""

    enable_hardware_profiling: bool = True
    num_warmup_iters: int = 2
    num_profile_samples: int = 10
    enable_contention_fingerprint: bool = True
    enable_cluster_micro_probe: bool = True
    num_calibration_rounds: int = 2
    probe_warmup_steps: int = 3
    probe_timed_steps: int = 5
    early_stop_rel_gain: float = 0.01
    profile_cache_path: str | None = None

    def __post_init__(self) -> None:
        if self.num_profile_samples <= 0:
            raise ValueError("num_profile_samples must be > 0.")
        if self.num_calibration_rounds < 0:
            raise ValueError("num_calibration_rounds must be >= 0.")
        if self.probe_timed_steps <= 0:
            raise ValueError("probe_timed_steps must be > 0.")


@dataclass(kw_only=True, slots=True)
class LifecycleConfig:
    """Controls activation/state memory budgets, recomputation, and offloading."""

    policy: LifecyclePolicyMode = "auto"
    mem_budget_gb: float | None = None
    fragmentation_margin: float = 0.12
    host_offload_budget_gb: float = 128.0
    enable_peer_offload: bool = False
    enable_bw_split: bool = True
    comm_bucket_mb: int = 256
    max_oom_retries: int = 3
    oom_margin_step: float = 0.08

    def __post_init__(self) -> None:
        if self.mem_budget_gb is not None and self.mem_budget_gb <= 0.0:
            raise ValueError("mem_budget_gb must be > 0 when set.")
        if not (0.0 <= self.fragmentation_margin < 0.5):
            raise ValueError("fragmentation_margin must be in [0.0, 0.5).")
        if self.comm_bucket_mb <= 0:
            raise ValueError("comm_bucket_mb must be > 0.")
        if self.max_oom_retries < 0:
            raise ValueError("max_oom_retries must be >= 0.")
        if not (0.0 < self.oom_margin_step <= 0.25):
            raise ValueError("oom_margin_step must be in (0.0, 0.25].")


@dataclass(kw_only=True, slots=True)
class TransportConfig:
    """Controls zero-SM NVLink Copy-Engine, RDMA, and PCIe offload transport."""

    ring_slots: int = 16
    use_nvlink_copy_engine: bool = True
    max_pinned_host_bins: int = 3

    def __post_init__(self) -> None:
        if self.ring_slots <= 0:
            raise ValueError("ring_slots must be > 0.")
        if self.max_pinned_host_bins <= 0 or self.max_pinned_host_bins > 3:
            raise ValueError("max_pinned_host_bins must be in [1, 3].")


@dataclass(kw_only=True, slots=True)
class SearchEngineConfig:
    """Controls the multi-threaded Rust optimization funnel."""

    num_iterations: int = 12
    beam_width: int = 16
    tier2_pool_size: int = 48
    tier2_mc_trials: int = 32
    top_k: int = 6
    cvar_weight: float = 0.15
    subproblem_budget_ms: int = 25
    random_seed: int = 42

    def __post_init__(self) -> None:
        if self.beam_width <= 0 or self.top_k <= 0:
            raise ValueError("beam_width and top_k must be > 0.")
        if self.tier2_pool_size < self.top_k:
            raise ValueError("tier2_pool_size must be >= top_k.")


@dataclass(kw_only=True, slots=True)
class ExecutionPlannerConfig(Configurable.Config):
    """Top-level configuration attached to TrainingEngine.Config.execution_plan."""

    mode: ExecutionPlanMode = "disabled"
    mesh_search: MeshSearchMode = "fixed"
    plan_cache_dir: str | None = None
    save_plan_summary_file: str | None = "execution_plan/summary.json"
    atomic_module_types: tuple[str, ...] = ("TransformerBlock", "Attention", "FeedForward", "MoE")
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    search: SearchEngineConfig = field(default_factory=SearchEngineConfig)

    @property
    def is_enabled(self) -> bool:
        return self.mode != "disabled"

    def __post_init__(self) -> None:
        if self.mode in ("plan_only", "load_only") and not self.plan_cache_dir:
            raise ValueError(
                f"execution_plan.mode={self.mode!r} requires plan_cache_dir to be set."
            )
