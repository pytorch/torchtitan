# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Typed Python IR mirror of `rust/execution_plan_core` and extension loader.

Purpose and Design Rationale
----------------------------
Provides exact, JSON-compatible Python dataclass mirrors of the four immutable Rust IR
modules (``TaskGraph``, ``ClusterTopology``, ``PlanState``/``CompiledPlan``, and
``OracleTable``/``ProbeKey``) plus a strict, fail-loud loader for the compiled Rust
PyO3 extension ``_execution_plan_core``. All field names and serde enum tag shapes match
``rust/execution_plan_core/src/ir/`` identically so cross-language serialization carries
zero translation shims.

Public API Overview
-------------------
- ``load_rust_core()``: imports the compiled ``_execution_plan_core`` extension or raises
  ``RuntimeError`` with exact build instructions (no fallback).
- TaskGraph types: ``PrecisionSpec``, ``ExecUnit``, ``ValueSpec``, ``StateSpec``,
  ``ArchetypeSpec``, ``WaveTemplate``, ``TaskGraph`` (with ``to_json()``).
- ClusterTopology types: ``TopologyNode``, ``FabricLink``, ``TopologyDomain``,
  ``ClusterTopology`` (with ``to_json()`` and ``single_node_nvswitch()``).
- PlanState types: ``BlockParallelSpec``, ``UnitBinding``, ``EdgeLayoutSpec``,
  ``StateResidency``, ``CudaGraphSegment``, ``ScheduleSpec``, ``PlanState``.
- Oracle types: ``EmpiricalDistribution`` (with ``from_samples()``), ``ProbeRecord``,
  ``CoRunSlowdownRecord``, ``JointStepSnapshot``, ``OracleTable`` (with ``size_bucket()``
  and ``to_json()``).

Example
-------
>>> from torchtitan.distributed.execution_plan.ir import EmpiricalDistribution
>>> dist = EmpiricalDistribution.from_samples([10.0, 12.0, 14.0, 20.0])
>>> dist.cvar95_us >= dist.p95_us
True
"""

import importlib
import importlib.util
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

_RUST_CORE_MODULE = "torchtitan.distributed.execution_plan._execution_plan_core"

_MISSING_RUST_CORE_MSG = (
    "Compiled Rust extension `_execution_plan_core` is missing. Build it with:\n"
    "  cargo build --release --manifest-path rust/execution_plan_core/Cargo.toml "
    "--features python\n"
    "and place `libexecution_plan_core.so` at "
    "`torchtitan/distributed/execution_plan/_execution_plan_core.abi3.so`."
)


def load_rust_core() -> Any:
    """Import and return the compiled Rust `_execution_plan_core` module, failing loudly if absent."""
    if importlib.util.find_spec(_RUST_CORE_MODULE) is None:
        raise RuntimeError(_MISSING_RUST_CORE_MSG)
    return importlib.import_module(_RUST_CORE_MODULE)


@dataclass(slots=True)
class PrecisionSpec:
    """Explicit precision tag attached to an ExecUnit or ValueSpec."""

    dtype_name: str
    element_bytes: int
    is_user_opt_in_low_precision: bool = False

    @classmethod
    def bf16(cls) -> "PrecisionSpec":
        """Return standard lossless BF16 precision spec."""
        return cls(dtype_name="bf16", element_bytes=2, is_user_opt_in_low_precision=False)

    @classmethod
    def fp32(cls) -> "PrecisionSpec":
        """Return standard lossless FP32 precision spec."""
        return cls(dtype_name="fp32", element_bytes=4, is_user_opt_in_low_precision=False)

    @classmethod
    def fp8_e4m3_opt_in(cls) -> "PrecisionSpec":
        """Return explicit user opt-in FP8 E4M3 precision spec."""
        return cls(dtype_name="fp8_e4m3", element_bytes=1, is_user_opt_in_low_precision=True)


@dataclass(slots=True)
class ExecUnit:
    """One parallelism-agnostic atomic execution unit in the single-microbatch DAG."""

    id: int
    archetype_id: int
    fqn: str
    kind: str
    layer_id: int
    loop_iter: int
    state_id: int | None
    paired_forward: int | None
    inputs: list[int]
    outputs: list[int]
    allow_cpu: bool = False
    can_split_bw: bool = True
    precision: PrecisionSpec = field(default_factory=PrecisionSpec.bf16)
    non_exportable: bool = False


@dataclass(slots=True)
class ValueSpec:
    """One typed tensor edge in TaskGraph."""

    id: int
    name: str
    kind: str
    producer: int | None
    consumers: list[int]
    shape: list[int]
    dtype_bytes: int
    nbytes: int
    is_dynamic_shape: bool = False
    precision: PrecisionSpec = field(default_factory=PrecisionSpec.bf16)


@dataclass(slots=True)
class StateSpec:
    """Persistent parameter, gradient, and optimizer state descriptor."""

    id: int
    name: str
    param_bytes: int
    grad_bytes: int
    opt_bytes: int
    optimizer_kind: str
    can_shard: bool = True
    can_offload_cpu: bool = True
    tied_unit_ids: list[int] = field(default_factory=list)
    expert_param_bytes: int = 0


@dataclass(slots=True)
class ArchetypeSpec:
    """Deduplicated block archetype metadata shared across identical layers."""

    id: int
    name: str
    is_moe: bool = False
    num_experts: int = 0
    top_k: int = 0
    remat_modes: list[str] = field(default_factory=lambda: ["none", "full"])
    precision: PrecisionSpec = field(default_factory=PrecisionSpec.bf16)


@dataclass(slots=True)
class WaveTemplate:
    """Symbolic microbatch wave descriptor avoiding O(L * M) graph expansion."""

    num_microbatches: int
    explicit_per_mb_limit: int = 128
    warmup_microbatches: int = 1
    steady_period: int = 1
    cooldown_microbatches: int = 0

    @classmethod
    def create(cls, num_microbatches: int, explicit_per_mb_limit: int = 128) -> "WaveTemplate":
        """Construct a canonical WaveTemplate matching Rust `WaveTemplate::new`."""
        m = max(1, int(num_microbatches))
        lim = max(1, int(explicit_per_mb_limit))
        if m <= lim:
            return cls(
                num_microbatches=m,
                explicit_per_mb_limit=lim,
                warmup_microbatches=m,
                steady_period=1,
                cooldown_microbatches=0,
            )
        half = max(1, lim // 2)
        return cls(
            num_microbatches=m,
            explicit_per_mb_limit=lim,
            warmup_microbatches=half,
            steady_period=1,
            cooldown_microbatches=half,
        )


@dataclass(slots=True)
class TaskGraph:
    """Parallelism-agnostic symbolic training computation DAG."""

    units: list[ExecUnit]
    values: list[ValueSpec]
    states: list[StateSpec]
    archetypes: list[ArchetypeSpec]
    wave: WaveTemplate
    shape_bucket_key: str
    numeric_equiv: str = "StrictLossless"

    def to_json(self) -> str:
        """Serialize to canonical JSON matching `rust/execution_plan_core::ir::TaskGraph`."""
        return json.dumps(asdict(self), separators=(",", ":"))


@dataclass(slots=True)
class TopologyNode:
    """Physical compute, memory, or switching element in ClusterTopology."""

    id: int
    kind: str
    name: str
    device_id: int | None
    mem_capacity_bytes: int
    domain_path: list[int]
    rail_id: int | None = None
    numa_id: int | None = None
    max_concurrent_collectives: int = 8
    cpu_compute_gflops: float = 0.0


@dataclass(slots=True)
class FabricLink:
    """Directed physical interconnect edge carrying empirical latency and capacity."""

    id: int
    src: int
    dst: int
    domain_id: int
    bandwidth_bytes_per_us: float
    base_latency_us: float
    jitter_cv: float = 0.05
    bidirectional_factor: float = 1.05


@dataclass(slots=True)
class TopologyDomain:
    """Hierarchical containment domain in ClusterTopology."""

    id: int
    name: str
    level: int
    parent: int | None
    member_devices: list[int]
    uplink_capacity_bytes_per_us: float = 0.0


@dataclass(slots=True)
class ClusterTopology:
    """Arbitrary-depth physical network topology graph."""

    nodes: list[TopologyNode]
    links: list[FabricLink]
    domains: list[TopologyDomain]
    device_to_node: dict[int, int]
    routes: dict[str, list[int]] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialize to JSON matching `rust/execution_plan_core::ir::topology::ClusterTopology`."""
        payload = asdict(self)
        payload["routes"] = {}
        return json.dumps(payload, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class BlockParallelSpec:
    """Multi-dimensional orthogonal parallelism degrees for one ExecUnit."""

    dp_shard: int = 1
    dp_replicate: int = 1
    tp: int = 1
    sp: int = 1
    cp: int = 1
    ep: int = 1

    def __post_init__(self) -> None:
        if min(self.dp_shard, self.dp_replicate, self.tp, self.sp, self.cp, self.ep) < 1:
            raise ValueError(f"All parallel degrees must be >= 1, got {self}.")
        if self.sp not in (1, self.tp):
            raise ValueError(f"sp ({self.sp}) must be 1 or equal to tp ({self.tp}).")

    def total_group_size(self) -> int:
        """Return total physical devices required by the orthogonal product."""
        return self.dp_shard * self.dp_replicate * self.tp * self.cp * self.ep


@dataclass(slots=True)
class UnitBinding:
    """Physical device binding, parallel mesh, and compile mode for one ExecUnit."""

    devices: list[int]
    parallel: BlockParallelSpec
    compile_mode: str = "AotInductorCudaGraph"


@dataclass(slots=True)
class EdgeLayoutSpec:
    """Per-edge activation layout and collective algorithm selector."""

    src_layout: str = "Replicated"
    dst_layout: str = "Replicated"
    comm_alg: str = "Auto"


@dataclass(slots=True)
class StateResidency:
    """Cross-step persistent residency configuration for one StateSpec."""

    state_id: int
    devices: list[int]
    shard_axes: list[str]
    shard_group_size: int
    reshard_after_forward: bool
    cpu_offload: bool = False
    defer_grad_sync: bool = False
    prefetch_distance: int = 1


@dataclass(slots=True)
class CudaGraphSegment:
    """Static contiguous op interval lowered into one native cudaGraphExec_t."""

    segment_id: int
    device: int
    start_op_idx: int
    end_op_idx: int


@dataclass(slots=True)
class ScheduleSpec:
    """Multi-engine scheduling priorities and native CUDA Graph capture boundaries."""

    unit_priority: list[int]
    max_active_microbatches: int
    defer_backward_weight: bool = True
    staggered_optimizer: bool = False
    cuda_graph_segments: list[CudaGraphSegment] = field(default_factory=list)
    mb_priority_slope: int = 0
    slack_insertion_policy: str = "InFlightLookaheadGuard"


@dataclass(slots=True)
class PlanState:
    """Unified five-tuple execution decision state x = (P, Lambda, Pi, Gamma, Sigma)."""

    seed_name: str
    unit_bindings: list[UnitBinding]
    edge_layouts: list[EdgeLayoutSpec]
    state_residencies: list[StateResidency]
    value_lifecycles: list[Any]
    schedule: ScheduleSpec


@dataclass(slots=True)
class EmpiricalDistribution:
    """Empirical latency distribution constructed solely from measured samples."""

    samples_us: list[float]
    mean_us: float
    std_us: float
    p50_us: float
    p95_us: float
    cvar95_us: float

    @classmethod
    def from_samples(cls, samples_us: list[float]) -> "EmpiricalDistribution":
        """Compute summary statistics and empirical CVaR_95 from non-empty latency samples."""
        if not samples_us:
            raise ValueError("EmpiricalDistribution requires at least one sample.")
        ordered = sorted(float(v) for v in samples_us)
        for v in ordered:
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"Invalid latency sample {v}.")
        n = len(ordered)
        mean = sum(ordered) / n
        var = sum((x - mean) ** 2 for x in ordered) / n
        p50 = ordered[n // 2] if n % 2 == 1 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
        p95_idx = min(n - 1, max(0, math.ceil(n * 0.95) - 1))
        p95 = ordered[p95_idx]
        tail = ordered[p95_idx:]
        cvar95 = sum(tail) / len(tail)
        return cls(
            samples_us=ordered,
            mean_us=mean,
            std_us=math.sqrt(var),
            p50_us=p50,
            p95_us=p95,
            cvar95_us=cvar95,
        )


@dataclass(slots=True)
class ProbeRecord:
    """Single empirical measurement returned by MeasurementOracle."""

    key: dict[str, Any]
    latency: EmpiricalDistribution
    peak_mem_delta_bytes: int
    steady_mem_delta_bytes: int
    status: str = "Ok"


@dataclass(slots=True)
class JointStepSnapshot:
    """Coupled multi-rank step residual and per-layer MoE routing skew snapshot."""

    step_index: int
    step_residual_ratio: float
    moe_layer_skew_ratios: dict[int, float] = field(default_factory=dict)


@dataclass(slots=True)
class CoRunSlowdownRecord:
    """Measured compute and communication slowdown ratios for one overlap tuple."""

    key: dict[str, Any]
    compute_slowdown: float
    comm_slowdown: float


@dataclass(slots=True)
class OracleTable:
    """Content-addressed empirical measurement table exchanged with Rust core."""

    records: list[ProbeRecord] = field(default_factory=list)
    joint_snapshots: list[JointStepSnapshot] = field(default_factory=list)
    overlap_slowdowns: list[CoRunSlowdownRecord] = field(default_factory=list)

    @staticmethod
    def size_bucket(nbytes: int) -> int:
        """Quantize transfer sizes to power-of-two buckets (minimum 64 KiB)."""
        clamped = max(64 * 1024, int(nbytes))
        return 1 << (clamped - 1).bit_length()

    def to_json(self) -> str:
        """Serialize oracle records and joint snapshots to JSON."""
        return json.dumps(asdict(self), separators=(",", ":"))
