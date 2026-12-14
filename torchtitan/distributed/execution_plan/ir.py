# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Python IR interchange dataclasses and direct Rust core extension bridge."""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

import _execution_plan_core


@dataclass(slots=True)
class MeshSpec:
    size: int = 1
    domain: str = "Any"


@dataclass(slots=True)
class DistributionSpec:
    center_us: float
    std_us: float
    p90_us: float
    samples_us: list[float]

    @classmethod
    def from_samples(cls, samples_us: list[float]) -> "DistributionSpec":
        if not samples_us:
            raise ValueError("DistributionSpec requires at least one sample.")
        ordered = sorted(float(x) for x in samples_us)
        n = len(ordered)
        mean = sum(ordered) / n
        var = sum((x - mean) ** 2 for x in ordered) / n
        mid = n // 2
        median = ordered[mid] if n % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
        p90_idx = min(n - 1, max(0, int((n * 0.90) + 0.999999) - 1))
        return cls(
            center_us=median,
            std_us=var**0.5,
            p90_us=ordered[p90_idx],
            samples_us=ordered,
        )


@dataclass(slots=True)
class ExecUnitProfile:
    archetype_id: int
    name: str
    gpu_latency: DistributionSpec
    cpu_latency: DistributionSpec | None
    workspace_bytes: int
    workspace_p99_bytes: int
    saved_ctx_bytes: int
    flops: int


@dataclass(slots=True)
class ExecUnit:
    id: int
    archetype_id: int
    kind: str
    mesh: MeshSpec
    microbatch: int
    layer_id: int
    loop_iter: int
    state_id: int | None
    paired_forward: int | None
    inputs: list[int]
    outputs: list[int]
    allow_cpu: bool = False


@dataclass(slots=True)
class ValueSpec:
    id: int
    kind: str
    nbytes: int
    p99_nbytes: int
    reducible: bool
    producer: int | None
    consumers: list[int]
    state_id: int | None


@dataclass(slots=True)
class StateSpec:
    id: int
    name: str
    param_bytes: int
    grad_bytes: int
    opt_bytes: int
    can_shard_fsdp: bool = True
    can_offload_cpu: bool = True


@dataclass(slots=True)
class TaskGraph:
    units: list[ExecUnit]
    values: list[ValueSpec]
    states: list[StateSpec]
    profiles: list[ExecUnitProfile]
    num_microbatches: int
    num_layers: int
    replica_factor: int = 1

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


@dataclass(slots=True)
class DeviceSpec:
    id: int
    kind: str
    node_id: int
    numa_domain: int
    mem_capacity_bytes: int
    fragmentation_margin: float
    num_sms: int


@dataclass(slots=True)
class LinkProfile:
    latency_us: float
    bandwidth_gb_s: float
    jitter_cv: float
    sm_footprint: int
    scale_factor: float = 1.0


@dataclass(slots=True)
class ContentionMatrix:
    compute_scale: float = 1.0
    sm_with_nvlink_ce: float = 1.02
    sm_with_nccl: float = 1.12
    sm_with_rdma: float = 1.04
    sm_with_pcie: float = 1.03
    pcie_multi_gpu_contention: float = 1.35
    nvlink_bidirectional_factor: float = 1.05


@dataclass(slots=True)
class HardwareProfile:
    devices: list[DeviceSpec]
    nvlink_p2p: LinkProfile
    nvlink_collective: LinkProfile
    rdma_p2p: LinkProfile
    rdma_collective: LinkProfile
    pcie_d2h: LinkProfile
    pcie_h2d: LinkProfile
    contention: ContentionMatrix = field(default_factory=ContentionMatrix)
    comm_bucket_bytes: int = 256 * (1 << 20)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> "HardwareProfile":
        data = json.loads(raw)
        return cls(
            devices=[DeviceSpec(**d) for d in data["devices"]],
            nvlink_p2p=LinkProfile(**data["nvlink_p2p"]),
            nvlink_collective=LinkProfile(**data["nvlink_collective"]),
            rdma_p2p=LinkProfile(**data["rdma_p2p"]),
            rdma_collective=LinkProfile(**data["rdma_collective"]),
            pcie_d2h=LinkProfile(**data["pcie_d2h"]),
            pcie_h2d=LinkProfile(**data["pcie_h2d"]),
            contention=ContentionMatrix(**data["contention"]),
            comm_bucket_bytes=data["comm_bucket_bytes"],
        )


@dataclass(slots=True)
class OpTraceSample:
    unit_id: int | None
    comm_kind: str | None
    device: int
    engine: str
    predicted_us: float
    measured_us: float
    concurrent_engines: list[str]


@dataclass(slots=True)
class ClusterProbeFeedback:
    plan_id: str
    oom: bool
    oom_device: int | None
    measured_step_us: float
    predicted_step_us: float
    per_device_measured_peak_bytes: list[int]
    per_device_predicted_peak_bytes: list[int]
    op_samples: list[OpTraceSample]


def compute_fingerprint(graph: TaskGraph, hw: HardwareProfile, extra: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for plan caching and validation."""
    payload = {
        "num_units": len(graph.units),
        "num_values": len(graph.values),
        "num_states": len(graph.states),
        "num_microbatches": graph.num_microbatches,
        "num_layers": graph.num_layers,
        "replica_factor": graph.replica_factor,
        "state_bytes": [(s.name, s.param_bytes, s.opt_bytes) for s in graph.states],
        "devices": [(d.id, d.kind, d.node_id, d.mem_capacity_bytes) for d in hw.devices],
        "extra": extra,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return digest[:24]


def rust_optimize(
    graph: TaskGraph,
    hw: HardwareProfile,
    search_config: dict[str, Any],
    fingerprint: str,
) -> list[dict[str, Any]]:
    """Invoke the multi-threaded Rust optimization funnel (GIL released)."""
    raw = _execution_plan_core.optimize_json(
        graph.to_json(),
        hw.to_json(),
        json.dumps(search_config, separators=(",", ":")),
        fingerprint,
    )
    return json.loads(raw)


def rust_evaluate_tier1(
    graph: TaskGraph,
    hw: HardwareProfile,
    plan_dict: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Invoke Tier-1 deterministic verification and evaluation in Rust."""
    raw = _execution_plan_core.evaluate_tier1_json(
        graph.to_json(),
        hw.to_json(),
        json.dumps(plan_dict, separators=(",", ":")),
    )
    metrics, timeline = json.loads(raw)
    return metrics, timeline


def rust_evaluate_tier2(
    graph: TaskGraph,
    hw: HardwareProfile,
    plan_dict: dict[str, Any],
    num_trials: int = 32,
    base_seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Invoke Tier-2 multi-threaded Monte-Carlo CRN evaluation in Rust."""
    raw = _execution_plan_core.evaluate_tier2_json(
        graph.to_json(),
        hw.to_json(),
        json.dumps(plan_dict, separators=(",", ":")),
        num_trials,
        base_seed,
    )
    metrics, timeline = json.loads(raw)
    return metrics, timeline


def rust_calibrate(
    hw: HardwareProfile,
    feedbacks: list[ClusterProbeFeedback],
) -> tuple[HardwareProfile, dict[str, Any]]:
    """Apply fine-grained real-cluster probe feedback to calibrate HardwareProfile."""
    fb_json = json.dumps([asdict(fb) for fb in feedbacks], separators=(",", ":"))
    updated_hw_json, delta_json = _execution_plan_core.calibrate_json(hw.to_json(), fb_json)
    return HardwareProfile.from_json(updated_hw_json), json.loads(delta_json)


def list_registered_strategies() -> tuple[list[str], list[str], list[str]]:
    """Return registered (seeds, moves, solvers) plugin names from the Rust core."""
    return _execution_plan_core.list_strategies()
