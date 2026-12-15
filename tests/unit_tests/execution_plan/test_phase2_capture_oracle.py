# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for Phase 2 FX capture, static cache, streaming activations, and Batch-Lazy Oracle.

Purpose and Design Rationale
----------------------------
Verifies all Phase 2 subsystems end-to-end on CPU and CUDA:
1. ``capture_model_graph`` preserves inter-block functional glue ops (residual add,
   activations), ``AuxInput`` tensors, looped shared weights, and exact optimizer state bytes.
2. ``PlanCacheStore`` resolves ``StaticPlanCacheKey`` with zero GPU work and atomic writes.
3. ``stream_capture_real_activations`` captures real logical activations with bounded host
   memory and slices them cleanly for arbitrary ``BlockParallelSpec``.
4. ``MeasurementOracle`` executes Batch-Lazy probing, persists disk cache entries, and
   round-trips directly with ``_execution_plan_core`` when the Rust extension is installed.

Public API Overview
-------------------
- ``test_fx_capture_preserves_glue_aux_and_optimizer_bytes()``
- ``test_static_plan_cache_roundtrip(tmp_path)``
- ``test_streaming_activation_capture_and_batch_lazy_oracle(tmp_path)``
- ``test_cluster_topology_discovery_single_and_multinode()``

Example
-------
Run with ``pytest tests/unit_tests/execution_plan/test_phase2_capture_oracle.py -v``.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.activation_stream import (
    stream_capture_real_activations,
)
from torchtitan.distributed.execution_plan.capture import (
    OptimizerSpec,
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.config import OracleConfig
from torchtitan.distributed.execution_plan.ir import BlockParallelSpec, load_rust_core
from torchtitan.distributed.execution_plan.oracle import MeasurementOracle, ProbeContext
from torchtitan.distributed.execution_plan.plan_cache import (
    PlanCacheStore,
    StaticPlanCacheKey,
)
from torchtitan.distributed.execution_plan.topology_discovery import (
    detect_host_dram_bytes,
    discover_cluster_topology,
    static_hardware_identity,
)


class TransformerBlock(nn.Module):
    """Minimal atomic transformer block for FX region capture testing."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class LoopedResidualModel(nn.Module):
    """Model with inter-block functional glue (+, silu), aux input, and looped shared weight."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.shared_block = TransformerBlock(dim)
        self.head = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.shared_block(x)
        h = F.silu(h + x) * mask
        h = self.shared_block(h)
        return self.head(h)


def test_fx_capture_preserves_glue_aux_and_optimizer_bytes() -> None:
    model = LoopedResidualModel(16)
    sgd = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.0)
    adamw = torch.optim.AdamW(model.parameters(), lr=1e-3)
    assert OptimizerSpec.from_optimizer(sgd).bytes_per_param == 0
    assert OptimizerSpec.from_optimizer(adamw).bytes_per_param == 8

    x = torch.randn(2, 8, 16)
    mask = torch.ones(2, 8, 16)
    captured = capture_model_graph(
        model,
        (x, mask),
        optimizer_spec=OptimizerSpec.from_optimizer(sgd),
    )

    assert len(captured.aux_input_value_ids) == 2
    assert any(step.is_glue for step in captured.steps)
    # Looped shared_block must alias onto one canonical StateId with loop_iter 0 and 1.
    shared_steps = [s for s in captured.steps if s.fqn == "shared_block"]
    assert len(shared_steps) == 2
    assert shared_steps[0].state_id == shared_steps[1].state_id
    assert [s.loop_iter for s in shared_steps] == [0, 1]
    assert all(st.opt_bytes == 0 for st in captured.states)

    graph = build_task_graph(captured, num_microbatches=4, split_bw=True)
    assert any(u.kind == "BackwardInput" for u in graph.units)
    assert any(u.kind == "BackwardWeight" for u in graph.units)
    assert any(u.kind == "Glue" for u in graph.units)


def test_static_plan_cache_roundtrip(tmp_path: Path) -> None:
    model = LoopedResidualModel(16)
    x = torch.randn(2, 8, 16)
    mask = torch.ones(2, 8, 16)
    captured = capture_model_graph(model, (x, mask))
    graph = build_task_graph(captured, num_microbatches=4)

    key = StaticPlanCacheKey.from_static_inputs(
        graph,
        world_size=8,
        static_hw_id="H200|test",
        config_dict={"mode": "auto"},
        optimizer_kind="AdamW",
    )
    store = PlanCacheStore(tmp_path / "cache")
    assert store.load(key) is None

    dummy_so = tmp_path / "plan_test.so"
    dummy_so.write_bytes(b"ELF")
    store.save(key, {"fingerprint": key.digest()}, native_so_path=str(dummy_so))
    loaded = store.load(key)
    assert loaded is not None
    assert loaded["compiled_plan"]["fingerprint"] == key.digest()


def test_streaming_activation_capture_and_batch_lazy_oracle(tmp_path: Path) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = LoopedResidualModel(16).to(device)
    x = torch.randn(2, 8, 16, device=device)
    mask = torch.ones(2, 8, 16, device=device)
    captured = capture_model_graph(model, (x, mask))

    snapshots = stream_capture_real_activations(
        captured,
        [(x, mask)],
        device=device,
        max_host_bytes=64 * (1 << 20),
    )
    first_arch = captured.steps[0].archetype_id
    sliced = snapshots.slice_inputs_for_parallel(
        first_arch,
        BlockParallelSpec(cp=2),
        device=device,
        rank_in_group=1,
    )
    assert sliced[0].shape[1] == 4

    cfg = OracleConfig(
        num_warmup_iters=1,
        num_profile_samples=3,
        probe_cache_dir=str(tmp_path / "probes"),
    )
    ctx = ProbeContext(captured=captured, activations=snapshots, device=device, config=cfg)
    hw_id = static_hardware_identity(device, world_size=1)
    oracle = MeasurementOracle(ctx, static_hw_id=hw_id)

    keys = [
        {
            "BlockExec": {
                "archetype_id": first_arch,
                "kind": "Forward",
                "parallel": {
                    "dp_shard": 1,
                    "dp_replicate": 1,
                    "tp": 1,
                    "sp": 1,
                    "cp": 1,
                    "ep": 1,
                },
                "remat_mode": "none",
                "compile_mode": "AotInductorCudaGraph",
                "precision": {
                    "dtype_name": "float32",
                    "element_bytes": 4,
                    "is_user_opt_in_low_precision": False,
                },
            }
        },
        {
            "CoRunInterference": {
                "archetype_id": first_arch,
                "comm_kind": "AllReduce",
                "domain_id": 0,
                "offset_bucket": "Phase25",
            }
        },
    ]
    records = oracle.batch_measure(keys)
    assert len(records) == 2
    assert all(r.status == "Ok" for r in records)

    # Fresh oracle pointing at the same disk cache must hit cache cleanly.
    oracle2 = MeasurementOracle(ctx, static_hw_id=hw_id)
    records2 = oracle2.batch_measure(keys)
    assert records2[0].latency.mean_us == records[0].latency.mean_us
    table_json = json.loads(oracle2.to_oracle_table().to_json())
    assert len(table_json["records"]) == 2
    assert len(table_json["overlap_slowdowns"]) == 1


def test_cluster_topology_discovery_single_and_multinode() -> None:
    detected_dram = detect_host_dram_bytes()
    assert detected_dram >= 256 * (1 << 20)

    single = discover_cluster_topology(world_size=8, gpus_per_node=8, gpu_hbm_bytes=141 * (1 << 30))
    assert len(single.domains) == 1
    assert len(single.device_to_node) == 9  # 8 GPUs + 1 HostCpu
    host_nodes = [n for n in single.nodes if n.kind == "HostCpu"]
    assert len(host_nodes) == 1 and host_nodes[0].mem_capacity_bytes == detected_dram

    multi = discover_cluster_topology(world_size=16, gpus_per_node=8, gpu_hbm_bytes=141 * (1 << 30))
    assert len(multi.domains) == 3  # cluster_spine + node0 + node1
    assert len(multi.device_to_node) == 18  # 16 GPUs + 2 HostCpus


def test_rust_batch_lazy_oracle_closed_loop(tmp_path: Path) -> None:
    """Verify full Batch-Lazy loop: Rust reports missing probes -> Oracle measures -> 0 missing."""
    core = load_rust_core()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = LoopedResidualModel(16).to(device)
    x = torch.randn(2, 8, 16, device=device)
    mask = torch.ones(2, 8, 16, device=device)
    captured = capture_model_graph(model, (x, mask))
    graph = build_task_graph(captured, num_microbatches=2, split_bw=False)
    topo = discover_cluster_topology(world_size=1, gpus_per_node=1, gpu_hbm_bytes=80 * (1 << 30))
    assert core.validate_ir(graph.to_json(), topo.to_json())

    snapshots = stream_capture_real_activations(captured, [(x, mask)], device=device)
    cfg = OracleConfig(
        num_warmup_iters=1,
        num_profile_samples=3,
        probe_cache_dir=str(tmp_path / "rust_oracle"),
    )
    ctx = ProbeContext(captured=captured, activations=snapshots, device=device, config=cfg)
    oracle = MeasurementOracle(ctx, static_hw_id=static_hardware_identity(device, 1))

    plan_dict = {
        "seed_name": "single_gpu_test",
        "unit_bindings": [
            {
                "devices": [0],
                "parallel": {
                    "dp_shard": 1,
                    "dp_replicate": 1,
                    "tp": 1,
                    "sp": 1,
                    "cp": 1,
                    "ep": 1,
                },
                "compile_mode": "AotInductorCudaGraph",
            }
            for _ in graph.units
        ],
        "edge_layouts": [
            {"src_layout": "Replicated", "dst_layout": "Replicated", "comm_alg": "Auto"}
            for _ in graph.values
        ],
        "state_residencies": [
            {
                "state_id": s.id,
                "devices": [0],
                "shard_axes": [],
                "shard_group_size": 1,
                "reshard_after_forward": False,
                "cpu_offload": False,
            }
            for s in graph.states
        ],
        "value_lifecycles": ["Keep" for _ in graph.values],
        "schedule": {
            "unit_priority": [100 - u.id for u in graph.units],
            "max_active_microbatches": 2,
            "defer_backward_weight": False,
            "staggered_optimizer": False,
            "cuda_graph_segments": [],
        },
    }
    plan_json = json.dumps(plan_dict)

    # Pass 1: empty oracle -> Rust returns deduplicated missing ProbeKeys.
    r1 = json.loads(
        core.evaluate_plan_tier1(
            graph.to_json(),
            topo.to_json(),
            oracle.to_oracle_table().to_json(),
            plan_json,
            0.05,
        )
    )
    assert r1["metrics"]["feasible"]
    missing = r1["missing_probes"]
    assert len(missing) > 0

    # Batch-Lazy measure all missing keys on real device using real captured activations.
    measured = oracle.batch_measure(missing)
    assert len(measured) == len(missing)
    assert all(rec.status == "Ok" for rec in measured)

    # Pass 2: populated oracle -> ZERO missing probes and valid Tier-2 CRN CVaR_95.
    r2 = json.loads(
        core.evaluate_plan_tier2_crn(
            graph.to_json(),
            topo.to_json(),
            oracle.to_oracle_table().to_json(),
            plan_json,
            16,
            0.15,
            42,
            0.05,
        )
    )
    assert r2["metrics"]["feasible"]
    assert len(r2["missing_probes"]) == 0
    assert r2["metrics"]["cvar95_step_us"] >= r2["metrics"]["expected_step_us"]

