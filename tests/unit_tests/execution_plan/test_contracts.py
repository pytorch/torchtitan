# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for Phase 0 immutable configuration and IR contracts.

Purpose and Design Rationale
----------------------------
Verifies strict fail-loud validation on ``ExecutionPlannerConfig`` and its sub-configs,
JSON serialization invariants on ``TaskGraph`` / ``ClusterTopology`` / ``OracleTable``,
and exact empirical statistics on ``EmpiricalDistribution``.

Public API Overview
-------------------
- ``test_config_defaults_and_strict_validation()``
- ``test_block_parallel_spec_and_empirical_distribution()``
- ``test_task_graph_and_topology_json_serialization()``

Example
-------
Run with ``pytest tests/unit_tests/execution_plan/test_contracts.py -v``.
"""

import json
import pytest

from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    ExecutionPlannerConfig,
    MemoryPoolConfig,
    OracleConfig,
    SearchConfig,
)
from torchtitan.distributed.execution_plan.ir import (
    ArchetypeSpec,
    BlockParallelSpec,
    ClusterTopology,
    EmpiricalDistribution,
    ExecUnit,
    FabricLink,
    OracleTable,
    PrecisionSpec,
    StateSpec,
    TaskGraph,
    TopologyDomain,
    TopologyNode,
    ValueSpec,
    WaveTemplate,
)


def test_config_defaults_and_strict_validation() -> None:
    cfg = ExecutionPlannerConfig()
    assert cfg.mode == "auto"
    assert cfg.numeric_equiv == "StrictLossless"
    assert cfg.expert_comm_backend == "nccl_all_to_all"

    with pytest.raises(ValueError, match="plan_cache_dir"):
        ExecutionPlannerConfig(mode="load_only")
    with pytest.raises(ValueError, match="tier2_pool_size"):
        SearchConfig(tier2_pool_size=2, top_k=4)
    with pytest.raises(ValueError, match="oom_budget_shrink_factor"):
        MemoryPoolConfig(oom_budget_shrink_factor=1.0)
    with pytest.raises(ValueError, match="compile_budget_s"):
        OracleConfig(compile_budget_s=0.0)
    with pytest.raises(ValueError, match="cxx_compiler"):
        CompilePolicyConfig(cxx_compiler="   ")


def test_block_parallel_spec_and_empirical_distribution() -> None:
    spec = BlockParallelSpec(dp_shard=2, tp=4, sp=4)
    assert spec.total_group_size() == 8

    with pytest.raises(ValueError, match="sp"):
        BlockParallelSpec(tp=4, sp=2)

    dist = EmpiricalDistribution.from_samples([10.0, 12.0, 14.0, 20.0])
    assert dist.p50_us == 13.0
    assert dist.p95_us == 20.0
    assert dist.cvar95_us == 20.0
    assert OracleTable.size_bucket(100_000) == 131_072

    with pytest.raises(ValueError, match="at least one sample"):
        EmpiricalDistribution.from_samples([])


def test_task_graph_and_topology_json_serialization() -> None:
    graph = TaskGraph(
        units=[
            ExecUnit(
                id=0,
                archetype_id=0,
                fqn="layers.0",
                kind="Forward",
                layer_id=0,
                loop_iter=0,
                state_id=0,
                paired_forward=None,
                inputs=[],
                outputs=[0],
                precision=PrecisionSpec.bf16(),
            )
        ],
        values=[
            ValueSpec(
                id=0,
                name="h0",
                kind="Transient",
                producer=0,
                consumers=[],
                shape=[1, 4096, 4096],
                dtype_bytes=2,
                nbytes=33_554_432,
            )
        ],
        states=[
            StateSpec(
                id=0,
                name="layers.0",
                param_bytes=400_000_000,
                grad_bytes=400_000_000,
                opt_bytes=1_600_000_000,
                optimizer_kind="AdamW",
            )
        ],
        archetypes=[ArchetypeSpec(id=0, name="TransformerBlock")],
        wave=WaveTemplate.create(64, 32),
        shape_bucket_key="B1_S4096_D4096",
    )
    parsed = json.loads(graph.to_json())
    assert parsed["wave"]["num_microbatches"] == 64
    assert parsed["wave"]["warmup_microbatches"] == 16

    topo = ClusterTopology(
        nodes=[
            TopologyNode(
                id=0,
                kind="Gpu",
                name="gpu0",
                device_id=0,
                mem_capacity_bytes=141 * (1 << 30),
                domain_path=[0],
            )
        ],
        links=[
            FabricLink(
                id=0,
                src=0,
                dst=0,
                domain_id=0,
                bandwidth_bytes_per_us=450_000.0,
                base_latency_us=2.0,
            )
        ],
        domains=[TopologyDomain(id=0, name="node0", level=0, parent=None, member_devices=[0])],
        device_to_node={0: 0},
    )
    parsed_topo = json.loads(topo.to_json())
    assert len(parsed_topo["nodes"]) == 1
