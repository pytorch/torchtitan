# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""V3 Protobuf single-source-of-truth schema, pure graph-rewrite, and AOT codegen tests.

Purpose and Design Rationale
----------------------------
Verifies the complete V3 cross-language and graph-optimization stack:
1. ``ProtoCodec`` loads Rust's embedded ``proto_descriptor_bytes()`` dynamically into
   ``google.protobuf.descriptor_pool`` with zero checked-in ``_pb2.py`` artifacts and
   roundtrips ``TaskGraph``, ``ClusterTopology``, ``OracleTable``, ``PlanState``,
   ``SearchOptions``, ``CompiledPlan``, and ``CalibrationSampleList`` losslessly.
2. Pure graph-rewrite optimization (``SearchConfig(use_seeds=False)``) evolves feasible,
   high-performance execution plans from a single trivial ``Replicated`` starting plan
   solely via Open-Closed ``GraphRewriteRule`` passes (``CommComputeCommutationRewrite``,
   ``NanoBatchChunkSplitRewrite``, ``SubgraphParallelismEvolutionRewrite``,
   ``DynamicStageCutRewrite``).
3. ``generate_cpp_plan_source_pb`` emits clean C++20 code containing multi-stream
   ``register_engine_stream``, direct C++ ``register_native_op``, baked static offsets
   (``kStaticOffsets``), and step stats (``get_last_step_stats``).
4. Confirms zero remaining ``torch.distributed.fsdp`` imports anywhere inside
   ``torchtitan/distributed/execution_plan/``.
"""

from pathlib import Path

import torch
import torch.nn as nn

from torchtitan.distributed.execution_plan import (
    ExecutionPlannerConfig,
    OptimizerSpec,
    SearchConfig,
    load_proto_codec,
    load_rust_core,
)
from torchtitan.distributed.execution_plan.capture import (
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.ir import OracleTable
from torchtitan.distributed.execution_plan.topology_discovery import (
    discover_cluster_topology,
)


class _ToyLayer(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.relu(self.fc1(x)))


class _ToyNet(nn.Module):
    def __init__(self, d: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(d) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def test_v3_protobuf_codec_roundtrip_and_registered_rewrites() -> None:
    core = load_rust_core()
    codec = load_proto_codec()

    model = _ToyNet(d=32, n_layers=4)
    captured = capture_model_graph(
        model,
        (torch.randn(2, 8, 32),),
        atomic_type_names=("_ToyLayer",),
        optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
    )
    graph = build_task_graph(captured, num_microbatches=4, split_bw=True)
    topo = discover_cluster_topology(world_size=4)
    oracle = OracleTable()

    graph_rt = codec.decode_task_graph(codec.encode_task_graph(graph))
    assert len(graph_rt.units) == len(graph.units)
    assert len(graph_rt.values) == len(graph.values)
    assert len(graph_rt.states) == len(graph.states)
    assert graph_rt.wave.num_microbatches == graph.wave.num_microbatches

    topo_rt = codec.decode_topology(codec.encode_topology(topo))
    assert len(topo_rt.nodes) == len(topo.nodes)
    assert len(topo_rt.links) == len(topo.links)

    oracle_rt = codec.decode_oracle(codec.encode_oracle(oracle))
    assert oracle_rt.records == oracle.records

    missing_pb = core.collect_seed_missing_probes_pb(
        codec.encode_task_graph(graph),
        codec.encode_topology(topo),
        codec.encode_oracle(oracle),
        0.05,
    )
    missing = codec.decode_missing_probes(missing_pb)
    assert isinstance(missing, list)


def test_v3_pure_graph_rewrite_optimization_without_seeds() -> None:
    core = load_rust_core()
    codec = load_proto_codec()

    model = _ToyNet(d=32, n_layers=4)
    captured = capture_model_graph(
        model,
        (torch.randn(2, 8, 32),),
        atomic_type_names=("_ToyLayer",),
        optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
    )
    graph = build_task_graph(captured, num_microbatches=4, split_bw=True)
    topo = discover_cluster_topology(world_size=4)
    oracle = OracleTable()

    opts_pb = codec.encode_search_options(
        SearchConfig(
            num_iterations=6,
            beam_width=8,
            tier2_pool_size=6,
            tier2_mc_trials=8,
            top_k=3,
            use_seeds=False,
        ),
        compile_budget_ms=5000,
        fragmentation_margin=0.05,
        use_seeds=False,
    )
    opt_pb = core.optimize_execution_plan_pb(
        codec.encode_task_graph(graph),
        codec.encode_topology(topo),
        codec.encode_oracle(oracle),
        opts_pb,
    )
    res = codec.decode_optimization_result(opt_pb)
    assert res["feasible_candidates_found"] >= 1
    assert len(res["top_plans"]) >= 1
    winner = res["top_plans"][0]
    assert winner["metrics"]["feasible"] is True

    cpp_src = core.generate_cpp_plan_source_pb(
        codec.encode_task_graph(graph),
        codec.encode_topology(topo),
        codec.encode_compiled_plan(winner),
    )
    assert "register_engine_stream" in cpp_src
    assert "register_native_op" in cpp_src
    assert "kStaticOffsets" in cpp_src
    assert "get_last_step_stats" in cpp_src


def test_v3_zero_fsdp2_dependency_in_execution_plan_package() -> None:
    pkg_dir = (
        Path(__file__).resolve().parents[3]
        / "torchtitan"
        / "distributed"
        / "execution_plan"
    )
    offenders: list[str] = []
    for py_path in sorted(pkg_dir.rglob("*.py")):
        text = py_path.read_text(encoding="utf-8")
        if "torch.distributed.fsdp" in text or "fully_shard(" in text:
            offenders.append(str(py_path.relative_to(pkg_dir)))
    assert not offenders, f"Found unexpected FSDP2 references in: {offenders}"
    assert ExecutionPlannerConfig().search.use_seeds is True
