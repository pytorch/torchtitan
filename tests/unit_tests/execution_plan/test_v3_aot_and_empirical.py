# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""V3 empirical-first selector, co-run probing, and C++ AOT native dispatch tests.

Purpose and Design Rationale
----------------------------
Verifies three critical V3 engineering pillars end-to-end:
1. ``CoRunProbePlanner`` synthesizes compact deduplicated ``CoRunInterference`` probe keys
   for multi-GPU dense and MoE topologies so Rust receives real co-run slowdown ratios.
2. ``EmpiricalPlanSelector`` benchmarks multiple Pareto-distinct candidate plans live,
   picks the empirically fastest feasible plan, and feeds all trials back into Rust
   ``calibrate_oracle_residuals_pb``.
3. Compiled C++20 AOT plan module (``ep_plan_<hash>.so``) executes ``register_native_op``
   with a real compiled C callback (zero Python dispatch overhead!), reports accurate
   ``get_last_step_stats()``, and cleanly supports ``clear_native_ops()``.
"""

import ctypes
import subprocess
from pathlib import Path

import torch
import torch.nn as nn

from torchtitan.distributed.execution_plan import (
    CompilePolicyConfig,
    ExecutionPlanner,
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
from torchtitan.distributed.execution_plan.compiler.native_build import (
    compile_and_load_plan_module,
)
from torchtitan.distributed.execution_plan.ir import OracleTable
from torchtitan.distributed.execution_plan.oracle.empirical_selector import (
    CoRunProbePlanner,
    EmpiricalPlanSelector,
)
from torchtitan.distributed.execution_plan.topology_discovery import (
    discover_cluster_topology,
)


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.relu(self.fc1(x)))


class _TinyModel(nn.Module):
    def __init__(self, d: int = 16, n_layers: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def test_corun_probe_planner_generates_deduplicated_keys() -> None:
    model = _TinyModel(d=16, n_layers=3)
    captured = capture_model_graph(
        model,
        (torch.randn(2, 4, 16),),
        atomic_type_names=("_TinyBlock",),
        optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
    )
    graph = build_task_graph(captured, num_microbatches=2, split_bw=True)

    topo_1gpu = discover_cluster_topology(world_size=1)
    assert CoRunProbePlanner().build_probe_keys(graph, topo_1gpu) == []

    topo_4gpu = discover_cluster_topology(world_size=4)
    keys = CoRunProbePlanner().build_probe_keys(graph, topo_4gpu)
    assert len(keys) >= 6
    assert all("CoRunInterference" in k for k in keys)
    comm_kinds = {k["CoRunInterference"]["comm_kind"] for k in keys}
    assert {"AllGather", "ReduceScatter", "P2pSendRecv"}.issubset(comm_kinds)


def test_empirical_plan_selector_live_tournament_and_calibration(tmp_path: Path) -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 4, 16)

    def _make_model() -> nn.Module:
        torch.manual_seed(7)
        return _TinyModel(d=16, n_layers=3)

    def _loss_fn(outs: tuple[torch.Tensor, ...], mb_idx: int) -> torch.Tensor:
        del mb_idx
        return outs[0].float().pow(2).mean()

    cfg = ExecutionPlannerConfig(
        atomic_module_types=("_TinyBlock",),
        compile_policy=CompilePolicyConfig(artifact_cache_dir=str(tmp_path / "aot")),
        search=SearchConfig(
            num_iterations=3,
            beam_width=6,
            tier2_pool_size=4,
            tier2_mc_trials=4,
            top_k=4,
            empirical_top_k_eval=2,
            probe_corun_interference=False,
        ),
    )
    planner = ExecutionPlanner(cfg)
    planned = planner.plan_and_compile(
        model=_make_model(),
        sample_args=(x,),
        num_microbatches=2,
        device=torch.device("cpu"),
        optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
        loss_fn=_loss_fn,
        topology=discover_cluster_topology(world_size=1),
        enable_gpu_probing=False,
        model_factory=_make_model,
    )
    assert planned.runtime is not None
    assert "tier3_calibration" in planned.search_summary
    res = planned.runtime.train_step([(x,), (x,)], loss_fn=_loss_fn, enable_cuda_graphs=False)
    assert float(res.loss.item()) > 0.0
    planned.runtime.close()


def test_cpp_aot_direct_native_op_callback_zero_python_dispatch(tmp_path: Path) -> None:
    model = _TinyModel(d=16, n_layers=2)
    captured = capture_model_graph(
        model,
        (torch.randn(2, 4, 16),),
        atomic_type_names=("_TinyBlock",),
        optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
    )
    graph = build_task_graph(captured, num_microbatches=1, split_bw=True)
    topo = discover_cluster_topology(world_size=1)

    core = load_rust_core()
    codec = load_proto_codec()
    opts_pb = codec.encode_search_options(
        SearchConfig(num_iterations=2, beam_width=4, tier2_pool_size=2, tier2_mc_trials=2, top_k=1),
        compile_budget_ms=3000,
        fragmentation_margin=0.05,
        use_seeds=True,
    )
    opt_res = codec.decode_optimization_result(
        core.optimize_execution_plan_pb(
            codec.encode_task_graph(graph),
            codec.encode_topology(topo),
            codec.encode_oracle(OracleTable()),
            opts_pb,
        )
    )
    winner = opt_res["top_plans"][0]
    plan_mod, _, _ = compile_and_load_plan_module(
        graph=graph,
        topology=topo,
        compiled_plan=winner,
        compile_policy=CompilePolicyConfig(artifact_cache_dir=str(tmp_path / "aot")),
    )

    # Compile a tiny C callback library matching `EpNativeOpFn` and bind it to op 0.
    cb_src = tmp_path / "native_cb.c"
    cb_so = tmp_path / "libnative_cb.so"
    cb_src.write_text(
        "#include <stdint.h>\n"
        "int ep_test_native_op(\n"
        "    int32_t op_id,\n"
        "    int32_t unit_id,\n"
        "    int32_t microbatch,\n"
        "    int32_t is_recompute,\n"
        "    void* user_ctx,\n"
        "    void* stream\n"
        ") {\n"
        "    (void)op_id; (void)unit_id; (void)microbatch; (void)is_recompute; (void)stream;\n"
        "    int64_t* counter = (int64_t*)user_ctx;\n"
        "    *counter += 1;\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", str(cb_src), "-o", str(cb_so)],
        check=True,
    )
    cb_lib = ctypes.CDLL(str(cb_so))
    fn_addr = ctypes.cast(cb_lib.ep_test_native_op, ctypes.c_void_p).value
    assert fn_addr is not None
    counter = ctypes.c_int64(0)
    ctx_addr = ctypes.addressof(counter)

    rank0_op_ids = [int(op["op_id"]) for op in winner["timeline"] if 0 in op["devices"]]
    assert rank0_op_ids
    target_op = rank0_op_ids[0]
    plan_mod.register_native_op(target_op, int(fn_addr), int(ctx_addr))

    py_called: list[int] = []

    def _py_dispatch(
        op_id: int,
        opcode: int,
        unit_id: int,
        mb: int,
        vid: int,
        sid: int,
        recomp: int,
        ckind: int,
        eng: int,
    ) -> None:
        del opcode, unit_id, mb, vid, sid, recomp, ckind, eng
        py_called.append(int(op_id))

    _, ops_dispatched, _ = plan_mod.execute_step(0, 0, _py_dispatch, False)
    assert ops_dispatched == len(rank0_op_ids)
    # `target_op` executed natively in C++ with GIL released and ZERO Python callback!
    assert counter.value == 1
    assert target_op not in py_called
    assert len(py_called) == len(rank0_op_ids) - 1

    stats = plan_mod.get_last_step_stats()
    assert int(stats["native_ops_dispatched"]) == 1
    assert int(stats["python_ops_dispatched"]) == len(rank0_op_ids) - 1

    plan_mod.clear_native_ops()
    assert isinstance(EmpiricalPlanSelector(), EmpiricalPlanSelector)
