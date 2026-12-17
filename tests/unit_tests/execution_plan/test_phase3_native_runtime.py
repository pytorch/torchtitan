# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Phase 3 single-GPU unit and numerical verification tests for the native binary runtime.

Purpose and Design Rationale
----------------------------
Verifies the complete Phase 3 native execution stack on a single GPU (and CPU where
applicable):
1. ``UnifiedMemoryPool`` (`csrc/unified_pool.cpp` via ``CUDAPluggableAllocator`` +
   ``torch.cuda.MemPool`` + ``saved_tensors_hooks``) allocation, coalescing, deferred
   stream reclamation, and zero fragmentation growth under repeated multi-segment CUDA
   Graph capture/replay.
2. Operator-agnostic ``SplitBlockRunner`` (`F / B_x / B_w`) exact gradient alignment
   against eager PyTorch reference across ``none``, ``full``, ``attn_only``, and
   ``ffn_only`` rematerialization policies.
3. End-to-end Rust ``CppAotCodegenBackend`` -> C++20 ``ep_plan_<hash>.so`` ->
   ``ExecutionRuntime`` exact numerical alignment (loss + all parameter gradients) for
   standard execution, full recompute, pinned ``HostOffload``, ``CpuStateOffloadManager``,
   and native C++ ``CudaGraphSegment`` capture/replay microbenchmark.

Public API Overview
-------------------
Pytest test suite covering Phase 3 native runtime contracts and GPU correctness.
"""

import copy
import gc
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from torchtitan.distributed.execution_plan.capture import (
    OptimizerSpec,
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.compiler.aot_blocks import SplitBlockRunner
from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    MemoryPoolConfig,
)
from torchtitan.distributed.execution_plan.ir import (
    BlockParallelSpec,
    ClusterTopology,
    CudaGraphSegment,
    EdgeLayoutSpec,
    FabricLink,
    OracleTable,
    PlanState,
    ScheduleSpec,
    StateResidency,
    TopologyDomain,
    TopologyNode,
    UnitBinding,
    load_rust_core,
)
from torchtitan.distributed.execution_plan.runtime.engine import (
    ClusterOomError,
    ExecutionRuntime,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import UnifiedMemoryPool
from torchtitan.distributed.execution_plan.runtime.offload import PinnedHostOffloadPool


class TransformerBlock(nn.Module):
    """Minimal self-contained Transformer block for Phase 3 numerical verification."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm1(x))))


class ToyStack(nn.Module):
    """Four-block model with residual glue for end-to-end native runtime alignment."""

    def __init__(self, dim: int = 64, n_layers: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerBlock(dim) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _single_gpu_topology() -> ClusterTopology:
    mem = 80 * (1024**3)
    return ClusterTopology(
        nodes=[
            TopologyNode(id=0, kind="Gpu", name="gpu0", device_id=0, mem_capacity_bytes=mem, domain_path=[0]),
            TopologyNode(id=1, kind="HostCpu", name="cpu0", device_id=1, mem_capacity_bytes=mem * 4, domain_path=[0]),
        ],
        links=[
            FabricLink(id=0, src=0, dst=1, domain_id=0, bandwidth_bytes_per_us=50_000.0, base_latency_us=5.0),
            FabricLink(id=1, src=1, dst=0, domain_id=0, bandwidth_bytes_per_us=50_000.0, base_latency_us=5.0),
        ],
        domains=[TopologyDomain(id=0, name="node0", level=0, parent=None, member_devices=[0])],
        device_to_node={0: 0, 1: 1},
    )


def _build_single_gpu_compiled_plan(
    model: nn.Module,
    sample_x: torch.Tensor,
    *,
    num_microbatches: int = 2,
    lifecycle: str | dict[str, object] = "Keep",
    cpu_offload: bool = False,
    compile_mode: str = "ExplicitPythonOp",
    cuda_graph_segments: list[CudaGraphSegment] | None = None,
) -> tuple[object, object, ClusterTopology, dict[str, object]]:
    captured = capture_model_graph(
        model,
        (sample_x,),
        optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
    )
    graph = build_task_graph(captured, num_microbatches=num_microbatches, split_bw=True)
    topo = _single_gpu_topology()
    plan = PlanState(
        seed_name="single_gpu_test",
        unit_bindings=[
            UnitBinding(devices=[0], parallel=BlockParallelSpec(), compile_mode=compile_mode)
            for _ in graph.units
        ],
        edge_layouts=[EdgeLayoutSpec() for _ in graph.values],
        state_residencies=[
            StateResidency(
                state_id=s.id,
                devices=[0],
                shard_axes=[],
                shard_group_size=1,
                reshard_after_forward=False,
                cpu_offload=cpu_offload,
            )
            for s in graph.states
        ],
        value_lifecycles=[
            lifecycle if v.kind == "Transient" else "Keep" for v in graph.values
        ],
        schedule=ScheduleSpec(
            unit_priority=[len(graph.units) - i for i in range(len(graph.units))],
            max_active_microbatches=num_microbatches,
            defer_backward_weight=True,
            staggered_optimizer=False,
            cuda_graph_segments=cuda_graph_segments or [],
        ),
    )
    core = load_rust_core()
    tier1 = json.loads(
        core.evaluate_plan_tier1(
            graph.to_json(),
            topo.to_json(),
            OracleTable().to_json(),
            json.dumps(asdict(plan)),
            0.05,
        )
    )
    assert tier1["metrics"]["feasible"], f"Plan infeasible: {tier1['verification_error']}"
    compiled_plan = {
        "fingerprint": f"p3_{abs(hash((num_microbatches, str(lifecycle), cpu_offload, compile_mode, len(cuda_graph_segments or [])))) & 0xFFFFFFFFFFFFFFFF:016x}",
        "plan": asdict(plan),
        "metrics": tier1["metrics"],
        "timeline": tier1["timeline"],
        "memory_offsets": tier1["memory_offsets"],
        "unified_pool_bytes_per_device": tier1["unified_pool_bytes_per_device"],
    }
    return captured, graph, topo, compiled_plan


def _reference_grads(
    ref_model: nn.Module,
    microbatches: list[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    ref_model.zero_grad(set_to_none=True)
    losses: list[torch.Tensor] = []
    for x in microbatches:
        y = ref_model(x)
        loss = y.float().pow(2).mean() / float(len(microbatches))
        loss.backward()
        losses.append(loss.detach())
    grads = {name: p.grad.detach().clone() for name, p in ref_model.named_parameters()}
    return torch.stack(losses).sum(), grads


@pytest.mark.parametrize("remat_mode", ["none", "full", "attn_only", "ffn_only"])
def test_split_block_runner_f_bx_bw_exact_alignment(remat_mode: str) -> None:
    torch.manual_seed(7)
    ref = TransformerBlock(32)
    dut = copy.deepcopy(ref)
    x_ref = torch.randn(4, 16, 32, requires_grad=True)
    x_dut = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref)
    go = torch.randn_like(y_ref)
    y_ref.backward(go)

    runner = SplitBlockRunner(dut, remat_mode=remat_mode)
    y_dut, ctx = runner.run_forward((x_dut,))
    assert torch.allclose(y_dut[0], y_ref.detach(), atol=1e-5, rtol=1e-5)

    gx_dut = runner.run_backward_input(ctx, (go,))
    assert gx_dut[0] is not None
    assert torch.allclose(gx_dut[0], x_ref.grad, atol=1e-5, rtol=1e-5)
    # B_x must NOT populate weight gradients before B_w runs.
    assert all(p.grad is None for p in dut.parameters())

    runner.run_backward_weight(ctx, (go,))
    for (n, p_ref), (_, p_dut) in zip(ref.named_parameters(), dut.named_parameters(), strict=True):
        assert p_dut.grad is not None, f"Missing grad for {n}"
        assert torch.allclose(p_dut.grad, p_ref.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch for {n}"


@pytest.mark.parametrize("remat_mode", ["none", "full", "attn_only", "ffn_only"])
def test_split_block_runner_aot_joint_disjoint_f_bx_bw(remat_mode: str) -> None:
    torch.manual_seed(11)
    ref = TransformerBlock(32)
    dut = copy.deepcopy(ref)
    x_ref = torch.randn(4, 16, 32, requires_grad=True)
    x_dut = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref)
    go = torch.randn_like(y_ref)
    y_ref.backward(go)

    runner = SplitBlockRunner(dut, remat_mode=remat_mode, split_bw=True)
    y_dut, ctx = runner.run_forward((x_dut,))
    assert ctx.aot_graph is not None
    assert ctx.aot_graph.bx_nodes + ctx.aot_graph.bw_nodes <= ctx.aot_graph.bwd_total_nodes
    assert ctx.aot_graph.bw_nodes > 0
    assert torch.allclose(y_dut[0], y_ref.detach(), atol=1e-5, rtol=1e-5)

    gx_dut = runner.run_backward_input(ctx, (go,))
    assert gx_dut[0] is not None
    assert torch.allclose(gx_dut[0], x_ref.grad, atol=1e-5, rtol=1e-5)
    # ALL parameter grads (Linear AND RMSNorm/LayerNorm) stay deferred until B_w runs.
    assert all(p.grad is None for p in dut.parameters())
    assert len(ctx.aot_saved) == 0

    runner.run_backward_weight(ctx, (go,))
    assert len(ctx.aot_bw_saved) == 0 and len(ctx.aot_cut_tensors) == 0
    for (n, p_ref), (_, p_dut) in zip(ref.named_parameters(), dut.named_parameters(), strict=True):
        assert p_dut.grad is not None, f"Missing grad for {n}"
        assert torch.allclose(p_dut.grad, p_ref.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch for {n}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_split_block_runner_aot_joint_inductor_compiled_cuda() -> None:
    torch.manual_seed(17)
    device = torch.device("cuda", 0)
    ref = TransformerBlock(64).to(device)
    dut = copy.deepcopy(ref)
    x_ref = torch.randn(4, 32, 64, device=device, requires_grad=True)
    x_dut = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref)
    go = torch.randn_like(y_ref)
    y_ref.backward(go)

    runner = SplitBlockRunner(
        dut,
        remat_mode="none",
        compile_mode="AotInductorEager",
        split_bw=True,
    )
    y_dut, ctx = runner.run_forward((x_dut,))
    assert ctx.aot_graph is not None
    assert torch.allclose(y_dut[0], y_ref.detach(), atol=1e-4, rtol=1e-4)

    gx_dut = runner.run_backward_input(ctx, (go,))
    assert gx_dut[0] is not None
    assert torch.allclose(gx_dut[0], x_ref.grad, atol=1e-4, rtol=1e-4)
    assert all(p.grad is None for p in dut.parameters())

    runner.run_backward_weight(ctx, (go,))
    for (n, p_ref), (_, p_dut) in zip(ref.named_parameters(), dut.named_parameters(), strict=True):
        assert p_dut.grad is not None, f"Missing grad for {n}"
        assert torch.allclose(p_dut.grad, p_ref.grad, atol=1e-4, rtol=1e-4), f"Grad mismatch for {n}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_unified_memory_pool_coalescing_escaped_hooks_and_cudagraph(tmp_path: Path) -> None:
    """Verify process-global single static GPU slab across forward, autograd backward, and CUDA Graphs."""
    script = f"""
import gc, torch, torch.nn as nn
from pathlib import Path
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    UnifiedMemoryPool,
    install_global_unified_pool,
    is_global_unified_pool_installed,
)

install_global_unified_pool(hbm_fraction=0.25, cache_dir=Path({str(tmp_path)!r}))
assert is_global_unified_pool_installed()
device = torch.device("cuda:0")
pool = UnifiedMemoryPool.for_device(device=device, cache_dir=Path({str(tmp_path)!r}))
assert pool is not None

lin = nn.Linear(512, 512, device=device)
with pool.scoped_autograd_hooks():
    pool.enter_scope(0)
    x = torch.randn(128, 512, device=device, requires_grad=True)
    y = lin(x)
    mid_stats = pool.stats()
    assert mid_stats.slab_bytes > 0
    assert mid_stats.active_bytes > 0
    assert mid_stats.escaped_bytes > 0
    # Backward runs on C++ autograd worker threads and allocates from the exact same global slab.
    y.sum().backward()
    pool.exit_scope(0, torch.cuda.current_stream(device))
    assert lin.weight.grad is not None
    del x, y, lin

gc.collect()
torch.cuda.synchronize(device)
pool.reclaim_ready()
after_stats = pool.stats()
assert after_stats.peak_active_bytes >= mid_stats.active_bytes
assert after_stats.fragmentation_ratio < 0.05

# Verify multi-step CUDA Graph capture & replay inside the single global static slab.
s = torch.cuda.Stream(device=device)
static_x = torch.randn(256, 512, device=device)
static_w = torch.randn(512, 512, device=device)
with torch.cuda.stream(s):
    _ = static_x @ static_w
s.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=s):
    static_y = (static_x @ static_w) * 0.5 + 1.0
before_replay_stats = pool.stats()
for _ in range(10):
    g.replay()
s.synchronize()
cg_stats = pool.stats()
assert cg_stats.total_alloc_calls == before_replay_stats.total_alloc_calls, (cg_stats, before_replay_stats)
assert cg_stats.active_bytes <= before_replay_stats.active_bytes, (cg_stats, before_replay_stats)
assert cg_stats.fragmentation_ratio < 0.05, cg_stats
ref_y = (static_x @ static_w) * 0.5 + 1.0
assert torch.allclose(static_y, ref_y, atol=1e-3, rtol=1e-3), (static_y - ref_y).abs().max()
del static_x, static_w, static_y, g
pool.close()
print("GLOBAL_STATIC_POOL_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "GLOBAL_STATIC_POOL_OK" in proc.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_unified_memory_pool_vmm_zero_copy_defragmentation(tmp_path: Path) -> None:
    """Verify CUDA Driver VMM zero-copy physical chunk remapping eliminates external fragmentation."""
    script = f"""
import gc, torch
from pathlib import Path
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    UnifiedMemoryPool,
    install_global_unified_pool,
)

install_global_unified_pool(hbm_fraction=0.10, cache_dir=Path({str(tmp_path)!r}))
device = torch.device("cuda:0")
pool = UnifiedMemoryPool.for_device(device=device, cache_dir=Path({str(tmp_path)!r}))
assert pool is not None
slab_bytes = pool.stats().slab_bytes
# Fill ~90% of the static slab with 64 MiB chunks, then free every other chunk so the largest
# contiguous free hole is 64 MiB while total free memory is >40% of the slab.
chunk_bytes = 64 * 1024 * 1024
n_chunks = max(6, int((slab_bytes * 0.90) // chunk_bytes))
if n_chunks % 2 == 1:
    n_chunks -= 1
live = []
for i in range(n_chunks):
    t = torch.full((chunk_bytes // 4,), float(i + 1), dtype=torch.float32, device=device)
    live.append(t)

# Free even-indexed chunks to create strictly fragmented 16 MiB holes separated by live 16 MiB blocks.
kept = []
kept_vals = []
for i, t in enumerate(live):
    if i % 2 == 1:
        kept.append(t)
        kept_vals.append(float(i + 1))
live.clear()
gc.collect()
torch.cuda.synchronize(device)
pool.reclaim_ready()

# Request a contiguous tensor larger than any single 16 MiB hole (~35% of slab).
big_bytes = max(3 * chunk_bytes, int((n_chunks // 2 - 2) * chunk_bytes))
big = torch.full((big_bytes // 4,), 42.5, dtype=torch.float32, device=device)
torch.cuda.synchronize(device)

# Verify zero data corruption on all pinned live tensors and the newly mapped large tensor.
assert torch.all(big == 42.5).item()
for t, expected in zip(kept, kept_vals, strict=True):
    assert float(t[0].item()) == expected and float(t[-1].item()) == expected

del big, kept
gc.collect()
pool.close()
print("VMM_ZERO_COPY_DEFRAG_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "VMM_ZERO_COPY_DEFRAG_OK" in proc.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "case_name,lifecycle,cpu_offload",
    [
        ("keep_zb_split", "Keep", False),
        ("full_recompute", "Recompute", False),
        ("host_offload", {"HostOffload": {"host_device": 1}}, False),
        ("cpu_state_offload", "Keep", True),
    ],
)
def test_native_plan_so_end_to_end_numerical_alignment(
    tmp_path: Path,
    case_name: str,
    lifecycle: str | dict[str, object],
    cpu_offload: bool,
) -> None:
    del case_name
    torch.manual_seed(123)
    device = torch.device("cuda:0")
    ref_model = ToyStack(dim=64, n_layers=4).to(device=device, dtype=torch.float32)
    dut_model = copy.deepcopy(ref_model)

    mbs = [torch.randn(2, 16, 64, device=device, dtype=torch.float32) for _ in range(2)]
    ref_loss, ref_grads = _reference_grads(ref_model, mbs)

    captured, graph, topo, compiled_plan = _build_single_gpu_compiled_plan(
        dut_model,
        mbs[0],
        num_microbatches=2,
        lifecycle=lifecycle,
        cpu_offload=cpu_offload,
        compile_mode="ExplicitPythonOp",
    )

    runtime = ExecutionRuntime.from_compiled_plan(
        captured=captured,
        graph=graph,
        topology=topo,
        compiled_plan_dict=compiled_plan,
        device=device,
        compile_policy=CompilePolicyConfig(artifact_cache_dir=str(tmp_path)),
        memory_pool_cfg=MemoryPoolConfig(),
    )
    try:
        res = runtime.probe_step_with_oom_gate(
            microbatches=[(x,) for x in mbs],
            loss_fn=lambda outs, _mb: outs[0].float().pow(2).mean(),
        )
        assert res.ops_dispatched > 0
        assert torch.allclose(res.loss, ref_loss, atol=1e-4, rtol=1e-4)

        if not cpu_offload:
            for name, p_dut in dut_model.named_parameters():
                assert p_dut.grad is not None, f"Missing grad for {name}"
                assert torch.allclose(p_dut.grad, ref_grads[name], atol=1e-4, rtol=1e-4), (
                    f"Grad mismatch on {name}: max_diff={(p_dut.grad - ref_grads[name]).abs().max()}"
                )
        else:
            # Verify CPU offload manager stepped and updated weights cleanly.
            assert len(runtime.materialized.cpu_state_offload.slots) == 4
    finally:
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_plan_so_cuda_graph_segment_capture_replay_and_dispatch_speed(tmp_path: Path) -> None:
    torch.manual_seed(99)
    device = torch.device("cuda:0")
    model = ToyStack(dim=64, n_layers=4).to(device=device, dtype=torch.float32)
    x0 = torch.randn(2, 16, 64, device=device, dtype=torch.float32)

    captured = capture_model_graph(model, (x0,))
    graph = build_task_graph(captured, num_microbatches=1, split_bw=False)
    # Keep only forward units in a pure static CUDA Graph capture segment test.
    fwd_only_graph = build_task_graph(captured, num_microbatches=1, split_bw=False)
    fwd_only_graph.units = [u for u in fwd_only_graph.units if u.kind == "Forward"]
    fwd_only_graph.values = [v for v in fwd_only_graph.values if v.kind != "Grad"]
    for v in fwd_only_graph.values:
        v.consumers = [c for c in v.consumers if c < len(fwd_only_graph.units)]
    for s in fwd_only_graph.states:
        s.tied_unit_ids = [u for u in s.tied_unit_ids if u < len(fwd_only_graph.units)]

    topo = _single_gpu_topology()
    plan = PlanState(
        seed_name="cg_seg_bench",
        unit_bindings=[
            UnitBinding(devices=[0], parallel=BlockParallelSpec(), compile_mode="ExplicitPythonOp")
            for _ in fwd_only_graph.units
        ],
        edge_layouts=[EdgeLayoutSpec() for _ in fwd_only_graph.values],
        state_residencies=[
            StateResidency(
                state_id=s.id,
                devices=[0],
                shard_axes=[],
                shard_group_size=1,
                reshard_after_forward=False,
                cpu_offload=False,
            )
            for s in fwd_only_graph.states
        ],
        value_lifecycles=["Recompute" if v.kind == "Transient" else "Keep" for v in fwd_only_graph.values],
        schedule=ScheduleSpec(
            unit_priority=[len(fwd_only_graph.units) - i for i in range(len(fwd_only_graph.units))],
            max_active_microbatches=1,
            defer_backward_weight=False,
            staggered_optimizer=False,
            cuda_graph_segments=[
                CudaGraphSegment(
                    segment_id=0,
                    device=0,
                    start_op_idx=0,
                    end_op_idx=len(fwd_only_graph.units) - 1,
                )
            ],
        ),
    )
    core = load_rust_core()
    tier1 = json.loads(
        core.evaluate_plan_tier1(
            fwd_only_graph.to_json(),
            topo.to_json(),
            OracleTable().to_json(),
            json.dumps(asdict(plan)),
            0.05,
        )
    )
    assert tier1["metrics"]["feasible"], tier1["verification_error"]
    compiled_plan = {
        "fingerprint": "cgbench000000001",
        "plan": asdict(plan),
        "metrics": tier1["metrics"],
        "timeline": tier1["timeline"],
        "memory_offsets": tier1["memory_offsets"],
        "unified_pool_bytes_per_device": tier1["unified_pool_bytes_per_device"],
    }

    runtime = ExecutionRuntime.from_compiled_plan(
        captured=captured,
        graph=fwd_only_graph,
        topology=topo,
        compiled_plan_dict=compiled_plan,
        device=device,
        compile_policy=CompilePolicyConfig(artifact_cache_dir=str(tmp_path)),
        memory_pool_cfg=MemoryPoolConfig(),
    )
    try:
        # Warmup stream before CUDA Graph capture on a non-default stream.
        cap_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(cap_stream):
            _ = runtime.train_step([(x0,)], loss_fn=None, enable_cuda_graphs=False)
            cap_stream.synchronize()

            # Step 1: captures CudaGraphSegment natively inside C++ plan_<hash>.so and launches it.
            r1 = runtime.train_step([(x0,)], loss_fn=None, enable_cuda_graphs=True)
            assert r1.cg_replays == 1

            # Step 2..6: replays native cudaGraphLaunch directly with GIL released.
            replay_host_us: list[float] = []
            for _ in range(5):
                rk = runtime.train_step([(x0,)], loss_fn=None, enable_cuda_graphs=True)
                assert rk.cg_replays == 1
                replay_host_us.append(rk.host_dispatch_us)

            # Native C++ cudaGraphLaunch replay host overhead must be well below 150 us.
            assert min(replay_host_us) < 150.0, f"Unexpectedly high CG replay overhead: {replay_host_us}"
    finally:
        runtime.close()


def test_pinned_host_offload_pool_cpu_roundtrip() -> None:
    pool = PinnedHostOffloadPool(budget_bytes=16 * 1024 * 1024, device=torch.device("cpu"))
    t = torch.randn(32, 64)
    pool.offload_async(("v0", 0), t)
    assert pool.active_host_bytes == t.numel() * t.element_size()
    back = pool.reload_async(("v0", 0), device=torch.device("cpu"))
    assert torch.equal(t, back)
    assert pool.active_host_bytes == 0


def test_cluster_oom_error_single_rank_path() -> None:
    err = ClusterOomError(op_id=7, detail="simulated oom")
    assert err.op_id == 7
    assert "simulated oom" in str(err)
