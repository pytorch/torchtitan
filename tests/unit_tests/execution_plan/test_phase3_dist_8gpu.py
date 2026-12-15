# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Phase 3 8-GPU distributed verification suite for the sole native binary runtime.

Purpose and Design Rationale
----------------------------
Launched under ``torchrun --nproc_per_node=8`` on real H200 GPUs to verify end-to-end
numerical alignment, deadlock freedom, and OOM gate synchronization of
``ep_plan_<hash>.so`` across five distributed execution paradigms:
1. **DDP (8-GPU Replicated)** via native `ep_plan_<hash>.so` vs. single-GPU reference.
2. **FSDP2 ZeRO-3 (`reshard_after_forward=True`)** and **ZeRO-2 (`reshard_after_forward=False`)**
   via native `ep_plan_<hash>.so` vs. reference.
3. **2D HSDP (`2 x 4` replicate x shard)** via native `ep_plan_<hash>.so` vs. reference.
4. **8-Stage Pipeline Parallelism (`Zero-Bubble F / B_x / B_w`)** over directional
   dual-channel P2P (`src < dst` vs. `src > dst`) vs. single-GPU reference.
5. **Step-1 Unfused OOM Gate (`probe_step_with_oom_gate`)**: injects an artificial
   ``torch.OutOfMemoryError`` strictly on rank 3 and verifies that ALL 8 ranks catch
   ``ClusterOomError`` synchronously via 1-byte CPU Gloo barriers with zero NCCL hang.

Public API Overview
-------------------
Run directly via:
``torchrun --standalone --nproc_per_node=8 tests/unit_tests/execution_plan/test_phase3_dist_8gpu.py``
"""

import copy
import json
import os
import tempfile
import time
from dataclasses import asdict

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan.capture import (
    OptimizerSpec,
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    MemoryPoolConfig,
)
from torchtitan.distributed.execution_plan.ir import (
    BlockParallelSpec,
    ClusterTopology,
    EdgeLayoutSpec,
    OracleTable,
    PlanState,
    ScheduleSpec,
    StateResidency,
    UnitBinding,
    load_rust_core,
)
from torchtitan.distributed.execution_plan.runtime.engine import (
    ClusterOomError,
    ExecutionRuntime,
)
from torchtitan.distributed.execution_plan.topology_discovery import discover_cluster_topology


class TransformerBlock(nn.Module):
    """Minimal Transformer block for multi-GPU numerical verification."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class EightLayerStack(nn.Module):
    """Eight-layer stack enabling 8-stage PP, FSDP2, ZeRO-2, 2D HSDP, and DDP tests."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerBlock(dim) for _ in range(8)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _make_reference(
    model_init: nn.Module,
    full_mbs: list[torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    ref = copy.deepcopy(model_init).to(device=device, dtype=torch.float32)
    ref.zero_grad(set_to_none=True)
    losses: list[torch.Tensor] = []
    for x in full_mbs:
        y = ref(x.to(device))
        loss = y.float().pow(2).mean() / float(len(full_mbs))
        loss.backward()
        losses.append(loss.detach())
    grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters()}
    return torch.stack(losses).sum(), grads


def _compile_plan(
    captured: object,
    graph: object,
    topo: ClusterTopology,
    plan: PlanState,
    fingerprint: str,
) -> dict[str, object]:
    del captured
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
    assert tier1["metrics"]["feasible"], f"Plan {fingerprint} infeasible: {tier1['verification_error']}"
    return {
        "fingerprint": fingerprint,
        "plan": asdict(plan),
        "metrics": tier1["metrics"],
        "timeline": tier1["timeline"],
        "memory_offsets": tier1["memory_offsets"],
        "unified_pool_bytes_per_device": tier1["unified_pool_bytes_per_device"],
    }


def _verify_data_parallel_mode(
    *,
    mode_name: str,
    model_init: nn.Module,
    topo: ClusterTopology,
    rank: int,
    world_size: int,
    device: torch.device,
    cache_dir: str,
    dp_shard: int,
    dp_replicate: int,
    reshard_after_forward: bool,
) -> None:
    torch.manual_seed(2026)
    all_rank_mbs = [
        [torch.randn(2, 16, 64, dtype=torch.float32) for _ in range(2)]
        for _ in range(world_size)
    ]
    flat_all = [x for r_mbs in all_rank_mbs for x in r_mbs]
    ref_loss, ref_grads = _make_reference(model_init, flat_all, device)

    dut = copy.deepcopy(model_init).to(device=device, dtype=torch.float32)
    local_mbs = [x.to(device) for x in all_rank_mbs[rank]]
    captured = capture_model_graph(dut, (local_mbs[0],), optimizer_spec=OptimizerSpec("AdamW", 8))
    graph = build_task_graph(captured, num_microbatches=2, split_bw=(dp_shard == 1))

    all_devs = list(range(world_size))
    shard_axes = ["dp_shard"] if dp_shard > 1 else []
    if dp_shard > 1 and dp_replicate > 1:
        shard_axes = ["dp_replicate", "dp_shard"]

    plan = PlanState(
        seed_name=mode_name,
        unit_bindings=[
            UnitBinding(
                devices=all_devs,
                parallel=BlockParallelSpec(dp_shard=dp_shard, dp_replicate=dp_replicate),
                compile_mode="ExplicitPythonOp",
            )
            for _ in graph.units
        ],
        edge_layouts=[EdgeLayoutSpec() for _ in graph.values],
        state_residencies=[
            StateResidency(
                state_id=s.id,
                devices=all_devs,
                shard_axes=shard_axes,
                shard_group_size=dp_shard,
                reshard_after_forward=reshard_after_forward,
                cpu_offload=False,
            )
            for s in graph.states
        ],
        value_lifecycles=["Keep" for _ in graph.values],
        schedule=ScheduleSpec(
            unit_priority=[len(graph.units) - i for i in range(len(graph.units))],
            max_active_microbatches=2,
            defer_backward_weight=False,
            staggered_optimizer=False,
            cuda_graph_segments=[],
        ),
    )
    compiled = _compile_plan(captured, graph, topo, plan, f"p3dist{mode_name[:8]}01")
    runtime = ExecutionRuntime.from_compiled_plan(
        captured=captured,
        graph=graph,
        topology=topo,
        compiled_plan_dict=compiled,
        device=device,
        compile_policy=CompilePolicyConfig(artifact_cache_dir=cache_dir),
        memory_pool_cfg=MemoryPoolConfig(),
        enable_unified_pool=False,
    )
    try:
        res = runtime.probe_step_with_oom_gate(
            microbatches=[(x,) for x in local_mbs],
            loss_fn=lambda outs, _mb: outs[0].float().pow(2).mean(),
        )
        mean_loss = res.loss.detach().clone()
        dist.all_reduce(mean_loss, op=dist.ReduceOp.AVG)
        assert torch.allclose(mean_loss, ref_loss, atol=1e-4, rtol=1e-4), (
            f"[{mode_name}] loss mismatch: {mean_loss.item()} vs {ref_loss.item()}"
        )

        # Verify parameter gradients align with full-batch single-GPU reference.
        for name, p in dut.named_parameters():
            assert p.grad is not None, f"[{mode_name}] rank {rank} missing grad for {name}"
            g_full = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
            assert torch.allclose(g_full.float(), ref_grads[name].float(), atol=1e-3, rtol=1e-3), (
                f"[{mode_name}] rank {rank} grad mismatch on {name}: "
                f"max_diff={(g_full.float() - ref_grads[name].float()).abs().max().item()}"
            )
    finally:
        runtime.close()


def _verify_8stage_zb_pipeline(
    *,
    model_init: nn.Module,
    topo: ClusterTopology,
    rank: int,
    world_size: int,
    device: torch.device,
    cache_dir: str,
) -> None:
    torch.manual_seed(3030)
    num_mbs = 4
    mbs = [torch.randn(2, 16, 64, dtype=torch.float32) for _ in range(num_mbs)]
    ref_loss, ref_grads = _make_reference(model_init, mbs, device)

    dut = copy.deepcopy(model_init).to(device=device, dtype=torch.float32)
    captured = capture_model_graph(dut, (mbs[0].to(device),), optimizer_spec=OptimizerSpec("AdamW", 8))
    graph = build_task_graph(captured, num_microbatches=num_mbs, split_bw=True)

    # Bind layer i (Forward, BackwardInput, BackwardWeight) onto device i % world_size.
    unit_bindings = [
        UnitBinding(
            devices=[u.layer_id % world_size],
            parallel=BlockParallelSpec(),
            compile_mode="ExplicitPythonOp",
        )
        for u in graph.units
    ]
    state_residencies = [
        StateResidency(
            state_id=s.id,
            devices=[s.id % world_size],
            shard_axes=[],
            shard_group_size=1,
            reshard_after_forward=False,
            cpu_offload=False,
        )
        for s in graph.states
    ]
    plan = PlanState(
        seed_name="zb_pp8",
        unit_bindings=unit_bindings,
        edge_layouts=[EdgeLayoutSpec() for _ in graph.values],
        state_residencies=state_residencies,
        value_lifecycles=["Keep" for _ in graph.values],
        schedule=ScheduleSpec(
            unit_priority=[len(graph.units) - i for i in range(len(graph.units))],
            max_active_microbatches=num_mbs,
            defer_backward_weight=True,
            staggered_optimizer=False,
            cuda_graph_segments=[],
        ),
    )
    compiled = _compile_plan(captured, graph, topo, plan, "p3distzbpp800001")
    runtime = ExecutionRuntime.from_compiled_plan(
        captured=captured,
        graph=graph,
        topology=topo,
        compiled_plan_dict=compiled,
        device=device,
        compile_policy=CompilePolicyConfig(artifact_cache_dir=cache_dir),
        memory_pool_cfg=MemoryPoolConfig(),
        enable_unified_pool=True,
    )
    try:
        res = runtime.probe_step_with_oom_gate(
            microbatches=[(x.to(device),) for x in mbs],
            loss_fn=lambda outs, _mb: outs[0].float().pow(2).mean(),
        )
        if rank == world_size - 1:
            assert torch.allclose(res.loss, ref_loss, atol=1e-4, rtol=1e-4), (
                f"[zb_pp8] loss mismatch: {res.loss.item()} vs {ref_loss.item()}"
            )
        # Check gradients on the stage owned by this rank.
        owned_prefix = f"layers.{rank}."
        for name, p in dut.named_parameters():
            if name.startswith(owned_prefix):
                assert p.grad is not None, f"[zb_pp8] rank {rank} missing grad for {name}"
                assert torch.allclose(p.grad, ref_grads[name], atol=1e-4, rtol=1e-4), (
                    f"[zb_pp8] rank {rank} grad mismatch on {name}: "
                    f"max_diff={(p.grad - ref_grads[name]).abs().max().item()}"
                )
    finally:
        runtime.close()


def _verify_oom_gate_zero_hang(
    *,
    model_init: nn.Module,
    topo: ClusterTopology,
    rank: int,
    world_size: int,
    device: torch.device,
    cache_dir: str,
) -> None:
    dut = copy.deepcopy(model_init).to(device=device, dtype=torch.float32)
    x = torch.randn(2, 16, 64, device=device, dtype=torch.float32)
    captured = capture_model_graph(dut, (x,))
    graph = build_task_graph(captured, num_microbatches=1, split_bw=False)
    all_devs = list(range(world_size))
    plan = PlanState(
        seed_name="oom_gate_test",
        unit_bindings=[
            UnitBinding(
                devices=all_devs,
                parallel=BlockParallelSpec(dp_replicate=world_size),
                compile_mode="ExplicitPythonOp",
            )
            for _ in graph.units
        ],
        edge_layouts=[EdgeLayoutSpec() for _ in graph.values],
        state_residencies=[
            StateResidency(
                state_id=s.id,
                devices=all_devs,
                shard_axes=[],
                shard_group_size=1,
                reshard_after_forward=False,
                cpu_offload=False,
            )
            for s in graph.states
        ],
        value_lifecycles=["Keep" for _ in graph.values],
        schedule=ScheduleSpec(
            unit_priority=[len(graph.units) - i for i in range(len(graph.units))],
            max_active_microbatches=1,
            defer_backward_weight=False,
            staggered_optimizer=False,
            cuda_graph_segments=[],
        ),
    )
    compiled = _compile_plan(captured, graph, topo, plan, "p3distoomgate001")
    runtime = ExecutionRuntime.from_compiled_plan(
        captured=captured,
        graph=graph,
        topology=topo,
        compiled_plan_dict=compiled,
        device=device,
        compile_policy=CompilePolicyConfig(artifact_cache_dir=cache_dir),
        memory_pool_cfg=MemoryPoolConfig(),
        enable_unified_pool=False,
    )
    try:
        # Inject an OOM strictly on rank 3 at layer 2 to test cluster-wide Gloo abort.
        if rank == 3:
            orig_fwd = runtime.materialized.unit_runners[2].run_forward

            def _boom(*_args: object, **_kwargs: object) -> object:
                raise torch.OutOfMemoryError("Injected single-rank OOM on rank 3")

            runtime.materialized.unit_runners[2].run_forward = _boom  # type: ignore[method-assign]
            _ = orig_fwd

        t0 = time.perf_counter()
        caught = False
        try:
            runtime.probe_step_with_oom_gate(
                microbatches=[(x,)],
                loss_fn=lambda outs, _mb: outs[0].float().pow(2).mean(),
            )
        except ClusterOomError:
            caught = True
        elapsed = time.perf_counter() - t0
        assert caught, f"Rank {rank} failed to catch ClusterOomError synchronously!"
        assert elapsed < 10.0, f"OOM gate took too long ({elapsed:.2f}s)"
    finally:
        runtime.close()


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    cache_dir = os.path.join(tempfile.gettempdir(), "ep_p3_dist_cache")
    if rank == 0:
        os.makedirs(cache_dir, exist_ok=True)
    dist.barrier()

    topo = discover_cluster_topology(world_size=world_size)
    torch.manual_seed(42)
    base_model = EightLayerStack(dim=64)

    _verify_data_parallel_mode(
        mode_name="ddp8",
        model_init=base_model,
        topo=topo,
        rank=rank,
        world_size=world_size,
        device=device,
        cache_dir=cache_dir,
        dp_shard=1,
        dp_replicate=world_size,
        reshard_after_forward=False,
    )
    if rank == 0:
        print("PASS: DDP 8-GPU native plan alignment", flush=True)

    _verify_data_parallel_mode(
        mode_name="fsdp2_zero3",
        model_init=base_model,
        topo=topo,
        rank=rank,
        world_size=world_size,
        device=device,
        cache_dir=cache_dir,
        dp_shard=world_size,
        dp_replicate=1,
        reshard_after_forward=True,
    )
    if rank == 0:
        print("PASS: FSDP2 ZeRO-3 8-GPU native plan alignment", flush=True)

    _verify_data_parallel_mode(
        mode_name="fsdp2_zero2",
        model_init=base_model,
        topo=topo,
        rank=rank,
        world_size=world_size,
        device=device,
        cache_dir=cache_dir,
        dp_shard=world_size,
        dp_replicate=1,
        reshard_after_forward=False,
    )
    if rank == 0:
        print("PASS: FSDP2 ZeRO-2 8-GPU native plan alignment", flush=True)

    _verify_data_parallel_mode(
        mode_name="hsdp_2x4",
        model_init=base_model,
        topo=topo,
        rank=rank,
        world_size=world_size,
        device=device,
        cache_dir=cache_dir,
        dp_shard=4,
        dp_replicate=2,
        reshard_after_forward=True,
    )
    if rank == 0:
        print("PASS: 2D HSDP (2x4) 8-GPU native plan alignment", flush=True)

    _verify_8stage_zb_pipeline(
        model_init=base_model,
        topo=topo,
        rank=rank,
        world_size=world_size,
        device=device,
        cache_dir=cache_dir,
    )
    if rank == 0:
        print("PASS: 8-Stage Zero-Bubble F/Bx/Bw Pipeline native plan alignment", flush=True)

    _verify_oom_gate_zero_hang(
        model_init=base_model,
        topo=topo,
        rank=rank,
        world_size=world_size,
        device=device,
        cache_dir=cache_dir,
    )
    if rank == 0:
        print("PASS: Step-1 Unfused OOM Gate zero-hang synchronization across 8 GPUs", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
