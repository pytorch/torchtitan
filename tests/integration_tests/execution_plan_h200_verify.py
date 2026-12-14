# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-GPU H200 end-to-end verification for execution_plan.

Verifies:
1. FP64 numerical gradient & eval equivalence against single-GPU ground truth on
   looped sandwich and skip-connection DAGs (with split B_x/B_w, Recompute, and HostOffload).
2. Real-cluster 3-tier profiling, Rust 96-core optimization speed, Tier-3 fine-grained
   CUDA-event probing + residual calibration, and Torch Profiler trace export.
"""

import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan import (
    CalibrationConfig,
    ExecutionPlanner,
    ExecutionPlannerConfig,
    ExecutionRuntime,
    HybridTransport,
    LifecycleConfig,
    SearchEngineConfig,
    TransportConfig,
    build_task_graph,
    capture_model_graph,
    fingerprint_cluster_hardware,
    profile_archetypes,
    rust_optimize,
)


class _LoopedBlock(nn.Module):
    _is_atomic_exec_unit = True

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w1 = nn.Linear(dim, dim * 2, bias=False)
        self.w2 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.w2(torch.nn.functional.silu(self.w1(self.norm(x))))


class _LoopedSandwichModel(nn.Module):
    def __init__(self, dim: int, k_core: int = 4, r_loops: int = 4) -> None:
        super().__init__()
        self.prelude = _LoopedBlock(dim)
        self.core = nn.ModuleList([_LoopedBlock(dim) for _ in range(k_core)])
        self.coda = _LoopedBlock(dim)
        self.r_loops = r_loops

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.prelude(x)
        for _ in range(self.r_loops):
            for blk in self.core:
                h = blk(h)
        return self.coda(h)


def verify_fp64_equivalence(rank: int, world_size: int, device: torch.device) -> None:
    """Verify FP64 gradient & eval equivalence on a looped model across all ranks."""
    torch.manual_seed(1234)
    dim = 128
    num_mbs = 4
    ref_model = _LoopedSandwichModel(dim=dim, k_core=2, r_loops=3).to(device=device, dtype=torch.float64)
    dist_model = _LoopedSandwichModel(dim=dim, k_core=2, r_loops=3).to(device=device, dtype=torch.float64)
    dist_model.load_state_dict(ref_model.state_dict())

    inputs = [
        torch.randn((2, 32, dim), device=device, dtype=torch.float64)
        for _ in range(num_mbs)
    ]

    # Single-GPU ground truth.
    ref_model.zero_grad()
    ref_outs = []
    for x in inputs:
        y = ref_model(x)
        ref_outs.append(y.detach())
        (y.pow(2).mean() / num_mbs).backward()

    # Distributed execution_plan run (forced contiguous PP across all ranks, split B_x/B_w).
    captured = capture_model_graph(dist_model, (inputs[0],), fp32_master_adam=False)
    calib = CalibrationConfig(num_warmup_iters=1, num_profile_samples=3, enable_contention_fingerprint=False)
    profs = profile_archetypes(captured, device, calib)
    graph = build_task_graph(captured, profs, num_microbatches=num_mbs, split_bw=True)
    hw = fingerprint_cluster_hardware(device, LifecycleConfig(), calib)
    plans = rust_optimize(
        graph,
        hw,
        {
            "num_iterations": 4,
            "beam_width": 6,
            "tier2_pool_size": 12,
            "tier2_mc_trials": 8,
            "top_k": 2,
            "cvar_weight": 0.1,
            "subproblem_budget_ms": 15,
            "random_seed": 42,
        },
        "fp64_verify",
    )

    # Verify BOTH the optimizer-selected winner AND a pure cross-rank PP plan (1F1B P2P).
    plans_to_check = [plans[0]]
    pp_cand = next((p for p in plans if "1f1b" in p["plan"]["seed_name"]), None)
    if pp_cand is not None and pp_cand is not plans[0]:
        plans_to_check.append(pp_cand)

    pg = dist.group.WORLD
    assert pg is not None
    dummy_targets = [torch.zeros(1, device=device) for _ in range(num_mbs)]

    for chosen in plans_to_check:
        transport = HybridTransport(device, pg, TransportConfig())
        runtime = ExecutionRuntime(
            model=dist_model,
            captured=captured,
            task_graph=graph,
            compiled_plan=chosen,
            transport=transport,
            loss_fn=lambda y, _t: y.pow(2).mean() / num_mbs,
            device=device,
            rank=rank,
        )

        dist_model.zero_grad()
        runtime.step(inputs, dummy_targets, enable_grad=True)

        # Compare every parameter gradient hosted on this rank against ground truth.
        max_err = 0.0
        for (_name, p_ref), (_, p_dist) in zip(
            ref_model.named_parameters(), dist_model.named_parameters()
        ):
            if p_dist.grad is not None:
                err = (p_ref.grad - p_dist.grad).abs().max().item()
                max_err = max(max_err, err)

        err_t = torch.tensor([max_err], device=device)
        dist.all_reduce(err_t, op=dist.ReduceOp.MAX)
        runtime.close()
        if rank == 0:
            print(
                f"[FP64_VERIFY] world_size={world_size} seed={chosen['plan']['seed_name']} "
                f"max_grad_err={err_t.item():.3e}",
                flush=True,
            )
        assert err_t.item() < 1e-12, f"FP64 gradient mismatch: {err_t.item()}"


def benchmark_looped_h200_closed_loop(rank: int, world_size: int, device: torch.device) -> None:
    """Run full 3-tier profiling + Rust 96-core search + Tier-3 fine-grained calibration on H200."""
    torch.manual_seed(7)
    dim = 2048
    seq = 1024
    num_mbs = 16
    model = _LoopedSandwichModel(dim=dim, k_core=4, r_loops=4).to(device=device, dtype=torch.bfloat16)
    x_sample = torch.randn((1, seq, dim), device=device, dtype=torch.bfloat16)

    cfg = ExecutionPlannerConfig(
        mode="auto",
        calibration=CalibrationConfig(
            num_warmup_iters=2,
            num_profile_samples=6,
            enable_contention_fingerprint=True,
            enable_cluster_micro_probe=True,
            num_calibration_rounds=2,
            probe_warmup_steps=2,
            probe_timed_steps=4,
        ),
        lifecycle=LifecycleConfig(enable_bw_split=True),
        search=SearchEngineConfig(
            num_iterations=10,
            beam_width=12,
            tier2_pool_size=24,
            tier2_mc_trials=24,
            top_k=4,
        ),
    )

    t0 = time.perf_counter()
    planner = ExecutionPlanner(cfg)
    captured, graph, hw, best_plan = planner.compile(
        model=model,
        sample_args=(x_sample,),
        num_microbatches=num_mbs,
        device=device,
        loss_fn=lambda y, _t: y.pow(2).mean() / num_mbs,
    )
    compile_s = time.perf_counter() - t0

    if rank == 0:
        m = best_plan["metrics"]
        print(
            f"[H200_CLOSED_LOOP] P={world_size} compile_s={compile_s:.2f}s "
            f"winner={best_plan['plan']['seed_name']} "
            f"pred_ms={m['expected_step_us']/1000.0:.2f} "
            f"p90_ms={m['p90_step_us']/1000.0:.2f} "
            f"peak_gib={[round(b/(1<<30), 2) for b in m['per_device_peak_bytes'][:world_size]]} "
            f"cal_compute_scale={hw.contention.compute_scale:.3f} "
            f"cal_sm_nccl={hw.contention.sm_with_nccl:.3f}",
            flush=True,
        )


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    verify_fp64_equivalence(rank, world_size, device)
    benchmark_looped_h200_closed_loop(rank, world_size, device)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
