# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for execution_plan Level-1 capture, Rust core bridge, and calibration."""

import torch
import torch.nn as nn

from torchtitan.distributed.execution_plan import (
    ClusterProbeFeedback,
    ContentionMatrix,
    DeviceSpec,
    DistributionSpec,
    ExecUnitProfile,
    HardwareProfile,
    LinkProfile,
    OpTraceSample,
    build_task_graph,
    capture_model_graph,
    compute_fingerprint,
    list_registered_strategies,
    rust_calibrate,
    rust_evaluate_tier1,
    rust_evaluate_tier2,
    rust_optimize,
)


class _Block(nn.Module):
    _is_atomic_exec_unit = True

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.proj(x))


class _LoopedSkipModel(nn.Module):
    def __init__(self, dim: int, k_core: int = 2, r_loops: int = 3) -> None:
        super().__init__()
        self.prelude = _Block(dim)
        self.core = nn.ModuleList([_Block(dim) for _ in range(k_core)])
        self.coda = _Block(dim)
        self.r_loops = r_loops

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.prelude(x)
        residual = h
        for _ in range(self.r_loops):
            for blk in self.core:
                h = blk(h)
        return self.coda(h + residual)


def _mock_hardware(num_gpus: int = 4, hbm_gib: int = 80) -> HardwareProfile:
    devices = [
        DeviceSpec(
            id=g,
            kind="Gpu",
            node_id=g // 8,
            numa_domain=(g % 8) // 4,
            mem_capacity_bytes=hbm_gib * (1 << 30),
            fragmentation_margin=0.08,
            num_sms=132,
        )
        for g in range(num_gpus)
    ]
    devices.append(
        DeviceSpec(
            id=num_gpus,
            kind="Cpu",
            node_id=0,
            numa_domain=0,
            mem_capacity_bytes=512 * (1 << 30),
            fragmentation_margin=0.05,
            num_sms=64,
        )
    )
    return HardwareProfile(
        devices=devices,
        nvlink_p2p=LinkProfile(15.0, 380.0, 0.03, 0),
        nvlink_collective=LinkProfile(35.0, 300.0, 0.05, 16),
        rdma_p2p=LinkProfile(110.0, 45.0, 0.08, 0),
        rdma_collective=LinkProfile(220.0, 40.0, 0.10, 16),
        pcie_d2h=LinkProfile(25.0, 45.0, 0.05, 0),
        pcie_h2d=LinkProfile(25.0, 45.0, 0.05, 0),
        contention=ContentionMatrix(),
        comm_bucket_bytes=256 * (1 << 20),
    )


def test_looped_capture_and_rust_optimization() -> None:
    seeds, moves, solvers = list_registered_strategies()
    assert "contiguous_1f1b" in seeds
    assert "fsdp_replicated" in seeds
    assert "selective_memory" in seeds
    assert len(moves) >= 3
    assert len(solvers) >= 1

    with torch.device("meta"):
        model = _LoopedSkipModel(dim=64, k_core=2, r_loops=3)
    x_meta = torch.empty((2, 16, 64), dtype=torch.bfloat16, device="meta")
    captured = capture_model_graph(model, (x_meta,))

    # 1 prelude + 2*3 core visits + 1 coda = 8 steps, but only 1 + 2 + 1 = 4 physical states.
    assert len(captured.steps) == 8
    assert len(captured.state_specs) == 4

    profiles = {}
    for arch_id in set(captured.step_archetypes):
        for kind, us in (
            ("Forward", 1200.0),
            ("BackwardInput", 1200.0),
            ("BackwardWeight", 1100.0),
            ("BackwardCombined", 2300.0),
        ):
            profiles[(arch_id, kind)] = ExecUnitProfile(
                archetype_id=arch_id,
                name=f"arch{arch_id}_{kind}",
                gpu_latency=DistributionSpec.from_samples([us * 0.97, us, us * 1.04]),
                cpu_latency=None,
                workspace_bytes=32 * (1 << 20),
                workspace_p99_bytes=40 * (1 << 20),
                saved_ctx_bytes=128 * (1 << 20) if kind == "Forward" else 0,
                flops=0,
            )

    graph = build_task_graph(captured, profiles, num_microbatches=8, split_bw=True)
    hw = _mock_hardware(num_gpus=4, hbm_gib=80)
    fp = compute_fingerprint(graph, hw, {"split_bw": True})
    plans = rust_optimize(
        graph,
        hw,
        {
            "num_iterations": 6,
            "beam_width": 8,
            "tier2_pool_size": 16,
            "tier2_mc_trials": 16,
            "top_k": 4,
            "cvar_weight": 0.15,
            "subproblem_budget_ms": 20,
            "random_seed": 42,
        },
        fp,
    )
    assert len(plans) >= 1
    best = plans[0]
    assert best["metrics"]["feasible"] is True
    m1, tl = rust_evaluate_tier1(graph, hw, best["plan"])
    m2, _ = rust_evaluate_tier2(graph, hw, best["plan"], num_trials=16, base_seed=7)
    assert m1["feasible"] and m2["feasible"]
    assert len(tl) > 0

    fb = ClusterProbeFeedback(
        plan_id=best["plan"]["seed_name"],
        oom=False,
        oom_device=None,
        measured_step_us=m2["expected_step_us"] * 1.08,
        predicted_step_us=m2["expected_step_us"],
        per_device_measured_peak_bytes=[b + (1 << 30) for b in m2["per_device_peak_bytes"]],
        per_device_predicted_peak_bytes=m2["per_device_peak_bytes"],
        op_samples=[
            OpTraceSample(
                unit_id=0,
                comm_kind=None,
                device=0,
                engine="Compute",
                predicted_us=1200.0,
                measured_us=1320.0,
                concurrent_engines=["Nccl"],
            )
        ],
    )
    hw2, delta = rust_calibrate(hw, [fb])
    assert delta["num_op_samples"] == 1
    assert hw2.contention.sm_with_nccl > hw.contention.sm_with_nccl
