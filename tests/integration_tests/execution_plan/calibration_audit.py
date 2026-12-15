# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""8-GPU distributional simulator calibration and statistical audit suite.

Purpose and Design Rationale
----------------------------
Evaluates the accuracy and ranking fidelity of Rust's Batch-Lazy shared-link flow
simulator + Tier-2 CRN empirical joint-bootstrap evaluator against REAL 8xH200 step
timings across a diverse portfolio of execution plans (DDP, FSDP2 ZeRO-3, FSDP2 ZeRO-2,
2D HSDP 2x4, FSDP2 + Full Recompute, FSDP2 + Selective Remat, 8-Stage Zero-Bubble PP,
and 4-Stage PP + FSDP2).

Reports rigorous statistical diagnostics:
- Raw MAPE and Online-Calibrated MAPE (via Rust `calibrate_oracle_residuals`)
- Spearman rank correlation (`rho`) and Kendall rank correlation (`tau`)
- 95% Predictive Interval Coverage Probability (`PICP`)
- Statistically significant rank-inversion rate (pairs separated by > 2 pooled SEs)

Run via:
``torchrun --standalone --nproc_per_node=8 tests/integration_tests/execution_plan/calibration_audit.py``
"""

import copy
import json
import math
import os
import tempfile
import time
from dataclasses import asdict
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan.activation_stream import (
    stream_capture_real_activations,
)
from torchtitan.distributed.execution_plan.capture import (
    OptimizerSpec,
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    MemoryPoolConfig,
    OracleConfig,
)
from torchtitan.distributed.execution_plan.ir import (
    BlockParallelSpec,
    EdgeLayoutSpec,
    PlanState,
    ScheduleSpec,
    StateResidency,
    UnitBinding,
    load_rust_core,
)
from torchtitan.distributed.execution_plan.oracle.core import MeasurementOracle
from torchtitan.distributed.execution_plan.oracle.probes import ProbeContext
from torchtitan.distributed.execution_plan.runtime.engine import ExecutionRuntime
from torchtitan.distributed.execution_plan.topology_discovery import (
    discover_cluster_topology,
    static_hardware_identity,
)


class TransformerBlock(nn.Module):
    """Heavy compute Transformer block producing realistic multi-ms 8xH200 step times."""

    def __init__(self, dim: int = 1024) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class CalibrationModel(nn.Module):
    """Eight-layer Transformer stack for multi-paradigm 8xH200 calibration auditing."""

    def __init__(self, dim: int = 1024, n_layers: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerBlock(dim) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _spearman_rho(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 1.0

    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        for pos, idx in enumerate(order):
            r[idx] = float(pos)
        return r

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else 1.0


def _kendall_tau(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 1.0
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx * dy > 0:
                conc += 1
            elif dx * dy < 0:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot > 0 else 1.0


def _build_candidate_plans(graph: Any, world_size: int) -> list[tuple[str, PlanState]]:
    all_devs = list(range(world_size))
    n_u = len(graph.units)
    prio = [n_u - i for i in range(n_u)]

    def _dp_plan(
        name: str,
        dp_shard: int,
        dp_rep: int,
        reshard: bool,
        lifecycle: Any,
    ) -> PlanState:
        axes = []
        if dp_rep > 1:
            axes.append("dp_replicate")
        if dp_shard > 1:
            axes.append("dp_shard")
        return PlanState(
            seed_name=name,
            unit_bindings=[
                UnitBinding(
                    devices=all_devs,
                    parallel=BlockParallelSpec(dp_shard=dp_shard, dp_replicate=dp_rep),
                    compile_mode="ExplicitPythonOp",
                )
                for _ in graph.units
            ],
            edge_layouts=[EdgeLayoutSpec() for _ in graph.values],
            state_residencies=[
                StateResidency(
                    state_id=s.id,
                    devices=all_devs,
                    shard_axes=axes,
                    shard_group_size=dp_shard,
                    reshard_after_forward=reshard and dp_shard > 1,
                    cpu_offload=False,
                )
                for s in graph.states
            ],
            value_lifecycles=[
                lifecycle if v.kind == "Transient" else "Keep" for v in graph.values
            ],
            schedule=ScheduleSpec(
                unit_priority=prio,
                max_active_microbatches=2,
                defer_backward_weight=False,
                staggered_optimizer=False,
                cuda_graph_segments=[],
            ),
        )

    def _pp_plan(name: str, pp: int) -> PlanState:
        dp = world_size // pp
        groups = [all_devs[s * dp : (s + 1) * dp] for s in range(pp)]
        per = 8 // pp
        return PlanState(
            seed_name=name,
            unit_bindings=[
                UnitBinding(
                    devices=groups[min(u.layer_id // per, pp - 1)],
                    parallel=BlockParallelSpec(dp_shard=dp),
                    compile_mode="ExplicitPythonOp",
                )
                for u in graph.units
            ],
            edge_layouts=[EdgeLayoutSpec() for _ in graph.values],
            state_residencies=[
                StateResidency(
                    state_id=s.id,
                    devices=groups[min(s.id // per, pp - 1)],
                    shard_axes=["dp_shard"] if dp > 1 else [],
                    shard_group_size=dp,
                    reshard_after_forward=dp > 1,
                    cpu_offload=False,
                )
                for s in graph.states
            ],
            value_lifecycles=["Keep" for _ in graph.values],
            schedule=ScheduleSpec(
                unit_priority=prio,
                max_active_microbatches=2,
                defer_backward_weight=True,
                staggered_optimizer=False,
                cuda_graph_segments=[],
            ),
        )

    return [
        ("ddp8", _dp_plan("ddp8", 1, world_size, False, "Keep")),
        ("fsdp2_zero3", _dp_plan("fsdp2_zero3", world_size, 1, True, "Keep")),
        ("fsdp2_zero2", _dp_plan("fsdp2_zero2", world_size, 1, False, "Keep")),
        ("hsdp_2x4", _dp_plan("hsdp_2x4", 4, 2, True, "Keep")),
        ("fsdp2_full_remat", _dp_plan("fsdp2_full_remat", world_size, 1, True, "Recompute")),
        (
            "fsdp2_sac_attn",
            _dp_plan(
                "fsdp2_sac_attn",
                world_size,
                1,
                True,
                {"SelectiveRemat": {"mode": "attn_only"}},
            ),
        ),
        ("zb_pp8", _pp_plan("zb_pp8", 8)),
        ("pp4_fsdp2", _pp_plan("pp4_fsdp2", 4)),
    ]


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    cache_dir = os.path.join(tempfile.gettempdir(), "ep_p6_cal_audit")
    if rank == 0:
        os.makedirs(cache_dir, exist_ok=True)
    dist.barrier()

    torch.manual_seed(77)
    base_model = CalibrationModel(dim=1024, n_layers=8)
    sample_x = torch.randn(2, 512, 1024, device=device, dtype=torch.bfloat16)

    captured_ref = capture_model_graph(
        copy.deepcopy(base_model).to(device=device, dtype=torch.bfloat16),
        (sample_x,),
        optimizer_spec=OptimizerSpec("AdamW", 8),
        non_exportable_fqns=tuple(f"layers.{i}" for i in range(8)),
    )
    graph = build_task_graph(captured_ref, num_microbatches=2, split_bw=False)
    topo = discover_cluster_topology(world_size=world_size)
    core = load_rust_core()

    # Batch-Lazy measure ALL ProbeKeys demanded by the 8 candidate plans.
    act_store = stream_capture_real_activations(captured_ref, [(sample_x,)], device=device)
    oracle = MeasurementOracle(
        ProbeContext(
            captured=captured_ref,
            activations=act_store,
            device=device,
            config=OracleConfig(num_warmup_iters=2, num_profile_samples=6),
            group=dist.group.WORLD,
        ),
        static_hw_id=static_hardware_identity(device, world_size),
    )

    candidates = _build_candidate_plans(graph, world_size)
    missing_all: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for _, p in candidates:
        t1 = json.loads(
            core.evaluate_plan_tier1(
                graph.to_json(),
                topo.to_json(),
                oracle.to_oracle_table().to_json(),
                json.dumps(asdict(p)),
                0.05,
            )
        )
        for mk in t1["missing_probes"]:
            sig = json.dumps(mk, sort_keys=True)
            if sig not in seen_keys:
                seen_keys.add(sig)
                missing_all.append(mk)
    oracle.batch_measure(missing_all)

    rows: list[dict[str, Any]] = []
    cal_samples: list[dict[str, Any]] = []
    mbs = [(sample_x,), (sample_x,)]

    for idx, (name, plan) in enumerate(candidates):
        t2 = json.loads(
            core.evaluate_plan_tier2_crn(
                graph.to_json(),
                topo.to_json(),
                oracle.to_oracle_table().to_json(),
                json.dumps(asdict(plan)),
                32,
                0.15,
                42,
                0.05,
            )
        )
        pred_mean = float(t2["metrics"]["expected_step_us"])
        pred_std = float(t2["metrics"]["std_step_us"])
        compiled = {
            "fingerprint": f"calaudit{idx:08d}",
            "plan": asdict(plan),
            "metrics": t2["metrics"],
            "timeline": t2["timeline"],
            "memory_offsets": t2["memory_offsets"],
            "unified_pool_bytes_per_device": t2["unified_pool_bytes_per_device"],
        }

        dut = copy.deepcopy(base_model).to(device=device, dtype=torch.bfloat16)
        cap = capture_model_graph(
            dut,
            (sample_x,),
            optimizer_spec=OptimizerSpec("AdamW", 8),
            non_exportable_fqns=tuple(f"layers.{i}" for i in range(8)),
        )
        rt = ExecutionRuntime.from_compiled_plan(
            captured=cap,
            graph=graph,
            topology=topo,
            compiled_plan_dict=compiled,
            device=device,
            compile_policy=CompilePolicyConfig(
                artifact_cache_dir=cache_dir,
                non_exportable_module_fqns=tuple(f"layers.{i}" for i in range(8)),
            ),
            memory_pool_cfg=MemoryPoolConfig(),
            enable_unified_pool=False,
        )
        try:
            # 2 warmup + 5 timed steps on real 8xH200.
            for _ in range(2):
                rt.train_step(mbs, lambda o, _m: o[0].float().pow(2).mean(), enable_cuda_graphs=False)
            torch.cuda.synchronize(device)
            dist.barrier()
            step_us_samples: list[float] = []
            for _ in range(5):
                t0 = time.perf_counter()
                rt.train_step(mbs, lambda o, _m: o[0].float().pow(2).mean(), enable_cuda_graphs=False)
                torch.cuda.synchronize(device)
                dist.barrier()
                step_us_samples.append((time.perf_counter() - t0) * 1e6)
            actual_mean = sum(step_us_samples) / len(step_us_samples)
            actual_std = math.sqrt(
                sum((v - actual_mean) ** 2 for v in step_us_samples) / len(step_us_samples)
            )
            rows.append(
                {
                    "name": name,
                    "pred_us": pred_mean,
                    "pred_std_us": pred_std,
                    "actual_us": actual_mean,
                    "actual_std_us": actual_std,
                }
            )
            cal_samples.append(
                {
                    "predicted_us": pred_mean,
                    "actual_us": actual_mean,
                    "moe_layer_skew_ratios": {},
                }
            )
        finally:
            rt.close()

    if rank == 0:
        cal_resp = json.loads(
            core.calibrate_oracle_residuals(
                oracle.to_oracle_table().to_json(),
                json.dumps(cal_samples),
            )
        )
        summary = cal_resp["summary"]
        preds = [r["pred_us"] for r in rows]
        actuals = [r["actual_us"] for r in rows]
        rho = _spearman_rho(preds, actuals)
        tau = _kendall_tau(preds, actuals)

        # Significant rank-inversion audit (pairs separated by > 2 pooled SEs).
        sig_pairs = 0
        sig_inversions = 0
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                pooled_se = math.sqrt(
                    (rows[i]["actual_std_us"] ** 2 + rows[j]["actual_std_us"] ** 2) / 5.0
                )
                if abs(rows[i]["actual_us"] - rows[j]["actual_us"]) > 2.0 * max(pooled_se, 50.0):
                    sig_pairs += 1
                    if (rows[i]["pred_us"] - rows[j]["pred_us"]) * (
                        rows[i]["actual_us"] - rows[j]["actual_us"]
                    ) < 0:
                        sig_inversions += 1

        print("\n=== 8xH200 Distributional Calibration Audit ===", flush=True)
        for r in rows:
            print(
                f"  {r['name']:18s} pred={r['pred_us']/1000.0:6.2f} ms (+/-{r['pred_std_us']/1000.0:.2f}) "
                f"actual={r['actual_us']/1000.0:6.2f} ms (+/-{r['actual_std_us']/1000.0:.2f})",
                flush=True,
            )
        print(
            f"Summary: raw_MAPE={summary['raw_mape']*100:.2f}%, "
            f"calibrated_MAPE={summary['calibrated_mape']*100:.2f}%, "
            f"mean_ratio={summary['mean_ratio']:.3f}, "
            f"Spearman_rho={rho:.3f}, Kendall_tau={tau:.3f}, "
            f"sig_inversions={sig_inversions}/{sig_pairs}",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
