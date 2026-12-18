# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan TrainingEngine integration bridge and generic multimodal/varlen BatchAdapter.

Purpose and Design Rationale
----------------------------
Provides the minimal, zero-boilerplate integration surface connecting any PyTorch or
TorchTitan model directly to ``ExecutionPlanner`` and ``ExecutionRuntime``:
- ``BatchAdapter``: Splits arbitrary training batches (single tensor, tuple of tensors,
  multimodal dict with ``pixel_values`` + ``input_ids``, or varlen packed sequences with
  ``cu_seqlens``) into microbatch input tuples without copying parameters or invoking
  ``copy.deepcopy`` on large models.
- ``auto_plan_and_compile(...)``: One-call high-level entry point that wires
  ``build_full_parallel_registry`` (TP/SP, CP, MoE EP/DeepEP), ``ExecutionPlanner``,
  and ``ExecutionRuntime`` so user training scripts require only a few lines of code.

Public API Overview
-------------------
- ``BatchAdapter``: Splits microbatches and pairs labels/targets for arbitrary modalities.
  - ``split_microbatches(batch, num_microbatches)``
- ``ExecutionPlanEngineBridge``: Lightweight stateful bridge attachable to TorchTitan's
  ``TrainingEngine`` loop (`train_step`, `state_dict_adapter`, `close`).
- ``auto_plan_and_compile(...)``: One-call compile + materialize entry point.

Example
-------
>>> import torch
>>> from torchtitan.distributed.execution_plan.integration import BatchAdapter
>>> adapter = BatchAdapter()
>>> mbs, targets = adapter.split_microbatches((torch.randn(4, 8), torch.randn(4, 8)), 2)
>>> len(mbs), mbs[0][0].shape
(2, torch.Size([2, 8]))
"""

from collections.abc import Callable
from dataclasses import dataclass
import time
from typing import Any

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

from torchtitan.distributed.execution_plan.capture import OptimizerSpec
from torchtitan.distributed.execution_plan.compiler.hotspot_report import (
    OptimizationReport,
    build_optimization_report,
)
from torchtitan.distributed.execution_plan.compiler.kernel_registry import (
    ChunkedCrossEntropyLoss,
)
from torchtitan.distributed.execution_plan.config import ExecutionPlannerConfig
from torchtitan.distributed.execution_plan.dcp_adapter import ExecutionPlanDcpAdapter
from torchtitan.distributed.execution_plan.ir import ClusterTopology, OracleTable, load_rust_core
from torchtitan.distributed.execution_plan.parallel.registry import (
    build_full_parallel_registry,
)
from torchtitan.distributed.execution_plan.parallel.tp_cp import (
    cp_allreduce_loss,
    shard_microbatches_for_cp,
)
from torchtitan.distributed.execution_plan.planner import (
    ExecutionPlanner,
    PlannedExecution,
)
from torchtitan.distributed.execution_plan.runtime.engine import StepResult
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    auto_install_unified_pool_if_ready,
)
from torchtitan.distributed.execution_plan.schema.codec import load_proto_codec


class BatchAdapter:
    """Splits tensor, tuple, or multimodal dict batches into microbatches cleanly."""

    def __init__(self, *, input_keys: tuple[str, ...] | None = None, target_key: str = "labels") -> None:
        self.input_keys = input_keys
        self.target_key = target_key

    def split_microbatches(
        self,
        batch: Any,
        num_microbatches: int,
    ) -> tuple[list[tuple[torch.Tensor, ...]], list[Any]]:
        """Partition `batch` along dim 0 into `num_microbatches` `(inputs_tuple, target)` pairs."""
        if num_microbatches <= 0:
            raise ValueError(f"num_microbatches must be > 0, got {num_microbatches}.")

        if isinstance(batch, torch.Tensor):
            chunks = torch.chunk(batch, num_microbatches, dim=0)
            return [(c,) for c in chunks], [None] * len(chunks)

        if isinstance(batch, tuple) and len(batch) == 2 and isinstance(batch[0], (torch.Tensor, tuple)):
            raw_in, raw_tgt = batch
            if isinstance(raw_in, torch.Tensor):
                in_chunks = [(c,) for c in torch.chunk(raw_in, num_microbatches, dim=0)]
            else:
                split_cols = [torch.chunk(t, num_microbatches, dim=0) for t in raw_in]
                in_chunks = [
                    tuple(col[i] for col in split_cols) for i in range(len(split_cols[0]))
                ]
            if isinstance(raw_tgt, torch.Tensor):
                tgt_chunks: list[Any] = list(torch.chunk(raw_tgt, num_microbatches, dim=0))
            else:
                tgt_chunks = [raw_tgt] * len(in_chunks)
            return in_chunks, tgt_chunks

        if isinstance(batch, dict):
            keys = self.input_keys or tuple(k for k in batch if k != self.target_key)
            split_cols = [
                torch.chunk(batch[k], num_microbatches, dim=0)
                if isinstance(batch[k], torch.Tensor)
                else [batch[k]] * num_microbatches
                for k in keys
            ]
            m = len(split_cols[0])
            in_chunks = [tuple(col[i] for col in split_cols) for i in range(m)]
            raw_tgt = batch.get(self.target_key)
            if isinstance(raw_tgt, torch.Tensor):
                tgt_chunks = list(torch.chunk(raw_tgt, num_microbatches, dim=0))
            else:
                tgt_chunks = [raw_tgt] * m
            return in_chunks, tgt_chunks

        raise TypeError(f"Unsupported batch type {type(batch)} for BatchAdapter.")


@dataclass(frozen=True, slots=True)
class StepProfileSummary:
    """Empirical CUPTI single-step GPU compute vs. exposed communication breakdown."""

    wall_ms: float
    pure_comp_pct: float
    comm_total_pct: float
    exposed_comm_pct: float
    comp_excl_comm_pct: float
    idle_pct: float


def _merge_time_intervals(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    cur_s, cur_e = intervals[0]
    total = 0.0
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


@dataclass(slots=True)
class ExecutionPlanEngineBridge:
    """Stateful bridge connecting `PlannedExecution` to TorchTitan training loops and DCP."""

    planned: PlannedExecution
    batch_adapter: BatchAdapter
    dcp_adapter: ExecutionPlanDcpAdapter
    default_loss_fn: Callable[[torch.Tensor, Any], torch.Tensor] | None = None

    def train_step(
        self,
        batch: Any,
        *,
        num_microbatches: int | None = None,
        loss_fn: Callable[[torch.Tensor, Any], torch.Tensor] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        enable_cuda_graphs: bool = True,
        sync_step_boundary: bool = True,
    ) -> StepResult:
        """Execute one compiled native training step with optional optimizer step."""
        if self.planned.runtime is None:
            raise RuntimeError("ExecutionPlanEngineBridge has no live runtime (plan_only mode).")
        eff_loss_fn = loss_fn if loss_fn is not None else self.default_loss_fn
        if eff_loss_fn is None:
            raise ValueError("loss_fn must be supplied to either auto_plan_and_compile or train_step.")
        planned_m = max(1, int(self.planned.selected_num_microbatches))
        eff_num_mbs = planned_m if num_microbatches is None else int(num_microbatches)
        if (
            num_microbatches is not None
            and self.planned.microbatch_search_trials
            and eff_num_mbs != planned_m
        ):
            # When global-batch-invariant microbatch auto-search chose a faster (mb_bsz*, M*)
            # split for the same total batch, slice along M* transparently.
            eff_num_mbs = planned_m
        mbs, targets = self.batch_adapter.split_microbatches(batch, eff_num_mbs)
        mat = self.planned.runtime.materialized
        if mat.cp_size > 1 and mat.cp_group is not None:
            mbs, targets = shard_microbatches_for_cp(
                mbs,
                targets,
                cp_group=mat.cp_group,
                cp_mode=mat.cp_mode,
            )

        def _mb_loss(outs: tuple[torch.Tensor, ...], mb_idx: int) -> torch.Tensor:
            return eff_loss_fn(outs[0], targets[mb_idx])

        def _opt_step() -> None:
            if optimizer is not None:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        lr = (
            float(optimizer.param_groups[0].get("lr", 1e-4))
            if (optimizer is not None and optimizer.param_groups)
            else 1e-4
        )
        res = self.planned.runtime.train_step(
            microbatches=mbs,
            loss_fn=_mb_loss,
            optimizer_step_fn=_opt_step if optimizer is not None else None,
            enable_cuda_graphs=enable_cuda_graphs,
            in_backward_lr=lr,
            sync_step_boundary=sync_step_boundary,
            fused_lm_head_loss=(eff_loss_fn, targets)
            if isinstance(eff_loss_fn, ChunkedCrossEntropyLoss)
            else None,
        )
        if mat.cp_size > 1 and mat.cp_group is not None and res.loss is not None:
            res.loss = cp_allreduce_loss(res.loss, mat.cp_group)
        return res

    def local_trainable_parameters(self) -> list[nn.Parameter]:
        """Return deduplicated GPU trainable parameters owned by this rank."""
        if self.planned.runtime is None:
            return []
        return self.planned.runtime.materialized.local_trainable_parameters()

    def build_optimizer(
        self,
        optimizer_cls: type[torch.optim.Optimizer],
        **kwargs: Any,
    ) -> torch.optim.Optimizer:
        """Build an optimizer for GPU-resident params and sync hyperparams to CPU offload slots."""
        params = self.local_trainable_parameters()
        if self.planned.runtime is not None and self.planned.runtime.materialized.cpu_state_offload.slots:
            # Offloaded CPU parameters are owned and stepped with multi-threaded fused
            # CPU optimizers inside `CpuStateOffloadManager.step_cpu_optimizers()` to avoid
            # duplicate host optimizer states and single-threaded CPU stepping.
            self.planned.runtime.materialized.cpu_state_offload.configure_optimizers(
                optimizer_kind=optimizer_cls.__name__,
                lr=kwargs.get("lr"),
                weight_decay=kwargs.get("weight_decay"),
            )
        if not params:
            return optimizer_cls([torch.zeros(1, requires_grad=True)], **kwargs)
        opt_kwargs = dict(kwargs)
        if (
            optimizer_cls in (torch.optim.Adam, torch.optim.AdamW)
            and "fused" not in opt_kwargs
            and all(p.is_cuda for p in params)
        ):
            opt_kwargs["fused"] = True
        return optimizer_cls(params, **opt_kwargs)

    def calibrate_and_check_replan(
        self,
        *,
        min_improvement_ratio: float = 0.05,
        search_budget_ms: int = 1000,
    ) -> dict[str, Any]:
        """Feed recent observed step times into Rust residual calibration and check for a better plan.

        Connects ``ExecutionRuntime.drift_monitor`` directly to Rust's non-parametric
        ``OnlineResidualCalibrator`` and fast Batch-Lazy re-optimization (zero GPU re-probing)
        so training loops can trigger checkpoint-boundary plan switches when real-cluster
        performance drifts from initial compilation.
        """
        rt = self.planned.runtime
        recent = list(rt._recent_step_times_us) if rt is not None else []
        predicted_us = float(
            self.planned.compiled_plan.get("metrics", {}).get("expected_step_us", 0.0)
        )
        core = load_rust_core()
        codec = load_proto_codec()
        if self.planned.oracle_table_pb is not None:
            oracle_pb = self.planned.oracle_table_pb
        else:
            oracle_pb = codec.encode_oracle(OracleTable())
        cal_summary: dict[str, Any] = {}
        if recent and predicted_us > 0.0:
            samples_pb = codec.encode_calibration_samples(
                [
                    {
                        "predicted_us": predicted_us,
                        "actual_us": float(t_us),
                        "moe_layer_skew_ratios": {},
                    }
                    for t_us in recent
                ]
            )
            cal_resp = codec.decode_calibration_response(
                core.calibrate_oracle_residuals_pb(oracle_pb, samples_pb)
            )
            cal_summary = dict(cal_resp["summary"])
            cal_oracle = cal_resp["oracle"]
            oracle_pb = codec.encode_oracle(cal_oracle)
            self.planned.oracle_table_pb = oracle_pb
            self.planned.oracle_table_json = cal_oracle.to_json()

        cur_obj = float(
            self.planned.compiled_plan.get("metrics", {}).get("objective_us", float("inf"))
        )
        cur_fp = str(self.planned.compiled_plan.get("fingerprint", ""))
        search_opts_pb = codec.encode_search_options(
            {
                "num_iterations": 4,
                "beam_width": 6,
                "tier2_pool_size": 4,
                "tier2_mc_trials": 16,
                "top_k": 1,
                "cvar_weight": 0.15,
                "subproblem_budget_ms": 200,
                "compile_budget_ms": int(max(200, search_budget_ms)),
                "random_seed": 42,
                "fragmentation_margin": 0.05,
                "use_seeds": True,
            }
        )
        opt_resp = codec.decode_optimization_result(
            core.optimize_execution_plan_pb(
                codec.encode_task_graph(self.planned.graph),
                codec.encode_topology(self.planned.topology),
                oracle_pb,
                search_opts_pb,
            )
        )
        top_plans = opt_resp.get("top_plans", [])
        candidate = top_plans[0] if top_plans else None
        cand_obj = (
            float(candidate.get("metrics", {}).get("objective_us", float("inf")))
            if candidate is not None
            else float("inf")
        )
        cand_fp = str(candidate.get("fingerprint", "")) if candidate is not None else ""
        should_replan = (
            candidate is not None
            and cand_fp != cur_fp
            and cur_obj > 0.0
            and cand_obj < cur_obj * (1.0 - float(min_improvement_ratio))
        )
        return {
            "drifted": bool(rt.drifted) if rt is not None else False,
            "num_observed_steps": len(recent),
            "calibration_summary": cal_summary,
            "current_objective_us": cur_obj,
            "candidate_objective_us": cand_obj,
            "should_replan": should_replan,
            "candidate_plan": candidate if should_replan else None,
        }

    def optimization_report(self) -> OptimizationReport:
        """Build an actionable Stage-1 -> Stage-2 hotspot and kernel backend report."""
        return build_optimization_report(
            self.planned,
            kernel_benchmarks=self.planned.kernel_benchmarks,
        )

    def profile_step(
        self,
        batch: Any,
        *,
        num_microbatches: int | None = None,
        loss_fn: Callable[[torch.Tensor, Any], torch.Tensor] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        enable_cuda_graphs: bool = False,
    ) -> StepProfileSummary:
        """Profile one step with CUPTI and report pure compute vs. exposed comm time."""
        if self.planned.runtime is None:
            raise RuntimeError("ExecutionPlanEngineBridge has no live runtime (plan_only mode).")
        dev = self.planned.runtime.materialized.device
        if dev.type != "cuda":
            t0 = time.perf_counter()
            self.train_step(
                batch,
                num_microbatches=num_microbatches,
                loss_fn=loss_fn,
                optimizer=optimizer,
                enable_cuda_graphs=enable_cuda_graphs,
            )
            return StepProfileSummary(
                wall_ms=(time.perf_counter() - t0) * 1e3,
                pure_comp_pct=100.0,
                comm_total_pct=0.0,
                exposed_comm_pct=0.0,
                comp_excl_comm_pct=100.0,
                idle_pct=0.0,
            )
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            self.train_step(
                batch,
                num_microbatches=num_microbatches,
                loss_fn=loss_fn,
                optimizer=optimizer,
                enable_cuda_graphs=enable_cuda_graphs,
            )
            torch.cuda.synchronize(dev)
        wall_us = max(1.0, (time.perf_counter() - t0) * 1e6)
        comp_iv: list[tuple[float, float]] = []
        comm_iv: list[tuple[float, float]] = []
        all_iv: list[tuple[float, float]] = []
        for ev in prof.events():
            if getattr(ev, "device_type", None) != torch.autograd.DeviceType.CUDA:
                continue
            tr = getattr(ev, "time_range", None)
            if tr is None or tr.end <= tr.start:
                continue
            iv = (float(tr.start), float(tr.end))
            name = (ev.name or "").lower()
            all_iv.append(iv)
            if any(
                tok in name
                for tok in ("nccl", "allreduce", "allgather", "reducescatter", "alltoall", "sendrecv")
            ):
                comm_iv.append(iv)
            else:
                comp_iv.append(iv)
        comp_us = _merge_time_intervals(comp_iv)
        comm_us = _merge_time_intervals(comm_iv)
        busy_us = _merge_time_intervals(all_iv)
        exposed_comm_us = max(0.0, busy_us - comp_us)
        non_comm_wall_us = max(1.0, wall_us - exposed_comm_us)
        return StepProfileSummary(
            wall_ms=round(wall_us / 1e3, 2),
            pure_comp_pct=round(100.0 * comp_us / wall_us, 2),
            comm_total_pct=round(100.0 * comm_us / wall_us, 2),
            exposed_comm_pct=round(100.0 * exposed_comm_us / wall_us, 2),
            comp_excl_comm_pct=round(100.0 * comp_us / non_comm_wall_us, 2),
            idle_pct=round(100.0 * max(0.0, wall_us - busy_us) / wall_us, 2),
        )

    def close(self) -> None:
        """Release compiled CUDA graphs and unified GPU memory pool."""
        if self.planned.runtime is not None:
            self.planned.runtime.close()


def auto_plan_and_compile(
    model: nn.Module,
    sample_inputs: torch.Tensor | tuple[torch.Tensor, ...],
    *,
    num_microbatches: int = 4,
    config: ExecutionPlannerConfig | None = None,
    device: torch.device | None = None,
    optimizer_spec: OptimizerSpec | None = None,
    loss_fn: Callable[[tuple[torch.Tensor, ...], int], torch.Tensor] | None = None,
    topology: ClusterTopology | None = None,
    batch_adapter: BatchAdapter | None = None,
    enable_gpu_probing: bool = True,
    cp_mode: str = "auto",
    model_factory: Callable[[], nn.Module] | None = None,
) -> ExecutionPlanEngineBridge:
    """One-call planner + compiler + materializer entry point for any PyTorch/TorchTitan model."""
    cfg = config or ExecutionPlannerConfig()
    if torch.cuda.is_available():
        auto_install_unified_pool_if_ready(
            hbm_fraction=min(
                0.88,
                max(0.10, 1.0 - float(cfg.memory_pool.initial_fragmentation_margin)),
            ),
            cache_dir=cfg.compile_policy.artifact_cache_dir,
            cxx_compiler=cfg.compile_policy.cxx_compiler,
        )
    dev = device or (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    sample_tuple = (sample_inputs,) if isinstance(sample_inputs, torch.Tensor) else tuple(sample_inputs)

    parallel_reg = build_full_parallel_registry(
        expert_comm_backend=cfg.expert_comm_backend,
        cp_mode=cp_mode,
    )
    planner = ExecutionPlanner(cfg, parallel_registry=parallel_reg)
    planned = planner.plan_and_compile(
        model=model,
        sample_args=sample_tuple,
        num_microbatches=num_microbatches,
        device=dev,
        optimizer_spec=optimizer_spec,
        loss_fn=loss_fn,
        topology=topology,
        enable_gpu_probing=enable_gpu_probing,
        model_factory=model_factory,
    )
    dcp_adapter = ExecutionPlanDcpAdapter(
        captured=planned.captured,
        materialized=planned.runtime.materialized if planned.runtime is not None else None,
    )
    return ExecutionPlanEngineBridge(
        planned=planned,
        batch_adapter=batch_adapter or BatchAdapter(),
        dcp_adapter=dcp_adapter,
        default_loss_fn=loss_fn if isinstance(loss_fn, ChunkedCrossEntropyLoss) else None,
    )
