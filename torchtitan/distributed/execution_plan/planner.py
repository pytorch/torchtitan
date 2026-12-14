# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""High-level ExecutionPlanner orchestrating capture, calibration, Rust search, Tier-3 probing, and caching."""

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.config.configurable import Configurable
from torchtitan.distributed.execution_plan.capture import (
    CapturedModelGraph,
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.config import ExecutionPlannerConfig
from torchtitan.distributed.execution_plan.ir import (
    ClusterProbeFeedback,
    HardwareProfile,
    TaskGraph,
    compute_fingerprint,
    rust_calibrate,
    rust_optimize,
)
from torchtitan.distributed.execution_plan.profiler import (
    FineGrainedTraceRecorder,
    fingerprint_cluster_hardware,
    profile_archetypes,
)
from torchtitan.distributed.execution_plan.runtime import ExecutionRuntime
from torchtitan.distributed.execution_plan.transport import HybridTransport

logger = logging.getLogger(__name__)


class ExecutionPlanner(Configurable):
    """Unified two-level execution planner and compiler for TorchTitan."""

    Config = ExecutionPlannerConfig

    def __init__(self, config: ExecutionPlannerConfig) -> None:
        self.config = config

    def _cache_path(self, fingerprint: str) -> Path | None:
        if not self.config.plan_cache_dir:
            return None
        return Path(self.config.plan_cache_dir) / f"execution_plan_{fingerprint}.json"

    def _try_load_cached(self, fingerprint: str) -> dict[str, Any] | None:
        path = self._cache_path(fingerprint)
        if path is None or not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("fingerprint") != fingerprint:
            raise ValueError(
                f"Cached ExecutionPlan at {path} has mismatched fingerprint "
                f"{data.get('fingerprint')!r} != {fingerprint!r}."
            )
        return data

    def _save_plan(self, path: Path, plan: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    def compile(
        self,
        *,
        model: nn.Module,
        sample_args: tuple[Any, ...],
        sample_kwargs: dict[str, Any] | None = None,
        num_microbatches: int,
        device: torch.device,
        group: dist.ProcessGroup | None = None,
        loss_fn: Any | None = None,
        replica_factor: int = 1,
        dump_folder: str | None = None,
    ) -> tuple[CapturedModelGraph, TaskGraph, HardwareProfile, dict[str, Any]]:
        """Capture model -> profile hardware -> Rust multi-fidelity search -> Tier-3 probe calibration."""
        rank = dist.get_rank(group) if dist.is_initialized() else 0
        captured = capture_model_graph(
            model,
            sample_args,
            sample_kwargs,
            atomic_type_names=self.config.atomic_module_types,
        )
        archetype_profiles = profile_archetypes(
            captured,
            device,
            self.config.calibration,
            group=group,
            loss_fn=loss_fn,
        )
        task_graph = build_task_graph(
            captured,
            archetype_profiles,
            num_microbatches=num_microbatches,
            split_bw=self.config.lifecycle.enable_bw_split,
            replica_factor=replica_factor,
        )
        hw = fingerprint_cluster_hardware(
            device,
            self.config.lifecycle,
            self.config.calibration,
            group=group,
        )

        fingerprint = compute_fingerprint(
            task_graph,
            hw,
            extra={
                "mesh_search": self.config.mesh_search,
                "enable_bw_split": self.config.lifecycle.enable_bw_split,
                "policy": self.config.lifecycle.policy,
            },
        )

        cached = self._try_load_cached(fingerprint)
        if cached is not None:
            logger.info("Loaded cached ExecutionPlan %s", fingerprint)
            return captured, task_graph, hw, cached
        if self.config.mode == "load_only":
            raise ValueError(
                f"execution_plan.mode='load_only' requires cached plan for fingerprint {fingerprint}."
            )

        search_dict = asdict(self.config.search)
        best_plan: dict[str, Any] | None = None
        best_measured_us = float("inf")

        num_rounds = (
            max(1, self.config.calibration.num_calibration_rounds)
            if self.config.calibration.enable_cluster_micro_probe
            else 1
        )

        for round_idx in range(num_rounds):
            # Rank 0 runs the multi-threaded Rust search and broadcasts Top-K to all ranks.
            if rank == 0:
                top_k_plans = rust_optimize(task_graph, hw, search_dict, fingerprint)
            else:
                top_k_plans = []
            if dist.is_initialized() and dist.get_world_size(group) > 1:
                box = [top_k_plans if rank == 0 else None]
                dist.broadcast_object_list(box, src=0, group=group)
                assert box[0] is not None
                top_k_plans = box[0]

            if not self.config.calibration.enable_cluster_micro_probe or not torch.cuda.is_available():
                best_plan = top_k_plans[0]
                break

            # Tier-3 real-cluster two-stage probing with fine-grained CUDA event recording.
            feedbacks: list[ClusterProbeFeedback] = []
            round_best_us = float("inf")
            round_best_plan: dict[str, Any] | None = None

            for cand in top_k_plans:
                fb = self._probe_candidate_on_cluster(
                    model=model,
                    captured=captured,
                    task_graph=task_graph,
                    compiled_plan=cand,
                    sample_args=sample_args,
                    loss_fn=loss_fn,
                    device=device,
                    group=group,
                )
                feedbacks.append(fb)
                if not fb.oom and fb.measured_step_us < round_best_us:
                    round_best_us = fb.measured_step_us
                    round_best_plan = cand

            if round_best_plan is not None and round_best_us < best_measured_us:
                rel_gain = (
                    (best_measured_us - round_best_us) / best_measured_us
                    if best_measured_us < float("inf")
                    else 1.0
                )
                best_measured_us = round_best_us
                best_plan = round_best_plan
                if round_idx > 0 and rel_gain < self.config.calibration.early_stop_rel_gain:
                    break

            # Feed fine-grained GPU profile residuals back into the Rust calibrator.
            if round_idx + 1 < num_rounds and feedbacks:
                if rank == 0:
                    hw, delta = rust_calibrate(hw, feedbacks)
                    logger.info(
                        "Tier-3 calibration round %d: %d op samples, compute_scale=%.3f, sm_nccl=%.3f",
                        round_idx + 1,
                        delta["num_op_samples"],
                        delta["updated_compute_scale"],
                        delta["updated_sm_with_nccl"],
                    )
                if dist.is_initialized() and dist.get_world_size(group) > 1:
                    hw_box = [hw.to_json() if rank == 0 else None]
                    dist.broadcast_object_list(hw_box, src=0, group=group)
                    assert hw_box[0] is not None
                    hw = HardwareProfile.from_json(hw_box[0])

        if best_plan is None:
            raise ValueError("ExecutionPlanner failed to find any non-OOM feasible plan.")

        if rank == 0:
            cache_file = self._cache_path(fingerprint)
            if cache_file is not None:
                self._save_plan(cache_file, best_plan)
            if dump_folder and self.config.save_plan_summary_file:
                self._save_plan(Path(dump_folder) / self.config.save_plan_summary_file, best_plan)

        return captured, task_graph, hw, best_plan

    def replan_after_oom(
        self,
        *,
        task_graph: TaskGraph,
        hw: HardwareProfile,
        previous_plan: dict[str, Any],
        oom_ranks: list[int],
        attempt: int,
        group: dist.ProcessGroup | None = None,
        dump_folder: str | None = None,
    ) -> dict[str, Any]:
        """Tighten GPU memory headroom after an unexpected startup OOM and re-solve in Rust."""
        rank = dist.get_rank(group) if dist.is_initialized() else 0
        old_margin = max(
            (d.fragmentation_margin for d in hw.devices if d.kind == "Gpu"),
            default=self.config.lifecycle.fragmentation_margin,
        )
        step = self.config.lifecycle.oom_margin_step
        new_margin = min(0.50, old_margin + step)
        for dev in hw.devices:
            if dev.kind == "Gpu":
                dev.fragmentation_margin = min(0.50, dev.fragmentation_margin + step)

        if rank == 0:
            logger.warning(
                "ExecutionPlan startup OOM on ranks %s (attempt %d/%d, plan=%s): "
                "widening GPU fragmentation_margin %.2f -> %.2f and replanning.",
                oom_ranks,
                attempt,
                self.config.lifecycle.max_oom_retries,
                previous_plan["plan"]["seed_name"],
                old_margin,
                new_margin,
            )

        fingerprint = str(previous_plan.get("fingerprint", "oom_replan"))
        search_dict = asdict(self.config.search)
        if rank == 0:
            top_k_plans = rust_optimize(task_graph, hw, search_dict, fingerprint)
            next_plan = top_k_plans[0]
        else:
            next_plan = None

        if dist.is_initialized() and dist.get_world_size(group) > 1:
            box = [next_plan]
            dist.broadcast_object_list(box, src=0, group=group)
            assert box[0] is not None
            next_plan = box[0]
        assert next_plan is not None

        if rank == 0:
            cache_file = self._cache_path(fingerprint)
            if cache_file is not None:
                self._save_plan(cache_file, next_plan)
            if dump_folder and self.config.save_plan_summary_file:
                self._save_plan(Path(dump_folder) / self.config.save_plan_summary_file, next_plan)
        return next_plan

    def _probe_candidate_on_cluster(
        self,
        *,
        model: nn.Module,
        captured: CapturedModelGraph,
        task_graph: TaskGraph,
        compiled_plan: dict[str, Any],
        sample_args: tuple[Any, ...],
        loss_fn: Any | None,
        device: torch.device,
        group: dist.ProcessGroup | None,
    ) -> ClusterProbeFeedback:
        """Two-stage real-cluster probe (1-step OOM gate -> warmup + timed fine-grained profile)."""
        rank = dist.get_rank(group) if dist.is_initialized() else 0
        pg = group if group is not None else dist.group.WORLD
        assert pg is not None
        transport = HybridTransport(
            device=device,
            group=pg,
            cfg=self.config.transport,
            comm_bucket_mb=self.config.lifecycle.comm_bucket_mb,
        )
        recorder = FineGrainedTraceRecorder(device=device, rank=rank)
        runtime = ExecutionRuntime(
            model=model,
            captured=captured,
            task_graph=task_graph,
            compiled_plan=compiled_plan,
            transport=transport,
            loss_fn=loss_fn,
            device=device,
            rank=rank,
        )

        first_arg = sample_args[0]
        mb_inputs = [
            torch.randn(first_arg.shape, dtype=first_arg.dtype, device=device)
            if first_arg.is_floating_point()
            else torch.randint(0, 1024, first_arg.shape, dtype=first_arg.dtype, device=device)
            for _ in range(task_graph.num_microbatches)
        ]

        local_oom = False
        try:
            torch.cuda.reset_peak_memory_stats(device)
            # Stage 1: 1-step OOM gate.
            for p in model.parameters():
                p.grad = None
            runtime.step(mb_inputs, None, recorder=None, enable_grad=True)
            torch.cuda.synchronize(device)

            # Stage 2: warmup + fine-grained timed steps.
            for _ in range(self.config.calibration.probe_warmup_steps):
                for p in model.parameters():
                    p.grad = None
                runtime.step(mb_inputs, None, recorder=None, enable_grad=True)

            recorder.reset()
            recorder.set_active(True)
            for _ in range(self.config.calibration.probe_timed_steps):
                for p in model.parameters():
                    p.grad = None
                runtime.step(mb_inputs, None, recorder=recorder, enable_grad=True)
            recorder.set_active(False)
        except torch.OutOfMemoryError:
            local_oom = True
            torch.cuda.empty_cache()
        finally:
            runtime.close()

        # Coordinate OOM status across ranks so all ranks observe identical feedback.
        oom_flags = [local_oom]
        if dist.is_initialized() and dist.get_world_size(pg) > 1:
            gathered: list[bool | None] = [None] * dist.get_world_size(pg)
            dist.all_gather_object(gathered, local_oom, group=pg)
            oom_flags = [bool(x) for x in gathered]

        metrics = compiled_plan["metrics"]
        if any(oom_flags):
            oom_dev = next((i for i, flag in enumerate(oom_flags) if flag), None)
            return ClusterProbeFeedback(
                plan_id=compiled_plan["plan"]["seed_name"],
                oom=True,
                oom_device=oom_dev,
                measured_step_us=0.0,
                predicted_step_us=float(metrics["expected_step_us"]),
                per_device_measured_peak_bytes=[],
                per_device_predicted_peak_bytes=list(metrics["per_device_peak_bytes"]),
                op_samples=[],
            )

        return recorder.collect_feedback(
            plan_id=compiled_plan["plan"]["seed_name"],
            predicted_step_us=float(metrics["expected_step_us"]),
            per_device_predicted_peak_bytes=list(metrics["per_device_peak_bytes"]),
            group=pg,
        )
