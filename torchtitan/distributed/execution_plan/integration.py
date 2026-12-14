# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan TrainingEngine integration bridge for execution_plan."""

import copy
import gc
from typing import Any

import torch
import torch.distributed as dist

from torchtitan.components.loss import Loss
from torchtitan.config.configs import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.execution_plan.config import ExecutionPlannerConfig
from torchtitan.distributed.execution_plan.planner import ExecutionPlanner
from torchtitan.distributed.execution_plan.runtime import (
    ExecutionRuntime,
    materialize_plan_model,
)
from torchtitan.distributed.execution_plan.transport import HybridTransport
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base import BaseModel


def build_execution_runtime(
    *,
    model: BaseModel,
    config: ExecutionPlannerConfig,
    parallelism_context: ParallelismContext,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    max_context_length: int,
    loss_fn: Loss,
    device: torch.device,
    dump_folder: str,
) -> tuple[ExecutionRuntime, list[BaseModel], bool, bool]:
    """Compile or load an ExecutionPlan, prune/shard `model`, and run the 1-step OOM gate."""
    planner = ExecutionPlanner(config)
    pp_group = (
        parallelism_context.get_group("pp")
        if parallelism_context.pp_enabled
        else dist.group.WORLD
    )
    assert pp_group is not None
    rank = dist.get_rank(pp_group)
    world_size = dist.get_world_size(pp_group)

    seq_len = max_context_length
    local_batch = max(1, training.num_tokens_per_microbatch_per_dp_rank // seq_len)
    sample_tokens = torch.empty((local_batch, seq_len), dtype=torch.long, device="meta")
    num_mbs = max(1, parallelism.num_pp_microbatches)

    captured, task_graph, hw, compiled_plan = planner.compile(
        model=model,
        sample_args=(sample_tokens,),
        num_microbatches=num_mbs,
        device=device,
        group=pp_group,
        loss_fn=loss_fn,
        replica_factor=max(1, parallelism_context.dp_degree),
        dump_folder=dump_folder,
    )

    gloo_group = (
        dist.new_group(backend="gloo")
        if dist.is_initialized() and world_size > 1
        else None
    )
    is_meta = any(p.is_meta for p in model.parameters())
    meta_template = copy.deepcopy(model) if is_meta else None
    probe_vocab = max(1, min(1024, int(getattr(model, "vocab_size", 1024))))

    max_retries = config.lifecycle.max_oom_retries
    active_model: BaseModel = model
    runtime: ExecutionRuntime | None = None

    try:
        for attempt in range(max_retries + 1):
            candidate_model = (
                copy.deepcopy(meta_template) if meta_template is not None else model
            )
            materialize_plan_model(
                candidate_model,
                captured,
                task_graph,
                compiled_plan,
                rank=rank,
                world_size=world_size,
                device=device,
            )

            # Materialize meta tensors on GPU before running the 1-step OOM gate.
            mat_oom = False
            if is_meta:
                try:
                    candidate_model.to_empty(device=device)
                    with torch.no_grad():
                        for p in candidate_model.parameters():
                            if p.is_floating_point():
                                p.normal_(0.0, 0.02)
                            else:
                                p.zero_()
                except torch.OutOfMemoryError:
                    mat_oom = True

            oom_ranks: list[int] = []
            if dist.is_initialized() and world_size > 1:
                mat_box: list[bool | None] = [None] * world_size
                dist.all_gather_object(mat_box, mat_oom, group=gloo_group)
                oom_ranks = [r for r, flag in enumerate(mat_box) if flag]
            elif mat_oom:
                oom_ranks = [0]

            if not oom_ranks:
                transport = HybridTransport(
                    device=device,
                    group=pp_group,
                    cfg=config.transport,
                    comm_bucket_mb=config.lifecycle.comm_bucket_mb,
                )
                candidate_runtime = ExecutionRuntime(
                    model=candidate_model,
                    captured=captured,
                    task_graph=task_graph,
                    compiled_plan=compiled_plan,
                    transport=transport,
                    loss_fn=loss_fn,
                    device=device,
                    rank=rank,
                )
                probe_inputs = [
                    torch.randint(0, probe_vocab, (local_batch, seq_len), device=device)
                    for _ in range(num_mbs)
                ]
                probe_targets = [
                    torch.randint(0, probe_vocab, (local_batch, seq_len), device=device)
                    for _ in range(num_mbs)
                ]
                oom_ranks = candidate_runtime.probe_step_with_oom_gate(
                    probe_inputs,
                    probe_targets,
                    gloo_group=gloo_group,
                )
                del probe_inputs, probe_targets
                if not oom_ranks:
                    for p in candidate_model.parameters():
                        p.grad = None
                    active_model = candidate_model
                    runtime = candidate_runtime
                    break
                candidate_runtime.close()

            del candidate_model
            gc.collect()
            torch.cuda.empty_cache()

            if attempt >= max_retries:
                raise torch.OutOfMemoryError(
                    f"ExecutionPlan OOM on ranks {oom_ranks} persisted after {max_retries} backoff retries."
                )
            compiled_plan = planner.replan_after_oom(
                task_graph=task_graph,
                hw=hw,
                previous_plan=compiled_plan,
                oom_ranks=oom_ranks,
                attempt=attempt + 1,
                group=pp_group,
                dump_folder=dump_folder,
            )
    finally:
        if gloo_group is not None:
            dist.destroy_process_group(gloo_group)

    assert runtime is not None
    unit_devices: list[list[int]] = compiled_plan["plan"]["unit_devices"]
    has_first = any(
        u.layer_id == 0 and rank in unit_devices[u.id]
        for u in task_graph.units
        if u.kind == "Forward"
    )
    has_last = any(
        u.layer_id == task_graph.num_layers - 1 and rank in unit_devices[u.id]
        for u in task_graph.units
        if u.kind == "Forward"
    )
    return runtime, [active_model], has_first, has_last


def run_execution_plan_step(
    runtime: ExecutionRuntime,
    microbatch_group: tuple[Any, ...],
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """Execute one TorchTitan microbatch group through ExecutionRuntime."""
    arg_mbs, _kwarg_mbs, target_mbs, _loss_kwarg_mbs = microbatch_group
    inputs = [mb[0] for mb in arg_mbs] if arg_mbs is not None else []
    targets = list(target_mbs) if target_mbs is not None else None
    losses = runtime.step(inputs, targets, enable_grad=True)
    if losses:
        total_loss = torch.stack(losses).mean()
        metrics = [{"loss": lv.detach()} for lv in losses]
    else:
        total_loss = torch.zeros(1, device=runtime.device)
        metrics = []
    return total_loss, metrics
