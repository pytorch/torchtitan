# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Empirical BlockExecProbe executor measuring real forward/backward/remat latencies.

Purpose and Design Rationale
----------------------------
Measures single-block forward, backward, and activation-checkpointing (``full`` or
selective rematerialization) latencies and peak/steady memory deltas directly on real
streaming-captured logical activations from ``ActivationSnapshotStore``. Eliminates
hardcoded recomputation multipliers (such as 1.0x Forward) and analytical compute scaling.

Academic Background and Formal Definitions
------------------------------------------
- **Empirical Rematerialization Measurement**: Executing ``torch.utils.checkpoint``
  directly on the real block archetype captures hardware L2 cache warmth, memory
  bandwidth reuse, and selective checkpointing overheads empirically rather than assuming
  recompute equals an isolated forward pass.

Public API Overview
-------------------
- ``BlockExecProbeExecutor``: ``ProbeExecutor`` handling ``ProbeKey::BlockExec``.
  - ``probe_variant``: returns ``"BlockExec"``.
  - ``execute(key, payload, ctx)``: times the requested archetype, unit kind, parallel
    slice, and rematerialization mode on ``ctx.device``.

Example
-------
>>> from torchtitan.distributed.execution_plan.oracle.block_probes import BlockExecProbeExecutor
>>> BlockExecProbeExecutor().probe_variant
'BlockExec'

References
----------
- Jain et al., "Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization,"
  MLSys 2020.
"""

import time
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from torchtitan.distributed.execution_plan.ir import (
    BlockParallelSpec,
    EmpiricalDistribution,
    ProbeRecord,
)
from torchtitan.distributed.execution_plan.meta_init import (
    dematerialize_to_meta_,
    has_meta_tensors,
    materialize_meta_module_,
)
from torchtitan.distributed.execution_plan.oracle.probes import ProbeContext, ProbeExecutor


def _first_tensor(obj: Any) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, torch.Tensor):
                return item
    if isinstance(obj, dict):
        for item in obj.values():
            if isinstance(item, torch.Tensor):
                return item
    raise ValueError(f"Expected Tensor output from block forward, got {type(obj)!r}.")


def _find_archetype_step(ctx: ProbeContext, archetype_id: int) -> Any:
    for step in ctx.captured.steps:
        if step.archetype_id == archetype_id:
            return step
    raise KeyError(f"No CapturedStep found for archetype_id={archetype_id}.")


def _time_callable_us(
    fn: Any,
    device: torch.device,
    num_warmup: int,
    num_samples: int,
) -> tuple[list[float], int, int]:
    for _ in range(num_warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)
    else:
        base_mem = 0

    samples_us: list[float] = []
    for _ in range(num_samples):
        if device.type == "cuda":
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            fn()
            ev_e.record()
            torch.cuda.synchronize(device)
            samples_us.append(max(0.01, float(ev_s.elapsed_time(ev_e)) * 1000.0))
        else:
            t0 = time.perf_counter()
            fn()
            samples_us.append(max(0.01, (time.perf_counter() - t0) * 1e6))

    if device.type == "cuda":
        peak_delta = max(0, int(torch.cuda.max_memory_allocated(device)) - base_mem)
        steady_delta = max(0, int(torch.cuda.memory_allocated(device)) - base_mem)
    else:
        peak_delta = 0
        steady_delta = 0
    return samples_us, peak_delta, steady_delta


class BlockExecProbeExecutor(ProbeExecutor):
    """Measures empirical latency and HBM deltas for `ProbeKey::BlockExec`."""

    @property
    def probe_variant(self) -> str:
        return "BlockExec"

    def execute(
        self,
        key: dict[str, Any],
        payload: dict[str, Any],
        ctx: ProbeContext,
    ) -> ProbeRecord:
        archetype_id = int(payload["archetype_id"])
        kind = str(payload["kind"])
        remat_mode = str(payload.get("remat_mode", "none"))
        p_raw = payload.get("parallel", {})
        parallel = BlockParallelSpec(
            dp_shard=int(p_raw.get("dp_shard", 1)),
            dp_replicate=int(p_raw.get("dp_replicate", 1)),
            tp=int(p_raw.get("tp", 1)),
            sp=int(p_raw.get("sp", 1)),
            cp=int(p_raw.get("cp", 1)),
            ep=int(p_raw.get("ep", 1)),
        )

        step = _find_archetype_step(ctx, archetype_id)
        mod = step.module
        adapter = step.call_adapter
        was_meta = has_meta_tensors(mod)
        orig_dev = next(
            (p.device for p in mod.parameters(recurse=True)),
            next((b.device for b in mod.buffers(recurse=True)), ctx.device),
        )
        moved = False
        if was_meta:
            materialize_meta_module_(mod, ctx.device, seed=42 + archetype_id)
        elif orig_dev != ctx.device:
            mod.to(ctx.device)
            moved = True

        inputs = tuple(
            ctx.activations.slice_inputs_for_parallel(
                archetype_id,
                parallel,
                ctx.device,
            )
        )

        def _call_mod(*flat_args: torch.Tensor) -> Any:
            if adapter is not None:
                return adapter.invoke(mod, flat_args)
            return mod(*flat_args)

        try:
            if kind in ("Forward", "Glue"):
                def _run_fwd() -> None:
                    with torch.no_grad():
                        _ = _call_mod(*inputs)

                samples, peak_b, steady_b = _time_callable_us(
                    _run_fwd,
                    ctx.device,
                    ctx.config.num_warmup_iters,
                    ctx.config.num_profile_samples,
                )
            else:
                use_ckpt = remat_mode != "none"

                def _run_bwd() -> None:
                    req_in = [
                        t.detach().requires_grad_(t.is_floating_point()) for t in inputs
                    ]
                    if use_ckpt:
                        out = _first_tensor(
                            torch_checkpoint(_call_mod, *req_in, use_reentrant=False)
                        )
                    else:
                        out = _first_tensor(_call_mod(*req_in))
                    if out.requires_grad:
                        grad_out = torch.ones_like(out)
                        out.backward(grad_out)
                    mod.zero_grad(set_to_none=True)

                samples, peak_b, steady_b = _time_callable_us(
                    _run_bwd,
                    ctx.device,
                    ctx.config.num_warmup_iters,
                    ctx.config.num_profile_samples,
                )
        finally:
            if was_meta:
                dematerialize_to_meta_(mod)
                if ctx.device.type == "cuda":
                    torch.cuda.empty_cache()
            elif moved:
                mod.to(orig_dev)
                if ctx.device.type == "cuda":
                    torch.cuda.empty_cache()

        return ProbeRecord(
            key=key,
            latency=EmpiricalDistribution.from_samples(samples),
            peak_mem_delta_bytes=peak_b,
            steady_mem_delta_bytes=steady_b,
            status="Ok",
        )
