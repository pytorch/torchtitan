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
import torch.distributed as dist

from torchtitan.distributed.execution_plan.compiler.aot_blocks import (
    SplitBlockRunner,
    _configure_inductor_runtime,
    _make_ep_overlap_inductor_backend,
)
from torchtitan.distributed.execution_plan.compiler.kernel_registry import (
    chunked_linear_cross_entropy_fwd_bwd,
)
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
from torchtitan.distributed.execution_plan.parallel.ep import (
    LocalGrouped3dExpertsShard,
    is_3d_gated_experts_module,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    allocated_memory_bytes,
    peak_memory_bytes,
    reset_peak_memory_stats,
)


def _find_archetype_step(ctx: ProbeContext, archetype_id: int) -> Any:
    for step in ctx.captured.steps:
        if step.archetype_id == archetype_id:
            return step
    raise KeyError(f"No CapturedStep found for archetype_id={archetype_id}.")


def _param_grad_bytes(mod: torch.nn.Module) -> int:
    total = 0
    for p in mod.parameters(recurse=True):
        if p.grad is not None and p.grad.is_cuda:
            total += p.grad.numel() * p.grad.element_size()
    return total


class _LocalSparseTableProbeShard(torch.nn.Module):
    """Single-GPU local row-shard proxy for probing 1B+ sparse lookup tables without OOM."""

    def __init__(
        self,
        orig: torch.nn.Module,
        *,
        shard_divisor: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        orig_w = getattr(orig, "weight")
        total_rows = int(orig_w.shape[0])
        dim = int(orig_w.shape[1])
        div = max(1, int(shard_divisor))
        self.local_rows = max(1, (total_rows + div - 1) // div)
        self.weight = torch.nn.Parameter(
            torch.empty((self.local_rows, dim), dtype=orig_w.dtype, device=device).normal_(0.0, 0.02),
            requires_grad=bool(orig_w.requires_grad),
        )

    def forward(self, ids: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        out_dtype = dtype if dtype is not None else self.weight.dtype
        local_ids = ids.long().remainder(self.local_rows)
        return self.weight.index_select(0, local_ids.reshape(-1)).reshape(
            *ids.shape, self.weight.shape[1]
        ).to(dtype=out_dtype)


def _is_large_sparse_table_child(mod: torch.nn.Module, min_params: int = 1_000_000_000) -> bool:
    w = getattr(mod, "weight", None)
    return (
        isinstance(w, torch.nn.Parameter)
        and w.ndim == 2
        and int(w.numel()) >= min_params
        and (isinstance(mod, torch.nn.Embedding) or hasattr(mod, "total_rows"))
    )


def _time_callable_us(
    fn: Any,
    device: torch.device,
    num_warmup: int,
    num_samples: int,
    *,
    setup_fn: Any | None = None,
    teardown_fn: Any | None = None,
    exclude_param_grad_mod: torch.nn.Module | None = None,
) -> tuple[list[float], int, int]:
    for _ in range(num_warmup):
        state = setup_fn() if setup_fn is not None else None
        out = fn(state) if setup_fn is not None else fn()
        if teardown_fn is not None:
            teardown_fn(state, out)
        del state, out

    samples_us: list[float] = []
    peak_delta = 0
    steady_delta = 0
    for sample_idx in range(num_samples):
        state = setup_fn() if setup_fn is not None else None
        is_last = sample_idx == num_samples - 1
        if device.type == "cuda":
            pre_mem = 0
            pre_grad = 0
            if is_last:
                torch.cuda.synchronize(device)
                reset_peak_memory_stats(device)
                pre_mem = allocated_memory_bytes(device)
                if exclude_param_grad_mod is not None:
                    pre_grad = _param_grad_bytes(exclude_param_grad_mod)
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            out = fn(state) if setup_fn is not None else fn()
            ev_e.record()
            torch.cuda.synchronize(device)
            samples_us.append(max(0.01, float(ev_s.elapsed_time(ev_e)) * 1000.0))
            if is_last:
                post_mem = allocated_memory_bytes(device)
                post_peak = peak_memory_bytes(device)
                grad_delta = (
                    max(0, _param_grad_bytes(exclude_param_grad_mod) - pre_grad)
                    if exclude_param_grad_mod is not None
                    else 0
                )
                peak_delta = max(0, post_peak - pre_mem - grad_delta)
                steady_delta = max(0, post_mem - pre_mem - grad_delta)
        else:
            t0 = time.perf_counter()
            out = fn(state) if setup_fn is not None else fn()
            samples_us.append(max(0.01, (time.perf_counter() - t0) * 1e6))
        if teardown_fn is not None:
            teardown_fn(state, out)
        del state, out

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
        compile_mode = str(payload.get("compile_mode", "ExplicitPythonOp"))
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
        arch_spec = next(
            (a for a in ctx.captured.archetypes if a.id == archetype_id),
            None,
        )
        # Selective activation checkpointing mutates cached buffers inside grouped-GEMM MoE kernels;
        # reject SAC cleanly for MoE archetypes so full recomputation or Keep is selected instead.
        if (
            arch_spec is not None
            and arch_spec.is_moe
            and remat_mode in ("attn_only", "ffn_only")
        ):
            return ProbeRecord(
                key=key,
                latency=EmpiricalDistribution.from_samples([1.0]),
                peak_mem_delta_bytes=0,
                steady_mem_delta_bytes=0,
                status="Unsupported",
            )
        mod = step.module
        adapter = step.call_adapter
        was_meta = has_meta_tensors(mod)
        orig_dev = next(
            (p.device for p in mod.parameters(recurse=True)),
            next((b.device for b in mod.buffers(recurse=True)), ctx.device),
        )
        # Substitute any Python-loop 3D gated-MLP expert submodule with `LocalGrouped3dExpertsShard`
        # (`ep_size=parallel.ep`) BEFORE materializing so both `ep == 1` and `ep > 1` probes measure
        # exact fused Tensor-Core `torch._grouped_mm` execution and `E / ep` HBM footprint.
        saved_ep_children: list[tuple[torch.nn.Module, str, torch.nn.Module]] = []
        saved_sparse_children: list[tuple[torch.nn.Module, str, torch.nn.Module]] = []
        sparse_div = max(
            1,
            dist.get_world_size() if dist.is_initialized() else 1,
            parallel.total_group_size(),
        )
        orig_mod_for_probe = mod
        if _is_large_sparse_table_child(mod):
            # Top-level module itself is a 1B+ sparse table (e.g. 20B Engram): probe a
            # local 1/W row shard instead of materializing all 40+ GB on one GPU.
            mod = _LocalSparseTableProbeShard(
                mod,
                shard_divisor=sparse_div,
                device=ctx.device,
            )
            was_meta = False
        else:
            for parent in mod.modules():
                for child_name, child_mod in parent.named_children():
                    if is_3d_gated_experts_module(child_mod):
                        saved_ep_children.append((parent, child_name, child_mod))
                    elif _is_large_sparse_table_child(child_mod):
                        saved_sparse_children.append((parent, child_name, child_mod))
            for parent, child_name, child_mod in saved_ep_children:
                setattr(
                    parent,
                    child_name,
                    LocalGrouped3dExpertsShard.from_experts_module(
                        child_mod,
                        ep_size=parallel.ep,
                        device=ctx.device,
                        preserve_params=(parallel.ep <= 1),
                    ),
                )
            for parent, child_name, child_mod in saved_sparse_children:
                setattr(
                    parent,
                    child_name,
                    _LocalSparseTableProbeShard(
                        child_mod,
                        shard_divisor=sparse_div,
                        device=ctx.device,
                    ),
                )
        moved = False
        if has_meta_tensors(mod):
            materialize_meta_module_(mod, ctx.device, seed=42 + archetype_id)
        elif orig_dev != ctx.device:
            mod.to(ctx.device)
            moved = True

        inputs = tuple(
            t.contiguous() if isinstance(t, torch.Tensor) else t
            for t in ctx.activations.slice_inputs_for_parallel(
                archetype_id,
                parallel,
                ctx.device,
            )
        )

        split_bw = kind in ("BackwardInput", "BackwardWeight")
        is_non_exportable = bool(step.is_glue or step.non_exportable)
        use_compile = (
            compile_mode in ("AotInductorEager", "AotInductorCudaGraph", "FusedKernelVariant")
            and ctx.device.type == "cuda"
            and not is_non_exportable
        )
        run_mod: Any = mod
        if use_compile and not split_bw:
            _configure_inductor_runtime()
            try:
                run_mod = torch.compile(
                    mod,
                    backend=_make_ep_overlap_inductor_backend(compile_mode),
                    dynamic=False,
                )
            except Exception:
                for parent, child_name, orig_child in saved_ep_children:
                    setattr(parent, child_name, orig_child)
                for parent, child_name, orig_child in saved_sparse_children:
                    setattr(parent, child_name, orig_child)
                if was_meta:
                    dematerialize_to_meta_(mod)
                    torch.cuda.empty_cache()
                elif moved:
                    mod.to(orig_dev)
                    torch.cuda.empty_cache()
                return ProbeRecord(
                    key=key,
                    latency=EmpiricalDistribution.from_samples([1.0]),
                    peak_mem_delta_bytes=0,
                    steady_mem_delta_bytes=0,
                    status="Unsupported",
                )

        runner = SplitBlockRunner(
            mod,
            remat_mode=remat_mode if remat_mode in ("none", "full", "attn_only", "ffn_only") else "none",
            compile_mode=compile_mode if use_compile else "ExplicitPythonOp",
            compiled_callable=run_mod if (use_compile and not split_bw) else None,
            call_adapter=adapter,
            split_bw=split_bw,
            non_exportable=is_non_exportable,
        )

        try:
            is_fused_lm_head = (
                ctx.fused_chunked_loss_archetype_id is not None
                and int(archetype_id) == int(ctx.fused_chunked_loss_archetype_id)
                and isinstance(mod, torch.nn.Linear)
                and len(inputs) == 1
                and isinstance(inputs[0], torch.Tensor)
            )
            if is_fused_lm_head:
                x_in = inputs[0]
                fake_tgt = torch.zeros(
                    x_in.shape[:-1], dtype=torch.long, device=x_in.device
                )
                fake_grad_out = torch.ones((), dtype=torch.float32, device=x_in.device)
                chunk_sz = int(ctx.fused_chunked_loss_chunk_size)
                if kind in ("Forward", "Glue"):
                    def _run_fused_lm_fwd() -> Any:
                        with torch.no_grad():
                            loss_val, _valid, gx, gw, gb = chunked_linear_cross_entropy_fwd_bwd(
                                x_in,
                                mod.weight,
                                fake_tgt,
                                fake_grad_out,
                                bias=mod.bias,
                                chunk_size=chunk_sz,
                                need_grad_h=True,
                                need_grad_w=bool(mod.weight.requires_grad),
                                need_grad_b=bool(
                                    mod.bias is not None and mod.bias.requires_grad
                                ),
                            )
                        del gx, gw, gb
                        return loss_val

                    samples, peak_b, _ = _time_callable_us(
                        _run_fused_lm_fwd,
                        ctx.device,
                        ctx.config.num_warmup_iters,
                        ctx.config.num_profile_samples,
                    )
                    # Single-pass fused LM-head CE never retains full [B, S, V] logits across
                    # forward->backward; only scalar loss + input hidden state remain live.
                    steady_b = 0
                else:
                    # Gradients (dX, dW, dB) were already computed in the single-pass forward.
                    samples = [1.0] * max(1, int(ctx.config.num_profile_samples))
                    peak_b = 0
                    steady_b = 0
                del fake_tgt, fake_grad_out
            elif kind in ("Forward", "Glue"):
                def _run_fwd() -> Any:
                    return runner.run_forward(inputs, is_recompute=False)

                samples, peak_b, steady_b = _time_callable_us(
                    _run_fwd,
                    ctx.device,
                    ctx.config.num_warmup_iters,
                    ctx.config.num_profile_samples,
                )
            else:
                def _setup_bwd() -> tuple[Any, tuple[torch.Tensor | None, ...]]:
                    outs, bctx = runner.run_forward(inputs, is_recompute=False)
                    grad_outs = tuple(
                        torch.ones_like(t) if t.is_floating_point() else None
                        for t in outs
                    )
                    return bctx, grad_outs

                def _teardown_bwd(
                    _state: tuple[Any, tuple[torch.Tensor | None, ...]],
                    _out: Any,
                ) -> None:
                    mod.zero_grad(set_to_none=True)

                if kind == "BackwardInput":
                    def _run_bx(state: tuple[Any, tuple[torch.Tensor | None, ...]]) -> Any:
                        bctx, grad_outs = state
                        return runner.run_backward_input(bctx, grad_outs)

                    samples, peak_b, steady_b = _time_callable_us(
                        _run_bx,
                        ctx.device,
                        ctx.config.num_warmup_iters,
                        ctx.config.num_profile_samples,
                        setup_fn=_setup_bwd,
                        teardown_fn=_teardown_bwd,
                        exclude_param_grad_mod=mod,
                    )
                elif kind == "BackwardWeight":
                    def _setup_bw() -> tuple[Any, tuple[torch.Tensor | None, ...]]:
                        outs, bctx = runner.run_forward(inputs, is_recompute=True)
                        grad_outs = tuple(
                            torch.ones_like(t) if t.is_floating_point() else None
                            for t in outs
                        )
                        if bctx.aot_graph is not None:
                            runner.run_backward_input(bctx, grad_outs)
                        return bctx, grad_outs

                    def _run_bw(state: tuple[Any, tuple[torch.Tensor | None, ...]]) -> Any:
                        bctx, grad_outs = state
                        runner.run_backward_weight(bctx, grad_outs)
                        return None

                    samples, peak_b, steady_b = _time_callable_us(
                        _run_bw,
                        ctx.device,
                        ctx.config.num_warmup_iters,
                        ctx.config.num_profile_samples,
                        setup_fn=_setup_bw,
                        teardown_fn=_teardown_bwd,
                        exclude_param_grad_mod=mod,
                    )
                else:
                    def _run_bcomb(state: tuple[Any, tuple[torch.Tensor | None, ...]]) -> Any:
                        bctx, grad_outs = state
                        return runner.run_backward_combined(bctx, grad_outs)

                    samples, peak_b, steady_b = _time_callable_us(
                        _run_bcomb,
                        ctx.device,
                        ctx.config.num_warmup_iters,
                        ctx.config.num_profile_samples,
                        setup_fn=_setup_bwd,
                        teardown_fn=_teardown_bwd,
                        exclude_param_grad_mod=mod,
                    )
        except torch.OutOfMemoryError:
            if ctx.device.type == "cuda":
                torch.cuda.empty_cache()
            return ProbeRecord(
                key=key,
                latency=EmpiricalDistribution.from_samples([1.0]),
                peak_mem_delta_bytes=0,
                steady_mem_delta_bytes=0,
                status="Oom",
            )
        except Exception:
            is_optional_variant = (
                use_compile
                or remat_mode in ("attn_only", "ffn_only")
                or parallel.tp > 1
                or parallel.sp > 1
                or parallel.cp > 1
            )
            if not is_optional_variant:
                raise
            return ProbeRecord(
                key=key,
                latency=EmpiricalDistribution.from_samples([1.0]),
                peak_mem_delta_bytes=0,
                steady_mem_delta_bytes=0,
                status="Unsupported",
            )
        finally:
            if mod is not orig_mod_for_probe:
                del mod
                if ctx.device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                for parent, child_name, orig_child in saved_ep_children:
                    setattr(parent, child_name, orig_child)
                for parent, child_name, orig_child in saved_sparse_children:
                    setattr(parent, child_name, orig_child)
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
