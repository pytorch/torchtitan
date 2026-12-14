# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Level-1 meta-tensor capture of arbitrary PyTorch models into an immutable TaskGraph.

Traces an arbitrary `nn.Module` (including looped transformers, skip connections, tied
weights, and multi-branch graphs) on `meta` tensors by intercepting atomic module calls,
aliasing shared physical `nn.Module` parameters onto a single canonical `StateId`, and
unrolling `M` microbatches with optional `BackwardInput` / `BackwardWeight` separation.
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from torchtitan.distributed.execution_plan.ir import (
    DistributionSpec,
    ExecUnit,
    ExecUnitProfile,
    MeshSpec,
    StateSpec,
    TaskGraph,
    ValueSpec,
)


@dataclass(slots=True)
class CapturedStep:
    """One forward invocation recorded during meta-tensor execution trace."""

    step_idx: int
    fqn: str
    module: nn.Module
    state_id: int
    loop_iter: int
    input_tensor_ids: list[int]
    output_tensor_ids: list[int]
    input_shapes: list[tuple[int, ...]]
    input_dtypes: list[torch.dtype]
    output_nbytes: int


@dataclass(slots=True)
class CapturedModelGraph:
    """Structured single-microbatch execution topology captured from a meta model."""

    steps: list[CapturedStep]
    fqn_to_module: dict[str, nn.Module]
    state_specs: list[StateSpec]
    state_id_to_fqn: list[str]
    archetype_key_to_id: dict[tuple[Any, ...], int]
    step_archetypes: list[int]
    step_edges: list[tuple[int, int, int]]  # (src_step, dst_step, nbytes)


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _extract_tensors(obj: Any) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            out.extend(_extract_tensors(item))
    elif isinstance(obj, dict):
        for item in obj.values():
            out.extend(_extract_tensors(item))
    return out


def _select_atomic_modules(
    root: nn.Module,
    atomic_type_names: tuple[str, ...],
) -> dict[str, nn.Module]:
    """Identify atomic ExecUnit modules via top-down walk stopping at semantic boundaries."""
    selected: dict[str, nn.Module] = {}
    type_set = set(atomic_type_names)

    def walk(mod: nn.Module, prefix: str) -> None:
        children = list(mod.named_children())
        if prefix and (
            type(mod).__name__ in type_set
            or getattr(mod, "_is_atomic_exec_unit", False)
            or not children
        ):
            selected[prefix] = mod
            return
        for name, child in children:
            child_fqn = f"{prefix}.{name}" if prefix else name
            walk(child, child_fqn)

    walk(root, "")
    if not selected:
        raise ValueError("No atomic ExecUnit modules discovered in model.")
    return selected


def _module_state_bytes(mod: nn.Module, fp32_master_adam: bool = True) -> tuple[int, int, int]:
    """Compute unique parameter, gradient, and optimizer state bytes for a module."""
    seen: set[int] = set()
    param_bytes = 0
    grad_bytes = 0
    opt_bytes = 0
    for p in mod.parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        numel = int(p.numel())
        p_b = numel * int(p.element_size())
        param_bytes += p_b
        grad_bytes += p_b
        # Production FP32 master weight (4B) + Adam m (4B) + Adam v (4B) + FP32 grad staging (4B)
        # = 16B/param when params are bf16/fp16, or 8B/param when params are already fp32.
        if fp32_master_adam:
            opt_bytes += numel * (16 if p.element_size() < 4 else 8)
        else:
            opt_bytes += numel * 2 * int(p.element_size())
    return param_bytes, grad_bytes, opt_bytes


def capture_model_graph(
    model: nn.Module,
    sample_args: tuple[Any, ...],
    sample_kwargs: dict[str, Any] | None = None,
    *,
    atomic_type_names: tuple[str, ...] = (
        "TransformerBlock",
        "Attention",
        "FeedForward",
        "MoE",
    ),
    fp32_master_adam: bool = True,
) -> CapturedModelGraph:
    """Trace one forward pass (on meta or real tensors) to capture exact DAG & loop aliasing."""
    sample_kwargs = sample_kwargs or {}
    atomic_mods = _select_atomic_modules(model, atomic_type_names)

    # Alias physical modules sharing parameters (e.g., tied embedding / lm_head or looped blocks)
    # onto a single canonical StateId.
    param_ptr_to_state: dict[int, int] = {}
    fqn_to_state: dict[str, int] = {}
    state_specs: list[StateSpec] = []
    state_id_to_fqn: list[str] = []

    for fqn, mod in atomic_mods.items():
        shared_sid: int | None = None
        for p in mod.parameters():
            if p.requires_grad and id(p) in param_ptr_to_state:
                shared_sid = param_ptr_to_state[id(p)]
                break
        if shared_sid is None:
            sid = len(state_specs)
            p_b, g_b, o_b = _module_state_bytes(mod, fp32_master_adam=fp32_master_adam)
            state_specs.append(
                StateSpec(
                    id=sid,
                    name=fqn,
                    param_bytes=p_b,
                    grad_bytes=g_b,
                    opt_bytes=o_b,
                    can_shard_fsdp=p_b > 0,
                    can_offload_cpu=p_b > 0,
                )
            )
            state_id_to_fqn.append(fqn)
            for p in mod.parameters():
                if p.requires_grad:
                    param_ptr_to_state[id(p)] = sid
            fqn_to_state[fqn] = sid
        else:
            fqn_to_state[fqn] = shared_sid

    steps: list[CapturedStep] = []
    tensor_producer: dict[int, tuple[int, int]] = {}
    pinned_refs: list[torch.Tensor] = []
    edge_map: dict[tuple[int, int], int] = {}
    visit_counts: dict[int, int] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def make_hook(fqn: str, mod: nn.Module):
        def hook(_m: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            sid = fqn_to_state[fqn]
            loop_iter = visit_counts.get(sid, 0)
            visit_counts[sid] = loop_iter + 1

            in_tensors = _extract_tensors(inp)
            out_tensors = _extract_tensors(out)
            step_idx = len(steps)
            out_nbytes = sum(_tensor_nbytes(t) for t in out_tensors)

            # Resolve incoming edges immediately while input tensors are live and unique.
            for t in in_tensors:
                prod = tensor_producer.get(id(t))
                if prod is not None and prod[0] < step_idx:
                    key = (prod[0], step_idx)
                    edge_map[key] = edge_map.get(key, 0) + prod[1]

            steps.append(
                CapturedStep(
                    step_idx=step_idx,
                    fqn=fqn,
                    module=mod,
                    state_id=sid,
                    loop_iter=loop_iter,
                    input_tensor_ids=[id(t) for t in in_tensors],
                    output_tensor_ids=[id(t) for t in out_tensors],
                    input_shapes=[tuple(t.shape) for t in in_tensors],
                    input_dtypes=[t.dtype for t in in_tensors],
                    output_nbytes=out_nbytes,
                )
            )
            for t in out_tensors:
                pinned_refs.append(t)
                tensor_producer[id(t)] = (step_idx, _tensor_nbytes(t))

        return hook

    for fqn, mod in atomic_mods.items():
        hooks.append(mod.register_forward_hook(make_hook(fqn, mod)))

    try:
        with torch.no_grad():
            model(*sample_args, **sample_kwargs)
    finally:
        for h in hooks:
            h.remove()
        pinned_refs.clear()

    if not steps:
        raise ValueError("Forward trace captured zero ExecUnit invocations.")

    # Deduplicate structural archetypes (identical module class + parameter count + input signature).
    archetype_key_to_id: dict[tuple[Any, ...], int] = {}
    step_archetypes: list[int] = []
    for step in steps:
        nparams = sum(p.numel() for p in step.module.parameters())
        key = (
            type(step.module).__qualname__,
            nparams,
            tuple(step.input_shapes),
            tuple(str(dt) for dt in step.input_dtypes),
        )
        if key not in archetype_key_to_id:
            archetype_key_to_id[key] = len(archetype_key_to_id)
        step_archetypes.append(archetype_key_to_id[key])

    step_edges = [(src, dst, nb) for (src, dst), nb in sorted(edge_map.items())]
    return CapturedModelGraph(
        steps=steps,
        fqn_to_module=atomic_mods,
        state_specs=state_specs,
        state_id_to_fqn=state_id_to_fqn,
        archetype_key_to_id=archetype_key_to_id,
        step_archetypes=step_archetypes,
        step_edges=step_edges,
    )


def build_task_graph(
    captured: CapturedModelGraph,
    archetype_profiles: dict[tuple[int, str], ExecUnitProfile],
    *,
    num_microbatches: int,
    split_bw: bool = True,
    replica_factor: int = 1,
) -> TaskGraph:
    """Lower a CapturedModelGraph + empirical archetype profiles into a finite TaskGraph DAG."""
    if num_microbatches <= 0:
        raise ValueError("num_microbatches must be > 0.")

    # Flatten profiles into dense list indexed by archetype_id.
    profiles: list[ExecUnitProfile] = []
    profile_lookup: dict[tuple[int, str], int] = {}
    for key, prof in sorted(archetype_profiles.items()):
        dense_id = len(profiles)
        profiles.append(
            ExecUnitProfile(
                archetype_id=dense_id,
                name=prof.name,
                gpu_latency=prof.gpu_latency,
                cpu_latency=prof.cpu_latency,
                workspace_bytes=prof.workspace_bytes,
                workspace_p99_bytes=prof.workspace_p99_bytes,
                saved_ctx_bytes=prof.saved_ctx_bytes,
                flops=prof.flops,
            )
        )
        profile_lookup[key] = dense_id

    # Add generic Reduce and OptimizerStep profiles.
    reduce_arch_id = len(profiles)
    profiles.append(
        ExecUnitProfile(
            archetype_id=reduce_arch_id,
            name="reduce_sync",
            gpu_latency=DistributionSpec.from_samples([25.0, 30.0, 35.0]),
            cpu_latency=None,
            workspace_bytes=0,
            workspace_p99_bytes=0,
            saved_ctx_bytes=0,
            flops=0,
        )
    )
    opt_arch_id = len(profiles)
    profiles.append(
        ExecUnitProfile(
            archetype_id=opt_arch_id,
            name="optimizer_step",
            gpu_latency=DistributionSpec.from_samples([150.0, 180.0, 210.0]),
            cpu_latency=DistributionSpec.from_samples([1200.0, 1400.0, 1600.0]),
            workspace_bytes=0,
            workspace_p99_bytes=0,
            saved_ctx_bytes=0,
            flops=0,
        )
    )

    num_steps = len(captured.steps)
    in_edges: list[list[tuple[int, int]]] = [[] for _ in range(num_steps)]
    out_edges: list[list[tuple[int, int]]] = [[] for _ in range(num_steps)]
    for src, dst, nb in captured.step_edges:
        out_edges[src].append((dst, nb))
        in_edges[dst].append((src, nb))

    units: list[ExecUnit] = []
    values: list[ValueSpec] = []
    state_grad_vals: list[list[int]] = [[] for _ in range(len(captured.state_specs))]

    for mb in range(num_microbatches):
        fwd_uid: list[int] = [0] * num_steps
        ctx_vid: list[int] = [0] * num_steps
        edge_fwd_vid: dict[tuple[int, int], int] = {}

        # Forward units.
        for s_idx, step in enumerate(captured.steps):
            arch = captured.step_archetypes[s_idx]
            f_prof_id = profile_lookup[(arch, "Forward")]
            uid = len(units)
            fwd_uid[s_idx] = uid

            inputs: list[int] = []
            for src_s, _nb in in_edges[s_idx]:
                vid = edge_fwd_vid[(src_s, s_idx)]
                inputs.append(vid)
                values[vid].consumers.append(uid)

            outputs: list[int] = []
            for dst_s, nb in out_edges[s_idx]:
                vid = len(values)
                values.append(
                    ValueSpec(
                        id=vid,
                        kind="Transient",
                        nbytes=nb,
                        p99_nbytes=nb,
                        reducible=False,
                        producer=uid,
                        consumers=[],
                        state_id=None,
                    )
                )
                edge_fwd_vid[(s_idx, dst_s)] = vid
                outputs.append(vid)

            # Autograd saved context produced by Forward.
            ctx_bytes = profiles[f_prof_id].saved_ctx_bytes
            cvid = len(values)
            values.append(
                ValueSpec(
                    id=cvid,
                    kind="AutogradCtx",
                    nbytes=ctx_bytes,
                    p99_nbytes=ctx_bytes,
                    reducible=False,
                    producer=uid,
                    consumers=[],
                    state_id=None,
                )
            )
            ctx_vid[s_idx] = cvid
            outputs.append(cvid)

            units.append(
                ExecUnit(
                    id=uid,
                    archetype_id=f_prof_id,
                    kind="Forward",
                    mesh=MeshSpec(),
                    microbatch=mb,
                    layer_id=s_idx,
                    loop_iter=step.loop_iter,
                    state_id=step.state_id,
                    paired_forward=None,
                    inputs=inputs,
                    outputs=outputs,
                    allow_cpu=False,
                )
            )

        # Backward units in reverse topological order.
        edge_bwd_vid: dict[tuple[int, int], int] = {}
        for s_idx in range(num_steps - 1, -1, -1):
            step = captured.steps[s_idx]
            arch = captured.step_archetypes[s_idx]
            f_uid = fwd_uid[s_idx]
            cvid = ctx_vid[s_idx]

            incoming_grads: list[int] = []
            for dst_s, _nb in out_edges[s_idx]:
                gvid = edge_bwd_vid[(dst_s, s_idx)]
                incoming_grads.append(gvid)
            # Terminal step depends directly on its own forward output / context.
            if not out_edges[s_idx]:
                incoming_grads.append(cvid)

            if split_bw:
                bx_prof_id = profile_lookup[(arch, "BackwardInput")]
                bw_prof_id = profile_lookup[(arch, "BackwardWeight")]

                bx_uid = len(units)
                bx_inputs = [cvid] + [g for g in incoming_grads if g != cvid]
                for vid in bx_inputs:
                    values[vid].consumers.append(bx_uid)

                bx_outputs: list[int] = []
                for src_s, nb in in_edges[s_idx]:
                    gvid = len(values)
                    values.append(
                        ValueSpec(
                            id=gvid,
                            kind="Transient",
                            nbytes=nb,
                            p99_nbytes=nb,
                            reducible=False,
                            producer=bx_uid,
                            consumers=[],
                            state_id=None,
                        )
                    )
                    edge_bwd_vid[(s_idx, src_s)] = gvid
                    bx_outputs.append(gvid)

                units.append(
                    ExecUnit(
                        id=bx_uid,
                        archetype_id=bx_prof_id,
                        kind="BackwardInput",
                        mesh=MeshSpec(),
                        microbatch=mb,
                        layer_id=s_idx,
                        loop_iter=step.loop_iter,
                        state_id=step.state_id,
                        paired_forward=f_uid,
                        inputs=bx_inputs,
                        outputs=bx_outputs,
                        allow_cpu=False,
                    )
                )

                bw_uid = len(units)
                bw_inputs = [cvid] + [g for g in incoming_grads if g != cvid]
                for vid in bw_inputs:
                    values[vid].consumers.append(bw_uid)
                wg_vid = len(values)
                values.append(
                    ValueSpec(
                        id=wg_vid,
                        kind="Transient",
                        nbytes=0,
                        p99_nbytes=0,
                        reducible=True,
                        producer=bw_uid,
                        consumers=[],
                        state_id=step.state_id,
                    )
                )
                state_grad_vals[step.state_id].append(wg_vid)
                units.append(
                    ExecUnit(
                        id=bw_uid,
                        archetype_id=bw_prof_id,
                        kind="BackwardWeight",
                        mesh=MeshSpec(),
                        microbatch=mb,
                        layer_id=s_idx,
                        loop_iter=step.loop_iter,
                        state_id=step.state_id,
                        paired_forward=f_uid,
                        inputs=bw_inputs,
                        outputs=[wg_vid],
                        allow_cpu=False,
                    )
                )
            else:
                bc_prof_id = profile_lookup[(arch, "BackwardCombined")]
                bc_uid = len(units)
                bc_inputs = [cvid] + [g for g in incoming_grads if g != cvid]
                for vid in bc_inputs:
                    values[vid].consumers.append(bc_uid)

                bc_outputs: list[int] = []
                for src_s, nb in in_edges[s_idx]:
                    gvid = len(values)
                    values.append(
                        ValueSpec(
                            id=gvid,
                            kind="Transient",
                            nbytes=nb,
                            p99_nbytes=nb,
                            reducible=False,
                            producer=bc_uid,
                            consumers=[],
                            state_id=None,
                        )
                    )
                    edge_bwd_vid[(s_idx, src_s)] = gvid
                    bc_outputs.append(gvid)

                wg_vid = len(values)
                values.append(
                    ValueSpec(
                        id=wg_vid,
                        kind="Transient",
                        nbytes=0,
                        p99_nbytes=0,
                        reducible=True,
                        producer=bc_uid,
                        consumers=[],
                        state_id=step.state_id,
                    )
                )
                bc_outputs.append(wg_vid)
                state_grad_vals[step.state_id].append(wg_vid)
                units.append(
                    ExecUnit(
                        id=bc_uid,
                        archetype_id=bc_prof_id,
                        kind="BackwardCombined",
                        mesh=MeshSpec(),
                        microbatch=mb,
                        layer_id=s_idx,
                        loop_iter=step.loop_iter,
                        state_id=step.state_id,
                        paired_forward=f_uid,
                        inputs=bc_inputs,
                        outputs=bc_outputs,
                        allow_cpu=False,
                    )
                )

    # Wire per-state Reduce -> OptimizerStep units.
    for state in captured.state_specs:
        if state.param_bytes == 0:
            continue
        grad_inputs = state_grad_vals[state.id]
        if not grad_inputs:
            continue
        red_uid = len(units)
        for vid in grad_inputs:
            values[vid].consumers.append(red_uid)
        red_out = len(values)
        values.append(
            ValueSpec(
                id=red_out,
                kind="Transient",
                nbytes=0,
                p99_nbytes=0,
                reducible=False,
                producer=red_uid,
                consumers=[],
                state_id=state.id,
            )
        )
        units.append(
            ExecUnit(
                id=red_uid,
                archetype_id=reduce_arch_id,
                kind="Reduce",
                mesh=MeshSpec(),
                microbatch=0,
                layer_id=state.id,
                loop_iter=0,
                state_id=state.id,
                paired_forward=None,
                inputs=grad_inputs,
                outputs=[red_out],
                allow_cpu=False,
            )
        )

        opt_uid = len(units)
        values[red_out].consumers.append(opt_uid)
        units.append(
            ExecUnit(
                id=opt_uid,
                archetype_id=opt_arch_id,
                kind="OptimizerStep",
                mesh=MeshSpec(),
                microbatch=0,
                layer_id=state.id,
                loop_iter=0,
                state_id=state.id,
                paired_forward=None,
                inputs=[red_out],
                outputs=[],
                allow_cpu=True,
            )
        )

    return TaskGraph(
        units=units,
        values=values,
        states=captured.state_specs,
        profiles=profiles,
        num_microbatches=num_microbatches,
        num_layers=num_steps,
        replica_factor=replica_factor,
    )
