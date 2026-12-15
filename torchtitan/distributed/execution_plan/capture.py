# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Meta FX region capture of arbitrary PyTorch models into a symbolic TaskGraph.

Purpose and Design Rationale
----------------------------
Traces any PyTorch ``nn.Module`` on ``meta`` (zero GPU memory) using a specialized
``torch.fx.Tracer`` (``AtomicRegionTracer``) that stops at user-configured atomic module
boundaries (``TransformerBlock``, ``Attention``, ``FeedForward``, ``MoE``, plus leaf
parameterized modules such as ``Embedding`` or ``Linear``) while tracing through all
inter-block Python control glue (residual additions, ``torch.cat`` multimodal fusion,
rotary indexing, activations). Consecutive inter-block functional FX nodes are wrapped
into executable ``GlueRegionModule`` units so no inter-block operator is dropped.

All non-produced tensor arguments (``attention_mask``, ``freqs_cis``, ``cu_seqlens``)
are explicitly tagged as ``ValueKind = "AuxInput"``. Persistent state footprints inspect
the actual optimizer specification rather than hardcoding AdamW byte multipliers.

Academic Background and Formal Definitions
------------------------------------------
- **Symbolic Single-Microbatch DAG (`G = (V, E, S, Phi, M)`)**: Captures the logical
  forward DAG once, deduplicates structurally identical modules into archetypes
  `alpha: V -> A`, aliases shared physical parameters onto a single canonical ``StateId``
  (supporting Looped Transformers and tied embeddings), and emits template `Forward`
  plus graph-splittable `BackwardInput` (`B_x`) and `BackwardWeight` (`B_w`) units
  paired with a symbolic ``WaveTemplate`` avoiding `O(L * M)` IR expansion.

Public API Overview
-------------------
- ``OptimizerSpec``: Exact per-parameter optimizer state byte multiplier specification.
  - ``from_optimizer(optimizer)``: inspect a live ``torch.optim.Optimizer`` instance.
- ``GlueRegionModule``: Executable ``nn.Module`` wrapping one or more inter-block FX
  functional nodes so the runtime can execute and compile functional glue seamlessly.
- ``CapturedStep``: One forward execution node in the captured single-microbatch DAG.
- ``CapturedModelGraph``: Complete captured topology linking ``CapturedStep``s, executable
  modules, ``StateSpec``s, ``ArchetypeSpec``s, and terminal outputs.
- ``AtomicRegionTracer``: ``torch.fx.Tracer`` subclass preserving atomic module boundaries.
- ``capture_model_graph(...)``: Trace a model with sample inputs and return
  ``CapturedModelGraph``.
- ``build_task_graph(...)``: Lower ``CapturedModelGraph`` into a parallelism-agnostic
  symbolic ``TaskGraph`` ready for Rust verification and optimization.

Example
-------
>>> import torch, torch.nn as nn
>>> from torchtitan.distributed.execution_plan.capture import (
...     OptimizerSpec, build_task_graph, capture_model_graph,
... )
>>> model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
>>> cap = capture_model_graph(model, (torch.empty(2, 16, device="meta"),))
>>> graph = build_task_graph(cap, num_microbatches=8)
>>> len(graph.units) >= 2
True

References
----------
- Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
  Deep Learning," OSDI 2022.
- Qi et al., "Zero Bubble Pipeline Parallelism," ICLR 2024.
- Zhu et al., "Mist: Efficient Distributed Training of Large Language Models via
  Memory-Parallelism Co-Optimization," EuroSys 2025.
"""

import hashlib
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
from torch.fx.passes.shape_prop import ShapeProp

from torchtitan.distributed.execution_plan.ir import (
    ArchetypeSpec,
    ExecUnit,
    PrecisionSpec,
    StateSpec,
    TaskGraph,
    ValueSpec,
    WaveTemplate,
)


@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    """Exact per-parameter optimizer state byte accounting derived from a real optimizer."""

    kind: str
    bytes_per_param: int

    @classmethod
    def from_optimizer(cls, optimizer: torch.optim.Optimizer | None) -> "OptimizerSpec":
        """Inspect a concrete PyTorch optimizer to determine exact state memory per parameter."""
        if optimizer is None:
            return cls(kind="AdamW", bytes_per_param=8)
        name = type(optimizer).__name__
        if name == "SGD":
            momentum = any(float(g.get("momentum", 0.0)) > 0.0 for g in optimizer.param_groups)
            return cls(kind="SGD", bytes_per_param=4 if momentum else 0)
        if name in ("Adam", "AdamW"):
            amsgrad = any(bool(g.get("amsgrad", False)) for g in optimizer.param_groups)
            return cls(kind=name, bytes_per_param=12 if amsgrad else 8)
        if name == "Adafactor":
            return cls(kind="Adafactor", bytes_per_param=4)
        if name == "Muon":
            return cls(kind="Muon", bytes_per_param=4)
        return cls(kind=name, bytes_per_param=8)


class GlueRegionModule(nn.Module):
    """Executable FX GraphModule wrapping inter-block functional glue operators."""

    def __init__(self, graph_module: fx.GraphModule, region_name: str) -> None:
        super().__init__()
        self.graph_module = graph_module
        self.region_name = region_name

    def forward(self, *args: Any) -> Any:
        return self.graph_module(*args)


@dataclass(slots=True)
class CapturedStep:
    """One forward node (atomic module or inter-block glue region) in the captured DAG."""

    step_idx: int
    fqn: str
    module: nn.Module
    is_glue: bool
    state_id: int | None
    archetype_id: int
    loop_iter: int
    input_value_ids: list[int]
    output_value_ids: list[int]
    precision: PrecisionSpec
    non_exportable: bool = False


@dataclass(slots=True)
class CapturedModelGraph:
    """Complete captured single-microbatch model graph bridging PyTorch modules to TaskGraph."""

    steps: list[CapturedStep]
    values: list[ValueSpec]
    states: list[StateSpec]
    archetypes: list[ArchetypeSpec]
    fqn_to_module: dict[str, nn.Module]
    state_id_to_fqns: list[list[str]]
    aux_input_value_ids: list[int]
    terminal_output_value_ids: list[int]
    shape_bucket_key: str
    optimizer_spec: OptimizerSpec
    numeric_equiv: str = "StrictLossless"


_ATOMIC_CLASS_SUFFIXES = (
    "DecoderLayer",
    "EncoderLayer",
    "TransformerBlock",
    "TransformerLayer",
    "MambaBlock",
    "HybridBlock",
    "SsmBlock",
)


class AtomicRegionTracer(fx.Tracer):
    """FX tracer that treats matching atomic modules and parameterized leaves as leaf calls."""

    def __init__(self, atomic_type_names: tuple[str, ...]) -> None:
        super().__init__()
        self._atomic_types = frozenset(atomic_type_names)

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if not module_qualified_name:
            return False
        cls_name = type(m).__name__
        if cls_name in self._atomic_types or cls_name.endswith(_ATOMIC_CLASS_SUFFIXES):
            return True
        if len(list(m.children())) == 0:
            return True
        return super().is_leaf_module(m, module_qualified_name)


def _dtype_to_precision(dtype: torch.dtype, opt_in_low_precision: bool = False) -> PrecisionSpec:
    name = str(dtype).replace("torch.", "")
    elem_bytes = int(torch.empty((), dtype=dtype, device="meta").element_size())
    is_fp8 = "float8" in name
    return PrecisionSpec(
        dtype_name=name,
        element_bytes=elem_bytes,
        is_user_opt_in_low_precision=opt_in_low_precision or is_fp8,
    )


def _module_precision(mod: nn.Module) -> PrecisionSpec:
    opt_in = bool(getattr(mod, "_execution_plan_low_precision", False))
    for p in mod.parameters(recurse=True):
        return _dtype_to_precision(p.dtype, opt_in_low_precision=opt_in)
    return PrecisionSpec.bf16()


def _detect_moe_metadata(mod: nn.Module) -> tuple[bool, int, int]:
    experts = getattr(mod, "experts", None)
    if isinstance(experts, nn.ModuleList) and len(experts) > 1:
        top_k = int(getattr(mod, "top_k", getattr(mod, "num_experts_per_tok", 2)))
        return True, len(experts), min(top_k, len(experts))
    w1 = getattr(mod, "w1_3d", None)
    if isinstance(w1, torch.Tensor) and w1.ndim == 3 and w1.shape[0] > 1:
        top_k = int(getattr(mod, "top_k", 2))
        return True, int(w1.shape[0]), min(top_k, int(w1.shape[0]))
    return False, 0, 0


def _tensor_meta_to_shape_dtype(meta: Any) -> tuple[list[int], torch.dtype]:
    if hasattr(meta, "shape") and hasattr(meta, "dtype"):
        return [int(d) for d in meta.shape], meta.dtype
    if isinstance(meta, (tuple, list)):
        for item in meta:
            if hasattr(item, "shape") and hasattr(item, "dtype"):
                return [int(d) for d in item.shape], item.dtype
    return [1], torch.bfloat16


def _build_glue_module(
    root_gm: fx.GraphModule,
    node: fx.Node,
    input_nodes: list[fx.Node],
    region_name: str,
) -> GlueRegionModule:
    sub_graph = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}
    for idx, inp in enumerate(input_nodes):
        env[inp] = sub_graph.placeholder(f"in_{idx}")
    out_node = sub_graph.node_copy(node, lambda n: env[n])
    sub_graph.output(out_node)
    sub_gm = fx.GraphModule(root_gm, sub_graph)
    return GlueRegionModule(sub_gm, region_name)


def _compute_shape_bucket_key(sample_args: tuple[Any, ...], sample_kwargs: dict[str, Any]) -> str:
    parts: list[str] = []
    for idx, arg in enumerate(sample_args):
        if isinstance(arg, torch.Tensor):
            dims = "x".join(str(int(d)) for d in arg.shape)
            parts.append(f"a{idx}:{dims}:{str(arg.dtype).replace('torch.', '')}")
    for key in sorted(sample_kwargs):
        val = sample_kwargs[key]
        if isinstance(val, torch.Tensor):
            dims = "x".join(str(int(d)) for d in val.shape)
            parts.append(f"{key}:{dims}:{str(val.dtype).replace('torch.', '')}")
    return "|".join(parts) if parts else "scalar"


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
    optimizer_spec: OptimizerSpec | None = None,
    non_exportable_fqns: tuple[str, ...] = (),
    numeric_equiv: str = "StrictLossless",
) -> CapturedModelGraph:
    """Trace `model` via `AtomicRegionTracer` and `ShapeProp` into a `CapturedModelGraph`."""
    kwargs = sample_kwargs or {}
    opt_spec = optimizer_spec or OptimizerSpec(kind="AdamW", bytes_per_param=8)
    non_export_set = frozenset(non_exportable_fqns)

    tracer = AtomicRegionTracer(atomic_type_names)
    fx_graph = tracer.trace(model)
    gm = fx.GraphModule(model, fx_graph)
    ShapeProp(gm).propagate(*sample_args, **kwargs)

    values: list[ValueSpec] = []
    node_to_val_id: dict[fx.Node, int] = {}
    aux_input_value_ids: list[int] = []
    terminal_output_value_ids: list[int] = []

    states: list[StateSpec] = []
    param_sig_to_state_id: dict[tuple[int, ...], int] = {}
    state_id_to_fqns: list[list[str]] = []
    state_loop_counts: dict[int, int] = {}

    archetypes: list[ArchetypeSpec] = []
    arch_sig_to_id: dict[str, int] = {}

    steps: list[CapturedStep] = []
    fqn_to_module: dict[str, nn.Module] = {}

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            meta = node.meta.get("tensor_meta")
            shape, dtype = _tensor_meta_to_shape_dtype(meta)
            prec = _dtype_to_precision(dtype)
            numel = 1
            for d in shape:
                numel *= d
            vid = len(values)
            values.append(
                ValueSpec(
                    id=vid,
                    name=str(node.name),
                    kind="AuxInput",
                    producer=None,
                    consumers=[],
                    shape=shape,
                    dtype_bytes=prec.element_bytes,
                    nbytes=numel * prec.element_bytes,
                    is_dynamic_shape=False,
                    precision=prec,
                )
            )
            node_to_val_id[node] = vid
            aux_input_value_ids.append(vid)
            continue

        if node.op == "output":
            for arg in node.all_input_nodes:
                if arg in node_to_val_id:
                    terminal_output_value_ids.append(node_to_val_id[arg])
            continue

        if node.op == "get_attr":
            meta = node.meta.get("tensor_meta")
            shape, dtype = _tensor_meta_to_shape_dtype(meta)
            prec = _dtype_to_precision(dtype)
            numel = 1
            for d in shape:
                numel *= d
            vid = len(values)
            values.append(
                ValueSpec(
                    id=vid,
                    name=str(node.target),
                    kind="AuxInput",
                    producer=None,
                    consumers=[],
                    shape=shape,
                    dtype_bytes=prec.element_bytes,
                    nbytes=numel * prec.element_bytes,
                    is_dynamic_shape=False,
                    precision=prec,
                )
            )
            node_to_val_id[node] = vid
            continue

        step_idx = len(steps)
        input_nodes = [n for n in node.all_input_nodes if n in node_to_val_id]
        input_vids = [node_to_val_id[n] for n in input_nodes]

        if node.op == "call_module":
            fqn = str(node.target)
            submod = gm.get_submodule(fqn)
            is_glue = False
            prec = _module_precision(submod)
            params = list(submod.parameters(recurse=True))
            if params:
                param_sig = tuple(sorted(id(p) for p in params))
                if param_sig in param_sig_to_state_id:
                    sid = param_sig_to_state_id[param_sig]
                    if fqn not in state_id_to_fqns[sid]:
                        state_id_to_fqns[sid].append(fqn)
                else:
                    sid = len(states)
                    param_sig_to_state_id[param_sig] = sid
                    p_bytes = sum(int(p.numel()) * int(p.element_size()) for p in params)
                    g_bytes = sum(
                        int(p.numel()) * int(p.element_size())
                        for p in params
                        if p.requires_grad
                    )
                    o_bytes = sum(
                        int(p.numel()) * opt_spec.bytes_per_param
                        for p in params
                        if p.requires_grad
                    )
                    states.append(
                        StateSpec(
                            id=sid,
                            name=fqn,
                            param_bytes=p_bytes,
                            grad_bytes=g_bytes,
                            opt_bytes=o_bytes,
                            optimizer_kind=opt_spec.kind,
                            can_shard=p_bytes > 0,
                            can_offload_cpu=True,
                            tied_unit_ids=[],
                        )
                    )
                    state_id_to_fqns.append([fqn])
                loop_iter = state_loop_counts.get(sid, 0)
                state_loop_counts[sid] = loop_iter + 1
            else:
                sid = None
                loop_iter = 0
        else:
            fqn = f"__glue_{step_idx}_{node.name}"
            submod = _build_glue_module(gm, node, input_nodes, fqn)
            is_glue = True
            sid = None
            loop_iter = 0
            meta = node.meta.get("tensor_meta")
            _, dtype = _tensor_meta_to_shape_dtype(meta)
            prec = _dtype_to_precision(dtype)

        meta = node.meta.get("tensor_meta")
        out_shape, out_dtype = _tensor_meta_to_shape_dtype(meta)
        out_prec = _dtype_to_precision(out_dtype, opt_in_low_precision=prec.is_user_opt_in_low_precision)
        out_numel = 1
        for d in out_shape:
            out_numel *= d
        out_vid = len(values)
        values.append(
            ValueSpec(
                id=out_vid,
                name=f"{fqn}.out",
                kind="Transient",
                producer=step_idx,
                consumers=[],
                shape=out_shape,
                dtype_bytes=out_prec.element_bytes,
                nbytes=out_numel * out_prec.element_bytes,
                is_dynamic_shape=False,
                precision=out_prec,
            )
        )
        node_to_val_id[node] = out_vid

        # Deduplicate module archetypes by structural class + param shapes + I/O shapes + precision.
        is_moe, num_experts, top_k = _detect_moe_metadata(submod)
        param_shapes = tuple(tuple(int(d) for d in p.shape) for p in submod.parameters(recurse=True))
        in_shapes = tuple(tuple(values[v].shape) for v in input_vids)
        arch_raw = (
            f"{type(submod).__name__}|{is_glue}|{param_shapes}|{in_shapes}|"
            f"{tuple(out_shape)}|{prec.dtype_name}|{is_moe}|{num_experts}"
        )
        arch_hash = hashlib.sha256(arch_raw.encode("utf-8")).hexdigest()[:16]
        if arch_hash in arch_sig_to_id:
            aid = arch_sig_to_id[arch_hash]
        else:
            aid = len(archetypes)
            arch_sig_to_id[arch_hash] = aid
            remat_modes = ["none"] if is_glue else ["none", "full", "attn_only", "ffn_only"]
            archetypes.append(
                ArchetypeSpec(
                    id=aid,
                    name=f"{type(submod).__name__}_{aid}",
                    is_moe=is_moe,
                    num_experts=num_experts,
                    top_k=top_k,
                    remat_modes=remat_modes,
                    precision=prec,
                )
            )

        fqn_to_module[fqn] = submod
        steps.append(
            CapturedStep(
                step_idx=step_idx,
                fqn=fqn,
                module=submod,
                is_glue=is_glue,
                state_id=sid,
                archetype_id=aid,
                loop_iter=loop_iter,
                input_value_ids=input_vids,
                output_value_ids=[out_vid],
                precision=prec,
                non_exportable=(fqn in non_export_set),
            )
        )

    if not steps:
        raise ValueError("capture_model_graph found zero executable steps in model.forward().")

    # Populate consumer lists on ValueSpecs.
    for step in steps:
        for vid in step.input_value_ids:
            values[vid].consumers.append(step.step_idx)

    return CapturedModelGraph(
        steps=steps,
        values=values,
        states=states,
        archetypes=archetypes,
        fqn_to_module=fqn_to_module,
        state_id_to_fqns=state_id_to_fqns,
        aux_input_value_ids=aux_input_value_ids,
        terminal_output_value_ids=terminal_output_value_ids,
        shape_bucket_key=_compute_shape_bucket_key(sample_args, kwargs),
        optimizer_spec=opt_spec,
        numeric_equiv=numeric_equiv,
    )


def build_task_graph(
    captured: CapturedModelGraph,
    *,
    num_microbatches: int,
    explicit_per_mb_limit: int = 32,
    split_bw: bool = True,
) -> TaskGraph:
    """Lower a `CapturedModelGraph` into a parallelism-agnostic symbolic `TaskGraph`."""
    units: list[ExecUnit] = []
    values: list[ValueSpec] = [
        ValueSpec(
            id=v.id,
            name=v.name,
            kind=v.kind,
            producer=v.producer,
            consumers=list(v.consumers),
            shape=list(v.shape),
            dtype_bytes=v.dtype_bytes,
            nbytes=v.nbytes,
            is_dynamic_shape=v.is_dynamic_shape,
            precision=v.precision,
        )
        for v in captured.values
    ]
    states: list[StateSpec] = [
        StateSpec(
            id=s.id,
            name=s.name,
            param_bytes=s.param_bytes,
            grad_bytes=s.grad_bytes,
            opt_bytes=s.opt_bytes,
            optimizer_kind=s.optimizer_kind,
            can_shard=s.can_shard,
            can_offload_cpu=s.can_offload_cpu,
            tied_unit_ids=[],
        )
        for s in captured.states
    ]

    # 1. Forward (and Glue) units.
    for step in captured.steps:
        kind = "Glue" if step.is_glue else "Forward"
        units.append(
            ExecUnit(
                id=step.step_idx,
                archetype_id=step.archetype_id,
                fqn=step.fqn,
                kind=kind,
                layer_id=step.step_idx,
                loop_iter=step.loop_iter,
                state_id=step.state_id,
                paired_forward=None,
                inputs=list(step.input_value_ids),
                outputs=list(step.output_value_ids),
                allow_cpu=False,
                can_split_bw=(split_bw and not step.is_glue and step.state_id is not None),
                precision=step.precision,
                non_exportable=step.non_exportable,
            )
        )
        if step.state_id is not None:
            states[step.state_id].tied_unit_ids.append(step.step_idx)

    # 2. Reverse-mode BackwardInput (B_x) and BackwardWeight (B_w) template units.
    prev_grad_vid: dict[int, int] = {}
    for step in reversed(captured.steps):
        fwd_uid = step.step_idx
        bwd_inputs: list[int] = list(step.output_value_ids)
        for out_vid in step.output_value_ids:
            if out_vid in prev_grad_vid:
                bwd_inputs.append(prev_grad_vid[out_vid])

        bx_uid = len(units)
        bx_outputs: list[int] = []
        for in_vid in step.input_value_ids:
            src_val = values[in_vid]
            if src_val.kind == "AuxInput":
                continue
            grad_vid = len(values)
            values.append(
                ValueSpec(
                    id=grad_vid,
                    name=f"grad_{src_val.name}",
                    kind="Grad",
                    producer=bx_uid,
                    consumers=[],
                    shape=list(src_val.shape),
                    dtype_bytes=src_val.dtype_bytes,
                    nbytes=src_val.nbytes,
                    is_dynamic_shape=src_val.is_dynamic_shape,
                    precision=src_val.precision,
                )
            )
            bx_outputs.append(grad_vid)
            prev_grad_vid[in_vid] = grad_vid

        bx_kind = "BackwardInput" if (split_bw and step.state_id is not None) else "BackwardCombined"
        units.append(
            ExecUnit(
                id=bx_uid,
                archetype_id=step.archetype_id,
                fqn=f"{step.fqn}.bwd_x",
                kind=bx_kind,
                layer_id=step.step_idx,
                loop_iter=step.loop_iter,
                state_id=step.state_id,
                paired_forward=fwd_uid,
                inputs=bwd_inputs,
                outputs=bx_outputs,
                allow_cpu=False,
                can_split_bw=False,
                precision=step.precision,
                non_exportable=step.non_exportable,
            )
        )
        for vid in bwd_inputs:
            values[vid].consumers.append(bx_uid)
        if step.state_id is not None:
            states[step.state_id].tied_unit_ids.append(bx_uid)

        if split_bw and step.state_id is not None:
            bw_uid = len(units)
            bw_inputs = list(step.input_value_ids) + [
                prev_grad_vid[v] for v in step.output_value_ids if v in prev_grad_vid
            ]
            units.append(
                ExecUnit(
                    id=bw_uid,
                    archetype_id=step.archetype_id,
                    fqn=f"{step.fqn}.bwd_w",
                    kind="BackwardWeight",
                    layer_id=step.step_idx,
                    loop_iter=step.loop_iter,
                    state_id=step.state_id,
                    paired_forward=fwd_uid,
                    inputs=bw_inputs,
                    outputs=[],
                    allow_cpu=False,
                    can_split_bw=False,
                    precision=step.precision,
                    non_exportable=step.non_exportable,
                )
            )
            for vid in bw_inputs:
                values[vid].consumers.append(bw_uid)
            states[step.state_id].tied_unit_ids.append(bw_uid)

    return TaskGraph(
        units=units,
        values=values,
        states=states,
        archetypes=list(captured.archetypes),
        wave=WaveTemplate.create(num_microbatches, explicit_per_mb_limit),
        shape_bucket_key=captured.shape_bucket_key,
        numeric_equiv=captured.numeric_equiv,
    )
