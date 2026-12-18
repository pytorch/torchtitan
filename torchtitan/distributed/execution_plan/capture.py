# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-GPU Meta/FakeTensor region capture of arbitrary PyTorch and HuggingFace models.

Purpose and Design Rationale
----------------------------
Captures any PyTorch or HuggingFace ``nn.Module`` into a parallelism-agnostic symbolic
``TaskGraph`` with zero GPU memory allocation:

1. **Static FX Region Capture (``AtomicRegionTracer``)**: Traces standard FX-traceable
   PyTorch and TorchTitan models on ``meta`` while treating configured atomic modules and
   parameterized leaves as leaf calls and packing inter-block functional operators into
   executable ``GlueRegionModule`` units.
2. **Dispatch-Level Atomic Region Capture (``AtomicDispatchTracer``)**: Traces dynamic or
   decorator-wrapped models (including HuggingFace Transformers v5 ``ForCausalLM`` models
   such as Qwen3, Llama-3, Qwen3-MoE, Mixtral, DeepSeek-V4 with mHC Hyper-Connections, and
   Jamba) under ``FakeTensorMode`` with zero GPU/CPU parameter allocation. Records every
   atomic module call with exact ``StepCallAdapter`` argument/keyword reconstruction,
   coalesces inter-block ATen glue into minimal ``GlueRegionModule``s, eliminates dead code,
   and derives exact differentiability directly from ``FakeTensor`` autograd metadata.

All non-produced user tensor arguments are tagged as ``ValueKind = "AuxInput"``. Persistent
state footprints inspect the concrete ``OptimizerSpec`` rather than hardcoding multipliers.

Academic Background and Formal Definitions
------------------------------------------
- **Symbolic Single-Microbatch DAG (`G = (V, E, S, Phi, M)`)**: Captures the logical
  forward DAG once, deduplicates structurally identical modules into archetypes
  `alpha: V -> A`, aliases shared physical parameters onto a single canonical ``StateId``
  (supporting Looped Transformers and tied embeddings), and emits template ``Forward`` plus
  graph-splittable ``BackwardInput`` (`B_x`) and ``BackwardWeight`` (`B_w`) units paired
  with a symbolic ``WaveTemplate`` avoiding `O(L * M)` IR expansion.

Public API Overview
-------------------
- ``OptimizerSpec``: Exact per-parameter optimizer state byte multiplier specification.
  - ``from_optimizer(optimizer)``: inspect a live ``torch.optim.Optimizer`` instance.
- ``StepCallAdapter``: Reconstructs positional and keyword arguments for multi-input atomic
  modules (e.g., ``attention_mask``, ``position_embeddings=(cos, sin)``, ``use_cache=False``).
- ``GlueRegionModule``: Executable FX ``GraphModule`` wrapping coalesced inter-block glue.
- ``CapturedStep``: One forward execution node in the captured single-microbatch DAG.
- ``CapturedModelGraph``: Complete captured topology linking ``CapturedStep``s, executable
  modules, ``StateSpec``s, ``ArchetypeSpec``s, and terminal outputs.
- ``AtomicRegionTracer``: ``torch.fx.Tracer`` subclass preserving atomic module boundaries.
- ``capture_model_graph(...)``: Capture a PyTorch or HuggingFace model into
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
import inspect
import operator
from collections.abc import Iterator, MutableMapping
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.fx as fx
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.passes.shape_prop import ShapeProp
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map

from torchtitan.distributed.execution_plan.annotations import (
    ComponentMatcherRegistry,
    ComponentSpec,
    build_default_component_registry,
    get_component_spec,
)
from torchtitan.distributed.execution_plan.capture_adapters import (
    GlueRegionModule,
    OptimizerSpec,
    StepCallAdapter,
    _ArgSlot,
    _SideChannelMapping,
)
from torchtitan.distributed.execution_plan.ir import (
    ArchetypeSpec,
    ExecUnit,
    PrecisionSpec,
    StateSpec,
    TaskGraph,
    ValueSpec,
    WaveTemplate,
)
from torchtitan.distributed.execution_plan.meta_init import has_meta_tensors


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
    call_adapter: StepCallAdapter | None = None
    needs_backward: bool = True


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
    differentiable_value_ids: set[int] = field(default_factory=set)
    state_tied_param_links: dict[int, list[tuple[str, str, str]]] = field(
        default_factory=dict
    )


def _collect_state_tied_param_links(
    state_id_to_fqns: list[list[str]],
    fqn_to_module: dict[str, nn.Module],
) -> dict[int, list[tuple[str, str, str]]]:
    """Record `(other_fqn, other_param_name, canon_param_name)` for shared parameters.

    Captured once on the pristine model before any `to_empty()` / `dematerialize_to_meta_()`
    during streaming activation capture or plan materialization can replace `nn.Parameter`
    objects and break `id(param)` identity across weight-tied modules (e.g., `embed_tokens`
    and `lm_head`).
    """
    links: dict[int, list[tuple[str, str, str]]] = {}
    for sid, fqns in enumerate(state_id_to_fqns):
        if len(fqns) <= 1:
            continue
        canon_mod = fqn_to_module[fqns[0]]
        canon_by_id: dict[int, str] = {
            id(p): pname for pname, p in canon_mod.named_parameters(recurse=True)
        }
        state_links: list[tuple[str, str, str]] = []
        for other_fqn in fqns[1:]:
            other_mod = fqn_to_module[other_fqn]
            for pname, p in other_mod.named_parameters(recurse=True):
                canon_name = canon_by_id.get(id(p))
                if canon_name is not None:
                    state_links.append((other_fqn, pname, canon_name))
        if state_links:
            links[sid] = state_links
    return links


_ATOMIC_CLASS_SUFFIXES = (
    "DecoderLayer",
    "EncoderLayer",
    "PredictorLayer",
    "TransformerBlock",
    "TransformerLayer",
    "MambaBlock",
    "HybridBlock",
    "SsmBlock",
)
_MIXER_CHILD_NAMES = frozenset(
    {"self_attn", "linear_attn", "attn", "attention", "mixer", "temporal_mixer", "mamba"}
)
_FFN_CHILD_NAMES = frozenset(
    {"mlp", "feed_forward", "ffn", "moe", "block_sparse_moe", "sparse_moe"}
)


def _is_structural_layer_block(module: nn.Module) -> bool:
    """Detect any Transformer/Hybrid/MoE layer structurally (mixer + FFN/MoE children)."""
    child_names = {name for name, _ in module.named_children()}
    return bool(child_names & _MIXER_CHILD_NAMES) and bool(child_names & _FFN_CHILD_NAMES)


def _has_annotated_atomic_descendant(module: nn.Module) -> bool:
    for sub in module.modules():
        if sub is module:
            continue
        spec = get_component_spec(sub)
        if spec is not None and spec.atomic_boundary:
            return True
    return False


def _is_atomic_boundary(
    module: nn.Module,
    atomic_types: frozenset[str],
    no_split_types: frozenset[str],
) -> bool:
    spec = get_component_spec(module)
    if spec is not None and spec.atomic_boundary:
        return True
    if _has_annotated_atomic_descendant(module):
        # Descend into enclosing containers whenever inner sub-components declare
        # fine-grained `atomic_boundary=True` scheduling nodes.
        return False
    cls_name = type(module).__name__
    if (
        cls_name in atomic_types
        or cls_name in no_split_types
        or cls_name.endswith(_ATOMIC_CLASS_SUFFIXES)
        or _is_structural_layer_block(module)
    ):
        return True
    if len(list(module.children())) == 0:
        return True
    if len(list(module.parameters(recurse=False))) > 0:
        return True
    return False


class AtomicRegionTracer(fx.Tracer):
    """FX tracer that treats matching atomic modules and parameterized leaves as leaf calls."""

    def __init__(self, atomic_type_names: tuple[str, ...]) -> None:
        super().__init__()
        self._atomic_types = frozenset(atomic_type_names)

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if not module_qualified_name:
            return False
        if _is_atomic_boundary(m, self._atomic_types, frozenset()):
            return True
        return super().is_leaf_module(m, module_qualified_name)


@dataclass(slots=True)
class _TracedTensorInfo:
    shape: list[int]
    dtype: torch.dtype
    requires_grad: bool


class _AtomicDispatchTracer(TorchDispatchMode):
    """Records inter-block ATen ops into an FX Graph while pausing inside atomic modules."""

    def __init__(self, dev_node: fx.Node) -> None:
        super().__init__()
        self.depth = 0
        self.graph = dev_node.graph
        self.dev_node = dev_node
        self.tensor_to_node: dict[int, fx.Node] = {}
        self.param_id_to_fqn: dict[int, str] = {}
        self._attr_nodes: dict[str, fx.Node] = {}
        self.node_tensor_info: dict[fx.Node, list[_TracedTensorInfo]] = {}
        self.keepalive: list[torch.Tensor] = []

    def register_tensor(self, tensor: torch.Tensor, node: fx.Node) -> None:
        self.keepalive.append(tensor)
        self.tensor_to_node[id(tensor)] = node
        self.node_tensor_info.setdefault(node, []).append(
            _TracedTensorInfo(
                shape=[int(d) for d in tensor.shape],
                dtype=tensor.dtype,
                requires_grad=bool(tensor.requires_grad),
            )
        )

    def map_arg(self, obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            tid = id(obj)
            if tid in self.tensor_to_node:
                return self.tensor_to_node[tid]
            attr_fqn = self.param_id_to_fqn.get(tid)
            if attr_fqn is not None:
                node = self._attr_nodes.get(attr_fqn)
                if node is None:
                    node = self.graph.get_attr(attr_fqn)
                    self._attr_nodes[attr_fqn] = node
                return node
        return obj

    def _replace_bool_indices(self, indices: Any) -> tuple[Any, bool]:
        """Replace bool-mask tensors in `aten.index*` with concrete 1-element int64 indices."""
        if not isinstance(indices, (list, tuple)):
            return indices, False
        changed = False
        new_indices: list[Any] = []
        for idx in indices:
            if isinstance(idx, torch.Tensor) and idx.dtype == torch.bool:
                changed = True
                n = min(1, int(idx.numel()))
                for _ in range(idx.ndim):
                    new_indices.append(torch.zeros((n,), dtype=torch.int64, device=idx.device))
            else:
                new_indices.append(idx)
        return (tuple(new_indices) if isinstance(indices, tuple) else new_indices), changed

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = kwargs or {}
        if self.depth > 0:
            # Inside atomic modules (whose internals are not recorded into FX), materialize
            # concrete 1-element synthetic indices for data-dependent `nonzero` / bool-mask
            # indexing so sparse-attention indexers and dynamic MoE masks trace cleanly on
            # FakeTensors without unbacked SymInt guards.
            if func is torch.ops.aten.nonzero.default and args:
                x = args[0]
                if isinstance(x, torch.Tensor):
                    n = min(1, int(x.numel()))
                    return torch.zeros((n, x.ndim), dtype=torch.int64, device=x.device)
            if func is torch.ops.aten._local_scalar_dense.default and args:
                return 0
            if func is torch.ops.aten.index.Tensor and len(args) >= 2:
                rep, changed = self._replace_bool_indices(args[1])
                if changed:
                    return func(args[0], rep, *args[2:], **kw)
            if func in (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default) and len(args) >= 3:
                rep, changed = self._replace_bool_indices(args[1])
                if changed:
                    val = args[2]
                    if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] != 1:
                        val = val[:1]
                    return func(args[0], rep, val, *args[3:], **kw)
            return func(*args, **kw)
        out = func(*args, **kw)
        fx_args = tree_map(self.map_arg, args)
        fx_kwargs = tree_map(self.map_arg, kw)
        if "device" in fx_kwargs and fx_kwargs["device"] is not None:
            fx_kwargs = dict(fx_kwargs)
            fx_kwargs["device"] = self.dev_node
        node = self.graph.call_function(func, args=fx_args, kwargs=fx_kwargs)
        tensors = [t for t in tree_flatten(out)[0] if isinstance(t, torch.Tensor)]
        if len(tensors) == 1:
            self.register_tensor(tensors[0], node)
        elif len(tensors) > 1:
            for idx, t in enumerate(tensors):
                gi = self.graph.call_function(operator.getitem, args=(node, idx))
                self.register_tensor(t, gi)
        return out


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


def _extract_moe_top_k(mod: nn.Module, cand: nn.Module, default: int = 2) -> int:
    """Resolve `top_k` across TorchTitan and HuggingFace Transformers v5 MoE conventions."""
    holders = [
        cand,
        getattr(cand, "gate", None),
        getattr(cand, "router", None),
        getattr(cand, "config", None),
        mod,
        getattr(mod, "config", None),
    ]
    for obj in holders:
        if obj is None:
            continue
        for attr in (
            "top_k",
            "top_k_experts",
            "num_experts_per_tok",
            "num_experts_per_token",
            "topk",
        ):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    return default


def _detect_moe_metadata(
    mod: nn.Module,
    *,
    base_fqn: str = "",
    root_model: nn.Module | None = None,
    component_registry: ComponentMatcherRegistry | None = None,
) -> tuple[bool, int, int]:
    """Detect MoE modules via Open-Closed ``ComponentMatcherRegistry`` (annotations + structure)."""
    reg = component_registry or build_default_component_registry()
    for rel_fqn, submod in mod.named_modules():
        full_fqn = f"{base_fqn}.{rel_fqn}".strip(".") if rel_fqn else base_fqn
        spec: ComponentSpec | None = reg.resolve(full_fqn, submod, root_model=root_model)
        if spec is None or not spec.is_moe_experts:
            continue
        if isinstance(submod, nn.ModuleList) and len(submod) > 1:
            top_k = _extract_moe_top_k(mod, submod)
            return True, len(submod), min(top_k, len(submod))
        n_exp = getattr(submod, "num_experts", None)
        if isinstance(n_exp, int) and n_exp > 1:
            top_k = _extract_moe_top_k(mod, submod)
            return True, n_exp, min(top_k, n_exp)
        exp_dim = int(spec.expert_dim) if spec.expert_dim is not None else 0
        for p in submod.parameters(recurse=False):
            if p.ndim >= exp_dim + 1 and p.ndim >= 3 and p.shape[exp_dim] > 1:
                top_k = _extract_moe_top_k(mod, submod)
                return True, int(p.shape[exp_dim]), min(top_k, int(p.shape[exp_dim]))
        for p in submod.parameters(recurse=True):
            if p.ndim >= 3 and p.shape[0] > 1:
                top_k = _extract_moe_top_k(mod, submod)
                return True, int(p.shape[0]), min(top_k, int(p.shape[0]))
        top_k = _extract_moe_top_k(mod, submod)
        return True, max(2, top_k), top_k
    return False, 0, 0


def _expert_param_bytes(
    mod: nn.Module,
    *,
    base_fqn: str = "",
    root_model: nn.Module | None = None,
    component_registry: ComponentMatcherRegistry | None = None,
) -> int:
    """Return total bytes of EP-shardable routed expert parameters inside `mod`."""
    reg = component_registry or build_default_component_registry()
    return reg.expert_param_bytes(mod, base_fqn=base_fqn, root_model=root_model)


def _tensor_meta_to_shape_dtype(meta: Any) -> tuple[list[int], torch.dtype]:
    if hasattr(meta, "shape") and hasattr(meta, "dtype"):
        return [int(d) for d in meta.shape], meta.dtype
    if isinstance(meta, (tuple, list)):
        for item in meta:
            if hasattr(item, "shape") and hasattr(item, "dtype"):
                return [int(d) for d in item.shape], item.dtype
    return [1], torch.bfloat16


def _tensor_meta_list(meta: Any) -> list[tuple[list[int], torch.dtype]]:
    """Collect `(shape, dtype)` pairs from `ShapeProp` `tensor_meta` (preserving `TensorMetadata` NamedTuples)."""
    out: list[tuple[list[int], torch.dtype]] = []

    def _visit(obj: Any) -> None:
        if hasattr(obj, "shape") and hasattr(obj, "dtype"):
            out.append(([int(d) for d in obj.shape], obj.dtype))
            return
        if isinstance(obj, (tuple, list)):
            for item in obj:
                _visit(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                _visit(item)

    _visit(meta)
    return out if out else [([1], torch.bfloat16)]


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
    return GlueRegionModule(
        sub_gm,
        region_name,
        traced_input_shapes=traced_input_shapes,
    )


def _build_coalesced_glue_module(
    root_gm: fx.GraphModule,
    run_nodes: list[fx.Node],
    input_nodes: list[fx.Node],
    output_nodes: list[fx.Node],
    dev_node: fx.Node,
    region_name: str,
    *,
    traced_input_shapes: tuple[tuple[int, ...], ...] = (),
) -> GlueRegionModule:
    """Pack a contiguous run of inter-block FX nodes into a single `GlueRegionModule`."""
    sub_graph = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}
    first_ph: fx.Node | None = None
    for idx, inp in enumerate(input_nodes):
        ph = sub_graph.placeholder(f"in_{idx}")
        env[inp] = ph
        if first_ph is None:
            first_ph = ph

    # Re-derive target device dynamically from the first tensor input inside this glue region.
    if dev_node not in env and first_ph is not None:
        env[dev_node] = sub_graph.call_function(getattr, args=(first_ph, "device"))

    def _resolve_env(orig: fx.Node) -> fx.Node:
        if orig not in env and orig.op == "get_attr":
            env[orig] = sub_graph.get_attr(str(orig.target))
        return env[orig]

    for n in run_nodes:
        if n.op == "get_attr":
            env[n] = sub_graph.get_attr(str(n.target))
        else:
            env[n] = sub_graph.node_copy(n, _resolve_env)

    if len(output_nodes) == 1:
        sub_graph.output(env[output_nodes[0]])
    else:
        sub_graph.output(tuple(env[o] for o in output_nodes))

    sub_gm = fx.GraphModule(root_gm, sub_graph)
    return GlueRegionModule(
        sub_gm,
        region_name,
        traced_input_shapes=traced_input_shapes,
    )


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


def _build_call_adapter(
    node: fx.Node,
    input_nodes: list[fx.Node],
) -> StepCallAdapter | None:
    """Create a `StepCallAdapter` if `node` uses kwargs, nested containers, or constants."""
    node_to_idx = {n: idx for idx, n in enumerate(input_nodes)}
    is_trivial = (
        not node.kwargs
        and len(node.args) == len(input_nodes)
        and all(a is inp for a, inp in zip(node.args, input_nodes, strict=True))
    )
    if is_trivial:
        return None

    def _to_template(obj: Any) -> Any:
        if isinstance(obj, fx.Node) and obj in node_to_idx:
            return _ArgSlot(node_to_idx[obj])
        return obj

    args_t = tuple(tree_map(_to_template, node.args))
    kwargs_t = dict(tree_map(_to_template, node.kwargs))
    return StepCallAdapter(args_template=args_t, kwargs_template=kwargs_t)


def _should_use_dispatch_capture(model: nn.Module, capture_mode: str) -> bool:
    if capture_mode == "dispatch":
        return True
    if capture_mode == "fx":
        return False
    if capture_mode != "auto":
        raise ValueError(
            f"Unsupported capture_mode {capture_mode!r}; expected 'auto', 'fx', or 'dispatch'."
        )
    # Deterministic selection for HuggingFace PreTrainedModel or meta-initialized architectures.
    return bool(
        hasattr(model, "_no_split_modules")
        or hasattr(model, "base_model_prefix")
        or hasattr(model, "config")
    )


def _capture_via_atomic_dispatch(
    model: nn.Module,
    sample_args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    atomic_type_names: tuple[str, ...],
    opt_spec: OptimizerSpec,
    non_export_set: frozenset[str],
    numeric_equiv: str,
) -> CapturedModelGraph:
    """Zero-GPU dispatch-level capture supporting arbitrary dynamic HuggingFace models."""
    atomic_types = frozenset(atomic_type_names)
    no_split_types = frozenset(getattr(model, "_no_split_modules", None) or ())

    atomic_modules: dict[str, nn.Module] = {}

    def _walk(mod: nn.Module, prefix: str = "") -> None:
        for cname, child in mod.named_children():
            fqn = f"{prefix}.{cname}" if prefix else cname
            if _is_atomic_boundary(child, atomic_types, no_split_types):
                atomic_modules[fqn] = child
            else:
                _walk(child, fqn)

    _walk(model)

    fx_graph = fx.Graph()
    placeholders: list[fx.Node] = []
    first_tensor_ph: fx.Node | None = None
    for idx, arg in enumerate(sample_args):
        ph = fx_graph.placeholder(f"arg_{idx}")
        placeholders.append(ph)
        if isinstance(arg, torch.Tensor) and first_tensor_ph is None:
            first_tensor_ph = ph
    if first_tensor_ph is None:
        raise ValueError("capture_model_graph requires at least one Tensor in sample_args.")

    dev_node = fx_graph.call_function(getattr, args=(first_tensor_ph, "device"))
    tracer = _AtomicDispatchTracer(dev_node)

    # Track multi-output call_module -> (parent_node, out_slot) and in-place mutated dict kwargs.
    multi_out_map: dict[fx.Node, tuple[fx.Node, int]] = {}
    node_mutated_dict_outputs: dict[fx.Node, tuple[tuple[str, Any], ...]] = {}
    call_arg_stack: list[tuple[Any, Any, dict[str, dict[Any, tuple[int, ...]]]]] = []

    def _map_and_clone_fx(obj: Any) -> Any:
        # Always allocate fresh dict/list/tuple containers (including `MutableMapping` such as
        # Gemma-4's `UserDict` `shared_kv_states`) so subsequent in-place mutations to shared
        # containers never retroactively corrupt earlier FX node kwargs.
        if isinstance(obj, MutableMapping):
            return {k: _map_and_clone_fx(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_map_and_clone_fx(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_map_and_clone_fx(v) for v in obj)
        return tracer.map_arg(obj)

    hooks: list[Any] = []
    for fqn, child in atomic_modules.items():
        def _make_pre() -> Callable[..., None]:
            def _pre(_mod: nn.Module, args: Any, kw: Any) -> None:
                if tracer.depth == 0:
                    # Snapshot mapped args/kwargs and per-key tensor IDs before execution so
                    # both new insertions and in-place overwrites in mutable mapping kwargs
                    # (e.g., Gemma-4 `shared_kv_states[layer_type]`) become explicit SSA outputs.
                    pre_snap = {
                        k: {
                            dk: tuple(
                                id(t)
                                for t in tree_flatten(dv)[0]
                                if isinstance(t, torch.Tensor)
                            )
                            for dk, dv in v.items()
                        }
                        for k, v in kw.items()
                        if isinstance(v, MutableMapping)
                    }
                    call_arg_stack.append(
                        (_map_and_clone_fx(args), _map_and_clone_fx(kw), pre_snap)
                    )
                tracer.depth += 1

            return _pre

        def _make_post(mod_fqn: str) -> Callable[..., None]:
            def _post(_mod: nn.Module, args: Any, kw: Any, out: Any) -> None:
                tracer.depth -= 1
                if tracer.depth == 0:
                    fx_args, fx_kw, pre_snap = (
                        call_arg_stack.pop()
                        if call_arg_stack
                        else (_map_and_clone_fx(args), _map_and_clone_fx(kw), {})
                    )
                    node = tracer.graph.call_module(mod_fqn, args=fx_args, kwargs=fx_kw)
                    tensors = [o for o in tree_flatten(out)[0] if isinstance(o, torch.Tensor)]
                    added_dict_outs: list[tuple[str, Any]] = []
                    for k, v in kw.items():
                        if isinstance(v, MutableMapping):
                            before_map = pre_snap.get(k, {})
                            for dk, dv in v.items():
                                val_tensors = [
                                    t
                                    for t in tree_flatten(dv)[0]
                                    if isinstance(t, torch.Tensor)
                                ]
                                cur_ids = tuple(id(t) for t in val_tensors)
                                if val_tensors and cur_ids != before_map.get(dk):
                                    added_dict_outs.append((k, dk))
                                    tensors.extend(val_tensors)
                    if added_dict_outs:
                        node_mutated_dict_outputs[node] = tuple(added_dict_outs)
                    if len(tensors) == 1:
                        tracer.register_tensor(tensors[0], node)
                    elif len(tensors) > 1:
                        for out_idx, o in enumerate(tensors):
                            tracer.register_tensor(o, node)
                            gi = tracer.graph.call_function(
                                operator.getitem, args=(node, out_idx)
                            )
                            tracer.register_tensor(o, gi)
                            multi_out_map[gi] = (node, out_idx)

            return _post

        hooks.append(child.register_forward_pre_hook(_make_pre(), with_kwargs=True))
        hooks.append(child.register_forward_hook(_make_post(fqn), with_kwargs=True))

    # Convert meta parameters/buffers temporarily into FakeTensors so 70B-700B models trace in 0B.
    # Activate PyTorch's export-mode flag strictly during FakeTensor capture so hub/Triton kernels
    # (e.g. FLA Gated DeltaNet / KDA, causal_conv1d, mamba_ssm) trace via their pure ATen reference
    # paths while retaining full native Triton/CUDA kernels during GPU probing and training.
    saved_meta_params: list[tuple[nn.Module, str, nn.Parameter]] = []
    saved_meta_buffers: list[tuple[nn.Module, str, torch.Tensor]] = []
    orig_training = model.training
    prev_export_flag = bool(getattr(torch.compiler, "_is_exporting_flag", False))

    try:
        if hasattr(torch.compiler, "_is_exporting_flag"):
            torch.compiler._is_exporting_flag = True
        with FakeTensorMode(shape_env=ShapeEnv(), allow_non_fake_inputs=True) as fm:
            fake_dev = next(
                (a.device for a in sample_args if isinstance(a, torch.Tensor)),
                torch.device("cpu"),
            )
            if has_meta_tensors(model):
                for sub in model.modules():
                    for p_name, p in list(sub._parameters.items()):
                        if p is not None and p.is_meta:
                            saved_meta_params.append((sub, p_name, p))
                            ft = torch.empty(p.shape, dtype=p.dtype, device=fake_dev)
                            sub._parameters[p_name] = nn.Parameter(
                                ft, requires_grad=p.requires_grad
                            )
                    for b_name, b in list(sub._buffers.items()):
                        if b is not None and b.is_meta:
                            saved_meta_buffers.append((sub, b_name, b))
                            sub._buffers[b_name] = torch.empty(
                                b.shape, dtype=b.dtype, device=fake_dev
                            )
            # Register every model parameter and buffer so glue ops referencing bare
            # parameters or helper-method submodules emit real `get_attr` nodes instead
            # of leaking raw FakeTensors into generated FX Python code.
            for p_fqn, p_val in model.named_parameters():
                tracer.param_id_to_fqn[id(p_val)] = p_fqn
            for b_fqn, b_val in model.named_buffers():
                tracer.param_id_to_fqn[id(b_val)] = b_fqn

            fake_args_list: list[Any] = []
            for arg, ph in zip(sample_args, placeholders, strict=True):
                if isinstance(arg, torch.Tensor):
                    ft = fm.from_tensor(arg)
                    if ft.is_floating_point():
                        ft = ft.detach().requires_grad_(True)
                    tracer.register_tensor(ft, ph)
                    fake_args_list.append(ft)
                else:
                    fake_args_list.append(arg)

            fake_kwargs = dict(kwargs)
            if hasattr(model, "config") and "use_cache" not in fake_kwargs:
                try:
                    sig = inspect.signature(model.forward)
                    accepts_use_cache = "use_cache" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    accepts_use_cache = False
                if accepts_use_cache:
                    fake_kwargs["use_cache"] = False

            with tracer, torch.enable_grad():
                out = model(*fake_args_list, **fake_kwargs)

            logits = getattr(out, "logits", None)
            if isinstance(logits, torch.Tensor) and id(logits) in tracer.tensor_to_node:
                out_nodes: list[fx.Node] = [tracer.tensor_to_node[id(logits)]]
            else:
                out_nodes = [
                    tracer.tensor_to_node[id(t)]
                    for t in tree_flatten(out)[0]
                    if isinstance(t, torch.Tensor) and id(t) in tracer.tensor_to_node
                ]
            if not out_nodes:
                raise ValueError(
                    "capture_model_graph could not locate any Tensor output from model.forward()."
                )
            fx_graph.output(out_nodes[0] if len(out_nodes) == 1 else tuple(out_nodes))
    finally:
        if hasattr(torch.compiler, "_is_exporting_flag"):
            torch.compiler._is_exporting_flag = prev_export_flag
        for h in hooks:
            h.remove()
        for sub, p_name, orig_p in saved_meta_params:
            sub._parameters[p_name] = orig_p
        for sub, b_name, orig_b in saved_meta_buffers:
            sub._buffers[b_name] = orig_b
        model.train(orig_training)

    gm = fx.GraphModule(model, fx_graph)
    gm.graph.eliminate_dead_code()
    gm.recompile()

    # Lower the DCE'd FX graph with coalesced glue regions into CapturedModelGraph.
    values: list[ValueSpec] = []
    node_to_val_id: dict[fx.Node, int] = {}
    aux_input_value_ids: list[int] = []
    terminal_output_value_ids: list[int] = []
    differentiable_value_ids: set[int] = set()

    states: list[StateSpec] = []
    param_sig_to_state_id: dict[tuple[int, ...], int] = {}
    state_id_to_fqns: list[list[str]] = []
    state_loop_counts: dict[int, int] = {}

    archetypes: list[ArchetypeSpec] = []
    arch_sig_to_id: dict[str, int] = {}

    steps: list[CapturedStep] = []
    fqn_to_module: dict[str, nn.Module] = {}

    def _add_value(
        name: str,
        kind: str,
        producer: int | None,
        info: _TracedTensorInfo,
        opt_in_lp: bool = False,
    ) -> int:
        prec = _dtype_to_precision(info.dtype, opt_in_low_precision=opt_in_lp)
        numel = 1
        for d in info.shape:
            numel *= d
        vid = len(values)
        values.append(
            ValueSpec(
                id=vid,
                name=name,
                kind=kind,
                producer=producer,
                consumers=[],
                shape=list(info.shape),
                dtype_bytes=prec.element_bytes,
                nbytes=numel * prec.element_bytes,
                is_dynamic_shape=False,
                precision=prec,
            )
        )
        if info.requires_grad:
            differentiable_value_ids.add(vid)
        return vid

    all_nodes = list(gm.graph.nodes)
    idx_n = 0
    while idx_n < len(all_nodes):
        node = all_nodes[idx_n]

        if node.op == "placeholder":
            infos = tracer.node_tensor_info.get(node)
            info = (
                infos[0]
                if infos
                else _TracedTensorInfo(shape=[1], dtype=torch.bfloat16, requires_grad=False)
            )
            vid = _add_value(str(node.name), "AuxInput", None, info)
            node_to_val_id[node] = vid
            aux_input_value_ids.append(vid)
            idx_n += 1
            continue

        if node is dev_node:
            idx_n += 1
            continue

        if node.op == "output":
            for arg in node.all_input_nodes:
                if arg in node_to_val_id:
                    terminal_output_value_ids.append(node_to_val_id[arg])
            idx_n += 1
            continue

        if node in multi_out_map:
            # Pure unpack of a multi-output call_module; already registered during call_module.
            idx_n += 1
            continue

        if node.op == "call_module":
            step_idx = len(steps)
            input_nodes = [n for n in node.all_input_nodes if n in node_to_val_id]
            input_vids = [node_to_val_id[n] for n in input_nodes]
            fqn = str(node.target)
            submod = gm.get_submodule(fqn)
            prec = _module_precision(submod)
            params = list(submod.parameters(recurse=True))
            if params:
                param_sig = tuple(sorted(id(p) for p in params))
                if param_sig in param_sig_to_state_id:
                    sid: int | None = param_sig_to_state_id[param_sig]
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
                        opt_spec.opt_bytes_for_param(p)
                        for p in params
                        if p.requires_grad
                    )
                    exp_bytes = _expert_param_bytes(submod, base_fqn=fqn, root_model=model)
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
                            expert_param_bytes=exp_bytes,
                        )
                    )
                    state_id_to_fqns.append([fqn])
                loop_iter = state_loop_counts.get(sid, 0)
                state_loop_counts[sid] = loop_iter + 1
            else:
                sid = None
                loop_iter = 0

            # Register one or multiple output ValueSpecs for this atomic module.
            out_infos = tracer.node_tensor_info.get(node) or [
                _TracedTensorInfo(shape=[1], dtype=torch.bfloat16, requires_grad=False)
            ]
            out_vids: list[int] = []
            if len(out_infos) == 1:
                ov = _add_value(
                    f"{fqn}.out",
                    "Transient",
                    step_idx,
                    out_infos[0],
                    opt_in_lp=prec.is_user_opt_in_low_precision,
                )
                node_to_val_id[node] = ov
                out_vids.append(ov)
            else:
                # Register one ValueSpec per output slot (preserving exact runtime tuple arity
                # even when DCE prunes unused side-channel outputs) and bind every getitem node.
                for out_slot, oi in enumerate(out_infos):
                    ov = _add_value(
                        f"{fqn}.out_{out_slot}",
                        "Transient",
                        step_idx,
                        oi,
                        opt_in_lp=prec.is_user_opt_in_low_precision,
                    )
                    out_vids.append(ov)
                for gi_node, (parent_n, out_slot) in multi_out_map.items():
                    if parent_n is node and out_slot < len(out_vids):
                        node_to_val_id[gi_node] = out_vids[out_slot]
                node_to_val_id[node] = out_vids[0]

            is_moe, num_experts, top_k = _detect_moe_metadata(
                submod, base_fqn=fqn, root_model=model
            )
            param_shapes = tuple(
                tuple(int(d) for d in p.shape) for p in submod.parameters(recurse=True)
            )
            in_shapes = tuple(tuple(values[v].shape) for v in input_vids)
            out_shapes = tuple(tuple(values[v].shape) for v in out_vids)
            arch_raw = (
                f"{type(submod).__name__}|False|{param_shapes}|{in_shapes}|"
                f"{out_shapes}|{prec.dtype_name}|{is_moe}|{num_experts}"
            )
            arch_hash = hashlib.sha256(arch_raw.encode("utf-8")).hexdigest()[:16]
            if arch_hash in arch_sig_to_id:
                aid = arch_sig_to_id[arch_hash]
            else:
                aid = len(archetypes)
                arch_sig_to_id[arch_hash] = aid
                archetypes.append(
                    ArchetypeSpec(
                        id=aid,
                        name=f"{type(submod).__name__}_{aid}",
                        is_moe=is_moe,
                        num_experts=num_experts,
                        top_k=top_k,
                        remat_modes=["none", "full", "attn_only", "ffn_only"],
                        precision=prec,
                    )
                )

            call_adapter = _build_call_adapter(node, input_nodes)
            mutated_dict_outs = node_mutated_dict_outputs.get(node, ())
            if mutated_dict_outs:
                call_adapter.mutated_dict_outputs = mutated_dict_outs
            needs_bwd = any(v in differentiable_value_ids for v in out_vids)
            fqn_to_module[fqn] = submod
            steps.append(
                CapturedStep(
                    step_idx=step_idx,
                    fqn=fqn,
                    module=submod,
                    is_glue=False,
                    state_id=sid,
                    archetype_id=aid,
                    loop_iter=loop_iter,
                    input_value_ids=input_vids,
                    output_value_ids=out_vids,
                    precision=prec,
                    non_exportable=(fqn in non_export_set),
                    call_adapter=call_adapter,
                    needs_backward=needs_bwd,
                )
            )
            idx_n += 1
            continue

        if node.op == "get_attr":
            idx_n += 1
            continue

        # Coalesce maximal contiguous run of inter-block functional glue nodes into 1 GlueRegion.
        run_nodes: list[fx.Node] = []
        while idx_n < len(all_nodes):
            cand = all_nodes[idx_n]
            if (
                cand.op in ("placeholder", "output", "call_module", "get_attr")
                or cand is dev_node
                or cand in multi_out_map
            ):
                break
            run_nodes.append(cand)
            idx_n += 1

        run_set = set(run_nodes)
        ext_in_nodes: list[fx.Node] = []
        seen_in: set[fx.Node] = set()
        for rn in run_nodes:
            for inp in rn.all_input_nodes:
                if inp not in run_set and inp in node_to_val_id and inp not in seen_in:
                    seen_in.add(inp)
                    ext_in_nodes.append(inp)
        # Ensure every glue region has at least one tensor input to derive target device.
        if not ext_in_nodes and placeholders:
            ext_in_nodes.append(placeholders[0])

        ext_out_nodes: list[fx.Node] = []
        for rn in run_nodes:
            if any(user not in run_set for user in rn.users):
                ext_out_nodes.append(rn)
        if not ext_out_nodes:
            continue

        step_idx = len(steps)
        fqn = f"__glue_{step_idx}"
        input_vids = [node_to_val_id[n] for n in ext_in_nodes]
        traced_in_shapes = tuple(tuple(int(d) for d in values[v].shape) for v in input_vids)
        glue_mod = _build_coalesced_glue_module(
            gm,
            run_nodes,
            ext_in_nodes,
            ext_out_nodes,
            dev_node,
            fqn,
            traced_input_shapes=traced_in_shapes,
        )
        has_diff_input = any(v in differentiable_value_ids for v in input_vids)
        out_vids = []
        for slot, on in enumerate(ext_out_nodes):
            o_infos = tracer.node_tensor_info.get(on)
            o_info = (
                o_infos[0]
                if o_infos
                else _TracedTensorInfo(shape=[1], dtype=torch.bfloat16, requires_grad=False)
            )
            # TorchDispatchMode runs below Autograd; propagate differentiability from inputs.
            if has_diff_input and o_info.dtype.is_floating_point:
                o_info = _TracedTensorInfo(
                    shape=o_info.shape,
                    dtype=o_info.dtype,
                    requires_grad=True,
                )
            ov = _add_value(f"{fqn}.out_{slot}", "Transient", step_idx, o_info)
            node_to_val_id[on] = ov
            out_vids.append(ov)

        prec = values[out_vids[0]].precision
        in_shapes = tuple(tuple(values[v].shape) for v in input_vids)
        out_shapes = tuple(tuple(values[v].shape) for v in out_vids)
        arch_raw = f"GlueRegion|True|{len(run_nodes)}|{in_shapes}|{out_shapes}|{prec.dtype_name}"
        arch_hash = hashlib.sha256(arch_raw.encode("utf-8")).hexdigest()[:16]
        if arch_hash in arch_sig_to_id:
            aid = arch_sig_to_id[arch_hash]
        else:
            aid = len(archetypes)
            arch_sig_to_id[arch_hash] = aid
            archetypes.append(
                ArchetypeSpec(
                    id=aid,
                    name=f"GlueRegionModule_{aid}",
                    is_moe=False,
                    num_experts=0,
                    top_k=0,
                    remat_modes=["none"],
                    precision=prec,
                )
            )

        needs_bwd = any(v in differentiable_value_ids for v in out_vids)
        glue_params = list(glue_mod.parameters())
        glue_state_id: int | None = None
        if glue_params:
            sig = tuple(sorted(id(p) for p in glue_params))
            if sig in param_sig_to_state_id:
                glue_state_id = param_sig_to_state_id[sig]
                if fqn not in state_id_to_fqns[glue_state_id]:
                    state_id_to_fqns[glue_state_id].append(fqn)
                state_loop_counts[glue_state_id] = state_loop_counts.get(glue_state_id, 1) + 1
            else:
                glue_state_id = len(states)
                param_sig_to_state_id[sig] = glue_state_id
                state_id_to_fqns.append([fqn])
                state_loop_counts[glue_state_id] = 1
                p_bytes = sum(int(p.numel()) * int(p.element_size()) for p in glue_params)
                g_bytes = sum(
                    int(p.numel()) * int(p.element_size())
                    for p in glue_params
                    if p.requires_grad
                )
                o_bytes = sum(
                    opt_spec.opt_bytes_for_param(p)
                    for p in glue_params
                    if p.requires_grad
                )
                states.append(
                    StateSpec(
                        id=glue_state_id,
                        name=fqn,
                        param_bytes=p_bytes,
                        grad_bytes=g_bytes,
                        opt_bytes=o_bytes,
                        optimizer_kind=opt_spec.kind,
                        can_shard=p_bytes >= 1024 * 1024,
                        can_offload_cpu=False,
                        tied_unit_ids=[],
                        expert_param_bytes=0,
                    )
                )
        fqn_to_module[fqn] = glue_mod
        steps.append(
            CapturedStep(
                step_idx=step_idx,
                fqn=fqn,
                module=glue_mod,
                is_glue=True,
                state_id=glue_state_id,
                archetype_id=aid,
                loop_iter=0,
                input_value_ids=input_vids,
                output_value_ids=out_vids,
                precision=prec,
                non_exportable=True,
                call_adapter=None,
                needs_backward=needs_bwd,
            )
        )

    if not steps:
        raise ValueError("capture_model_graph found zero executable steps in model.forward().")

    all_side_channel_kws = frozenset(
        kw
        for step in steps
        if step.call_adapter is not None
        for kw, _ in step.call_adapter.mutated_dict_outputs
    )
    for step in steps:
        if step.call_adapter is not None and all_side_channel_kws:
            step.call_adapter.side_channel_kw_names = all_side_channel_kws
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
        differentiable_value_ids=differentiable_value_ids,
        state_tied_param_links=_collect_state_tied_param_links(
            state_id_to_fqns, fqn_to_module
        ),
    )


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
    capture_mode: str = "auto",
) -> CapturedModelGraph:
    """Capture `model` with zero GPU memory into a symbolic `CapturedModelGraph`."""
    kwargs = sample_kwargs or {}
    opt_spec = optimizer_spec or OptimizerSpec(kind="AdamW")
    non_export_set = frozenset(non_exportable_fqns)

    if _should_use_dispatch_capture(model, capture_mode):
        return _capture_via_atomic_dispatch(
            model,
            sample_args,
            kwargs,
            atomic_type_names=atomic_type_names,
            opt_spec=opt_spec,
            non_export_set=non_export_set,
            numeric_equiv=numeric_equiv,
        )

    tracer = AtomicRegionTracer(atomic_type_names)
    fx_graph = tracer.trace(model)
    gm = fx.GraphModule(model, fx_graph)
    ShapeProp(gm).propagate(*sample_args, **kwargs)

    values: list[ValueSpec] = []
    node_to_val_id: dict[fx.Node, int] = {}
    aux_input_value_ids: list[int] = []
    terminal_output_value_ids: list[int] = []
    differentiable_value_ids: set[int] = set()

    states: list[StateSpec] = []
    param_sig_to_state_id: dict[tuple[int, ...], int] = {}
    state_id_to_fqns: list[list[str]] = []
    state_loop_counts: dict[int, int] = {}

    archetypes: list[ArchetypeSpec] = []
    arch_sig_to_id: dict[str, int] = {}

    steps: list[CapturedStep] = []
    fqn_to_module: dict[str, nn.Module] = {}

    # Detect pure tuple-unpack `operator.getitem(call_module, slot)` nodes on multi-output
    # atomic modules so FX capture preserves exact tuple output arity like dispatch capture.
    fx_multi_out_map: dict[fx.Node, tuple[fx.Node, int]] = {}
    for node in gm.graph.nodes:
        if (
            node.op == "call_function"
            and node.target is operator.getitem
            and len(node.args) == 2
            and isinstance(node.args[0], fx.Node)
            and isinstance(node.args[1], int)
            and node.args[0].op == "call_module"
            and len(_tensor_meta_list(node.args[0].meta.get("tensor_meta"))) > 1
        ):
            fx_multi_out_map[node] = (node.args[0], int(node.args[1]))

    for node in gm.graph.nodes:
        if node in fx_multi_out_map:
            continue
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
            if dtype.is_floating_point:
                differentiable_value_ids.add(vid)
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
                    sid: int | None = param_sig_to_state_id[param_sig]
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
                        opt_spec.opt_bytes_for_param(p)
                        for p in params
                        if p.requires_grad
                    )
                    exp_bytes = _expert_param_bytes(submod, base_fqn=fqn, root_model=model)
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
                            expert_param_bytes=exp_bytes,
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
        out_metas = _tensor_meta_list(meta)
        out_vids: list[int] = []
        if len(out_metas) == 1:
            out_shape, out_dtype = out_metas[0]
            out_prec = _dtype_to_precision(
                out_dtype, opt_in_low_precision=prec.is_user_opt_in_low_precision
            )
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
            if out_dtype.is_floating_point:
                differentiable_value_ids.add(out_vid)
            node_to_val_id[node] = out_vid
            out_vids.append(out_vid)
        else:
            for out_slot, (out_shape, out_dtype) in enumerate(out_metas):
                out_prec = _dtype_to_precision(
                    out_dtype, opt_in_low_precision=prec.is_user_opt_in_low_precision
                )
                out_numel = 1
                for d in out_shape:
                    out_numel *= d
                out_vid = len(values)
                values.append(
                    ValueSpec(
                        id=out_vid,
                        name=f"{fqn}.out_{out_slot}",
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
                if out_dtype.is_floating_point:
                    differentiable_value_ids.add(out_vid)
                out_vids.append(out_vid)
            for gi_node, (parent_n, out_slot) in fx_multi_out_map.items():
                if parent_n is node and 0 <= out_slot < len(out_vids):
                    node_to_val_id[gi_node] = out_vids[out_slot]
            node_to_val_id[node] = out_vids[0]

        is_moe, num_experts, top_k = _detect_moe_metadata(
            submod, base_fqn=fqn, root_model=model
        )
        param_shapes = tuple(tuple(int(d) for d in p.shape) for p in submod.parameters(recurse=True))
        in_shapes = tuple(tuple(values[v].shape) for v in input_vids)
        out_shapes = tuple(tuple(values[v].shape) for v in out_vids)
        arch_raw = (
            f"{type(submod).__name__}|{is_glue}|{param_shapes}|{in_shapes}|"
            f"{out_shapes}|{prec.dtype_name}|{is_moe}|{num_experts}"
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
                output_value_ids=out_vids,
                precision=prec,
                non_exportable=(fqn in non_export_set),
                call_adapter=_build_call_adapter(node, input_nodes) if not is_glue else None,
                needs_backward=any(v in differentiable_value_ids for v in out_vids),
            )
        )

    if not steps:
        raise ValueError("capture_model_graph found zero executable steps in model.forward().")

    all_side_channel_kws = frozenset(
        kw
        for step in steps
        if step.call_adapter is not None
        for kw, _ in step.call_adapter.mutated_dict_outputs
    )
    for step in steps:
        if step.call_adapter is not None and all_side_channel_kws:
            step.call_adapter.side_channel_kw_names = all_side_channel_kws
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
        differentiable_value_ids=differentiable_value_ids,
        state_tied_param_links=_collect_state_tied_param_links(
            state_id_to_fqns, fqn_to_module
        ),
    )


def build_task_graph(
    captured: CapturedModelGraph,
    *,
    num_microbatches: int,
    explicit_per_mb_limit: int = 128,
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
            expert_param_bytes=s.expert_param_bytes,
        )
        for s in captured.states
    ]
    diff_vids = captured.differentiable_value_ids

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
                can_split_bw=(
                    split_bw and not step.is_glue and step.state_id is not None and step.needs_backward
                ),
                precision=step.precision,
                non_exportable=step.non_exportable,
            )
        )
        if step.state_id is not None:
            states[step.state_id].tied_unit_ids.append(step.step_idx)

    # 2. Reverse-mode BackwardInput (B_x) and BackwardWeight (B_w) units for differentiable steps.
    # Track ALL consumer gradients per forward value (`dict[int, list[int]]`) so fan-out skip
    # connections and shared-KV edges emit exact reverse-mode dependencies and cross-stage P2P.
    prev_grad_vids: dict[int, list[int]] = {}
    for step in reversed(captured.steps):
        if not step.needs_backward:
            continue
        fwd_uid = step.step_idx
        bwd_inputs: list[int] = list(step.output_value_ids)
        for out_vid in step.output_value_ids:
            if out_vid in prev_grad_vids:
                bwd_inputs.extend(prev_grad_vids[out_vid])

        bx_uid = len(units)
        bx_outputs: list[int] = []
        for in_vid in step.input_value_ids:
            src_val = values[in_vid]
            if src_val.kind == "AuxInput":
                continue
            if diff_vids and in_vid not in diff_vids:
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
            prev_grad_vids.setdefault(in_vid, []).append(grad_vid)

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
            bw_inputs = (
                list(step.output_value_ids)
                + list(step.input_value_ids)
                + [gvid for v in step.output_value_ids for gvid in prev_grad_vids.get(v, ())]
            )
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
