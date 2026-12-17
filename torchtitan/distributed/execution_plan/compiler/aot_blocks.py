# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""AOTAutograd joint-graph F / B_x / B_w splitting and native Inductor block compilation.

Purpose and Design Rationale
----------------------------
Implements operator-agnostic, exact 1.0x-FLOP Zero-Bubble ``Forward`` (``F``),
``BackwardInput`` (``B_x``), and ``BackwardWeight`` (``B_w``) compilation and execution for
arbitrary PyTorch modules (``nn.Linear``, ``torch._grouped_mm``, ``torch._scaled_mm``,
``nn.Conv2d``, ``nn.Embedding``, ``RMSNorm``, FlashAttention / SDPA, custom Transformer blocks)
with full ``torch.compile(..., backend="inductor")`` kernel fusion:

1. **AOTAutograd Joint-Graph Slicing (``AotJointSplitGraph``)**:
   Traces a block's joint forward-backward ATen FX graph via PyTorch's
   ``aot_export_joint_simple`` and partitions it with ``min_cut_rematerialization_partition``
   (optionally annotated with selective activation checkpointing policies ``attn_only`` or
   ``ffn_only``). Reverse-reachability graph slicing then partitions the backward FX graph
   ``G_B`` into two strictly disjoint functional ``fx.GraphModule`` subgraphs:

   - ``G_{B_x}``: Minimal reverse-reachable ancestor cone of activation gradients
     ``grad_inputs`` (on the pipeline critical path).
   - ``G_{B_w}``: Strict graph complement ``Ancestors(grad_params) \\ V(G_{B_x})`` computing
     all parameter gradients across every operator in the block, consuming shared boundary
     intermediates ``C_{x -> w}`` handed off directly from ``G_{B_x}``.

   Because ``V(G_{B_x})`` and ``V(G_{B_w})`` are strictly disjoint, every backward operator
   executes at most once (``FLOP(B_x) + FLOP(B_w) == 1.000x FLOP(B_combined)``). Saved
   activations consumed exclusively by ``G_{B_x}`` are released immediately when ``B_x``
   completes, shrinking live HBM footprint before ``B_w`` runs. All functional subgraphs
   (``G_F``, ``G_{B_x}``, ``G_{B_w}``, ``G_B``) are independently compilable via
   ``torch.compile(..., backend="inductor")`` and deduplicated across structurally identical
   layers by FX code signature.

2. **Native Autograd Path for Non-Exportable / Dynamic Modules**:
   Blocks explicitly declared ``non_exportable`` or containing
   data-dependent dynamic shapes (e.g. token-count-dependent sparse MoE routing) execute via
   PyTorch's native autograd reachability engine with optional ``torch.compile`` and selective
   activation checkpointing.

Academic Background and Formal Definitions
------------------------------------------
- **Joint-Graph Reverse-Reachability Slicing**: Let ``G_B = (V_B, E_B)`` be the min-cut
  partitioned backward DAG with activation-gradient outputs ``O_x`` and parameter-gradient
  outputs ``O_w``. Define:

      V_x = Ancestors_{G_B}(O_x),
      V_w = Ancestors_{G_B}(O_w) \\ V_x,
      C_{x -> w} = { u in V_x | (u in O_w) or exists (u, v) in E_B with v in V_w }.

  Then ``V_x cap V_w = emptyset`` guarantees zero redundant backward FLOPs, while the saved
  activation set ``S`` from ``G_F`` decomposes into ``S_x_only``, ``S_shared``, and
  ``S_w_only`` so ``S_x_only`` is freed immediately upon ``B_x`` completion.
- **Selective Activation Checkpointing (SAC)**: Annotating target ATen operators in the joint
  graph with ``CheckpointPolicy.MUST_RECOMPUTE`` lets ``min_cut_rematerialization_partition``
  recompute selected operators (e.g., attention or FFN matmuls) inside ``G_B`` while retaining
  exact ``1.0x`` disjoint ``B_x / B_w`` slicing and Inductor fusion.

Public API Overview
-------------------
- ``AotJointSplitGraph``: Compiled functional ``(G_F, G_F_nosave, G_{B_x}, G_{B_w}, G_B)``
  artifact produced from a single AOTAutograd joint trace + reverse-reachability slice.
- ``SplitBackwardContext``: Execution bridge carrying saved activations, boundary cut tensors,
  or autograd references between ``F``, ``B_x``, and ``B_w`` for one ``(unit, microbatch)``.
- ``SplitBlockRunner``: Unified block runner providing ``run_forward(...)``,
  ``run_backward_input(...)``, ``run_backward_weight(...)``, and ``run_backward_combined(...)``.
- ``AotBlockCompiler``: Compiles atomic blocks with Inductor or exports static AOTInductor
  ``.pt2`` packages according to ``CompilePolicyConfig``.

Example
-------
>>> import torch, torch.nn as nn
>>> from torchtitan.distributed.execution_plan.compiler.aot_blocks import SplitBlockRunner
>>> lin = nn.Linear(8, 8)
>>> runner = SplitBlockRunner(lin, remat_mode="none", split_bw=True)
>>> x = torch.randn(2, 8, requires_grad=True)
>>> out, ctx = runner.run_forward((x,))
>>> gx = runner.run_backward_input(ctx, (torch.ones_like(out[0]),))
>>> runner.run_backward_weight(ctx, (torch.ones_like(out[0]),))
>>> gx[0].shape == x.shape and lin.weight.grad is not None
True

References
----------
- Qi et al., "Zero Bubble Pipeline Parallelism," ICLR 2024.
- Ansel et al., "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode
  Transformation and Graph Compilation," ASPLOS 2024.
- Jain et al., "Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization,"
  MLSys 2020.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
from torch._functorch.aot_autograd import aot_export_joint_simple
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.compile_fx import compile_fx, compile_fx_inner
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
)
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
from torch.utils._pytree import PyTreeSpec, tree_flatten, tree_unflatten
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint as activation_checkpoint,
    create_selective_checkpoint_contexts,
)

from torchtitan.distributed.execution_plan.compiler.ep_overlap_pass import (
    reorder_async_ep_overlap,
)
from torchtitan.distributed.execution_plan.compiler.fused_conv1d_ops import (
    fuse_causal_conv1d_graph,
)
from torchtitan.distributed.execution_plan.config import CompilePolicyConfig

_VALID_REMAT_MODES = frozenset({"none", "full", "attn_only", "ffn_only"})
_COMPILED_MODES = frozenset({"AotInductorCudaGraph", "AotInductorEager", "FusedKernelVariant"})

# Structural FX-code cache: layers of the same archetype whose lowered functional FX graph
# and input metadata match share a single Inductor-compiled artifact across the whole model.
_INDUCTOR_SUBGRAPH_CACHE: dict[tuple[Any, ...], Callable[..., Any]] = {}
_INDUCTOR_COMPILE_FX_CACHE: dict[tuple[Any, ...], Any] = {}


def _configure_inductor_runtime() -> None:
    """Configure Dynamo/AOTAutograd settings required for multi-layer split-block compilation."""
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.cache_size_limit = max(
            int(torch._dynamo.config.cache_size_limit), 256
        )
    if hasattr(torch, "_functorch") and hasattr(torch._functorch, "config"):
        torch._functorch.config.donated_buffer = False
    if hasattr(torch, "_inductor") and hasattr(torch._inductor, "config"):
        # Avoid PyTorch's cross-process FxGraphCache SymPy guard collision on dynamic MoE graphs;
        # identical layer archetypes are already deduplicated in-process via `_INDUCTOR_SUBGRAPH_CACHE`.
        torch._inductor.config.fx_graph_cache = False
        # Enable automatic GEMM + activation/bias/residual epilogue fusion across all models.
        if hasattr(torch._inductor.config, "epilogue_fusion"):
            torch._inductor.config.epilogue_fusion = True


def _inductor_mode_for(compile_mode: str) -> str:
    if compile_mode == "FusedKernelVariant":
        return "max-autotune-no-cudagraphs"
    if compile_mode in ("AotInductorCudaGraph", "AotInductorEager"):
        return "default"
    raise ValueError(f"Unsupported compiled BlockCompileMode {compile_mode!r}.")


def _inductor_patches_for(compile_mode: str) -> dict[str, Any] | None:
    if compile_mode == "FusedKernelVariant":
        return {"max_autotune": True, "triton.cudagraphs": False}
    if compile_mode in ("AotInductorCudaGraph", "AotInductorEager"):
        return None
    raise ValueError(f"Unsupported compiled BlockCompileMode {compile_mode!r}.")


def _make_ep_overlap_inductor_backend(compile_mode: str) -> Callable[..., Any]:
    """Build an Inductor backend with ``AsyncEpOverlapPass`` and in-process layer deduplication."""
    patches = _inductor_patches_for(compile_mode)

    def _inner(sub_gm: fx.GraphModule, sub_inputs: Any, **kwargs: Any) -> Any:
        reorder_async_ep_overlap(sub_gm)
        can_cache = not any(
            isinstance(v, torch.SymInt)
            or (
                isinstance(v, torch.Tensor)
                and (
                    v.is_meta
                    or any(isinstance(s, torch.SymInt) for s in v.shape)
                    or any(isinstance(s, torch.SymInt) for s in v.stride())
                )
            )
            for v in sub_inputs
        )
        if can_cache:
            meta = tuple(
                (tuple(int(s) for s in v.shape), tuple(int(s) for s in v.stride()), str(v.dtype), str(v.device))
                if isinstance(v, torch.Tensor)
                else (type(v).__name__, repr(v))
                for v in sub_inputs
            )
            cache_key = (
                hashlib.sha256(sub_gm.code.encode("utf-8")).hexdigest(),
                compile_mode,
                meta,
                bool(kwargs.get("is_backward", False)),
                int(kwargs.get("num_fixed", 0)),
            )
            cached = _INDUCTOR_COMPILE_FX_CACHE.get(cache_key)
            if cached is not None:
                return cached
            compiled = compile_fx_inner(sub_gm, sub_inputs, **kwargs)
            _INDUCTOR_COMPILE_FX_CACHE[cache_key] = compiled
            return compiled
        return compile_fx_inner(sub_gm, sub_inputs, **kwargs)

    def _backend(gm: fx.GraphModule, example_inputs: list[Any]) -> Any:
        fuse_causal_conv1d_graph(gm)
        return compile_fx(
            gm,
            example_inputs,
            inner_compile=_inner,
            config_patches=patches,
        )

    return _backend


def _compile_functional_gm(
    gm: fx.GraphModule,
    compile_mode: str,
    input_meta_sig: tuple[Any, ...],
) -> Callable[..., Any]:
    """Compile a pure functional FX `GraphModule` with Inductor, sharing across identical graphs."""
    reorder_async_ep_overlap(gm)
    if compile_mode == "ExplicitPythonOp":
        return gm
    _configure_inductor_runtime()
    code_hash = hashlib.sha256(gm.code.encode("utf-8")).hexdigest()
    cache_key = (code_hash, compile_mode, input_meta_sig)
    cached = _INDUCTOR_SUBGRAPH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    compiled = torch.compile(
        gm,
        backend="inductor",
        mode=_inductor_mode_for(compile_mode),
        fullgraph=True,
        dynamic=False,
    )
    _INDUCTOR_SUBGRAPH_CACHE[cache_key] = compiled
    return compiled


def _flatten_tensor_outputs(raw: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(raw, torch.Tensor):
        return (raw,)
    acc: list[torch.Tensor] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            acc.append(obj)
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                _walk(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                _walk(item)

    _walk(raw)
    if acc:
        return tuple(acc)
    raise TypeError(f"Block forward must return Tensor or sequence of Tensors, got {type(raw)}.")


def _selective_checkpoint_policy(mode: str) -> Callable[[Any, Any, Any, Any], CheckpointPolicy]:
    def _policy_fn(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> CheckpointPolicy:
        op_name = str(op)
        is_attn = "scaled_dot_product" in op_name or "flash_attention" in op_name
        is_mm = "mm" in op_name or "addmm" in op_name or "bmm" in op_name
        if mode == "attn_only":
            return CheckpointPolicy.MUST_RECOMPUTE if is_attn else CheckpointPolicy.MUST_SAVE
        if mode == "ffn_only":
            return CheckpointPolicy.MUST_RECOMPUTE if (is_mm and not is_attn) else CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return _policy_fn


def _annotate_joint_sac_policy(joint_gm: fx.GraphModule, remat_mode: str) -> None:
    """Annotate joint FX graph nodes with selective recomputation tags before min-cut partitioning."""
    if remat_mode not in ("attn_only", "ffn_only"):
        return
    for node in joint_gm.graph.nodes:
        if node.op != "call_function":
            continue
        op_name = str(node.target)
        is_attn = "scaled_dot_product" in op_name or "flash_attention" in op_name
        is_mm = ("mm" in op_name or "addmm" in op_name or "bmm" in op_name) and not is_attn
        if remat_mode == "attn_only" and is_attn:
            node.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
            node.meta["ac_graph_id"] = 1
        elif remat_mode == "ffn_only" and is_mm:
            node.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
            node.meta["ac_graph_id"] = 1


def _reverse_reachable(roots: list[fx.Node]) -> set[fx.Node]:
    """Return all non-placeholder FX nodes backward-reachable from `roots`."""
    visited: set[fx.Node] = set()
    queue: deque[fx.Node] = deque(
        n for n in roots if isinstance(n, fx.Node) and n.op != "placeholder"
    )
    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        for inp in cur.all_input_nodes:
            if inp.op != "placeholder" and inp not in visited:
                queue.append(inp)
    return visited


def _relax_strict_views(gm: fx.GraphModule) -> fx.GraphModule:
    """Replace strict `aten.view` / `aten._unsafe_view` ops with stride-safe `aten.reshape`.

    `aten.reshape` is a zero-copy view whenever the runtime tensor stride is view-compatible
    and safely materializes a contiguous copy only when a dynamic stride (e.g. KV-sharing
    transposed cache or strided gradient accumulation) spans non-contiguous subspaces.
    """
    changed = False
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target in (
            torch.ops.aten.view.default,
            torch.ops.aten._unsafe_view.default,
        ):
            node.target = torch.ops.aten.reshape.default
            changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()
    return gm


def _build_sliced_subgm(
    parent_gm: fx.GraphModule,
    used_phs: list[fx.Node],
    cut_phs: list[fx.Node],
    keep_nodes: set[fx.Node],
    output_exprs: list[fx.Node | None],
) -> fx.GraphModule:
    """Construct a standalone pure functional `fx.GraphModule` for one backward slice."""
    graph = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}
    for ph in used_phs:
        env[ph] = graph.placeholder(ph.name)
    for cut in cut_phs:
        env[cut] = graph.placeholder(f"cut_{cut.name}")
    for node in parent_gm.graph.nodes:
        if node in keep_nodes:
            env[node] = graph.node_copy(node, lambda old: env[old])
    outs = tuple(env[o] if isinstance(o, fx.Node) else None for o in output_exprs)
    graph.output(outs)
    graph.lint()
    return fx.GraphModule(parent_gm, graph)


def _build_outputs_only_fwd_gm(fwd_gm: fx.GraphModule, num_outputs: int) -> fx.GraphModule:
    """Prune saved-activation outputs from `fwd_gm` for zero-saved `remat_mode='full'` forward."""
    out_node = next(n for n in fwd_gm.graph.nodes if n.op == "output")
    all_outs = list(out_node.args[0])
    primary_outs = all_outs[:num_outputs]
    keep_nodes = _reverse_reachable([n for n in primary_outs if isinstance(n, fx.Node)])
    phs = [n for n in fwd_gm.graph.nodes if n.op == "placeholder"]
    graph = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}
    for ph in phs:
        env[ph] = graph.placeholder(ph.name)
    for node in fwd_gm.graph.nodes:
        if node in keep_nodes:
            env[node] = graph.node_copy(node, lambda old: env[old])
    graph.output(tuple(env[o] if isinstance(o, fx.Node) else None for o in primary_outs))
    graph.lint()
    return fx.GraphModule(fwd_gm, graph)


@dataclass(slots=True)
class AotJointSplitGraph:
    """Compiled exact 1.0x-FLOP `F / B_x / B_w` functional graph bundle for one block signature."""

    signature: tuple[Any, ...]
    input_spec: PyTreeSpec
    tensor_leaf_positions: tuple[int, ...]
    const_leaf_items: tuple[tuple[int, Any], ...]
    top_level_tensor_pos: tuple[int | None, ...]
    num_params: int
    num_buffers: int
    num_outputs: int
    num_saved: int
    tangent_output_indices: tuple[int, ...]
    output_metas: tuple[tuple[tuple[int, ...], torch.dtype, torch.device], ...]
    # Partition of `bwd_gm` placeholders (`0..num_saved` = saved tensors, `num_saved..` = tangents)
    bx_saved_indices: tuple[int, ...]
    bx_tangent_indices: tuple[int, ...]
    bw_saved_indices: tuple[int, ...]
    bw_tangent_indices: tuple[int, ...]
    num_bx_grad_slots: int
    num_cut_tensors: int
    has_bw_work: bool
    has_bx_work: bool
    fwd_fn: Callable[..., tuple[Any, ...]]
    fwd_nosave_fn: Callable[..., tuple[Any, ...]] | None
    bx_fn: Callable[..., tuple[Any, ...]] | None
    bw_fn: Callable[..., tuple[Any, ...]] | None
    bwd_combined_fn: Callable[..., tuple[Any, ...]]
    # Structural stats for verification and profiling
    bwd_total_nodes: int
    bx_nodes: int
    bw_nodes: int

    @classmethod
    def build(
        cls,
        module: nn.Module,
        leaf_inputs: tuple[Any, ...],
        *,
        call_adapter: Any | None,
        remat_mode: str,
        compile_mode: str,
    ) -> "AotJointSplitGraph":
        """Trace joint graph via AOTAutograd, slice strictly disjoint `B_x`/`B_w`, and compile."""
        named_params = list(module.named_parameters())
        named_buffers = list(module.named_buffers())
        n_params = len(named_params)
        n_buffers = len(named_buffers)

        flat_leaves, input_spec = tree_flatten(leaf_inputs)
        tensor_positions: list[int] = []
        const_items: list[tuple[int, Any]] = []
        flat_tensors: list[torch.Tensor] = []
        for idx, leaf in enumerate(flat_leaves):
            if isinstance(leaf, torch.Tensor):
                tensor_positions.append(idx)
                flat_tensors.append(leaf)
            else:
                const_items.append((idx, leaf))

        # Map each top-level tensor input back to its flat tensor index for `grad_inputs` return.
        top_level_tensor_pos: list[int | None] = []
        leaf_cursor = 0
        tensor_idx_by_leaf = {pos: ti for ti, pos in enumerate(tensor_positions)}
        for item in leaf_inputs:
            sub_leaves, _ = tree_flatten(item)
            if isinstance(item, torch.Tensor):
                top_level_tensor_pos.append(tensor_idx_by_leaf[leaf_cursor])
            else:
                top_level_tensor_pos.append(None)
            leaf_cursor += len(sub_leaves)

        def _reconstruct_inputs(t_vals: tuple[Any, ...]) -> tuple[Any, ...]:
            rebuilt = [None] * len(flat_leaves)
            for pos, val in const_items:
                rebuilt[pos] = val
            for pos, val in zip(tensor_positions, t_vals, strict=True):
                rebuilt[pos] = val
            return tuple(tree_unflatten(rebuilt, input_spec))

        def _joint_fn(*all_args: torch.Tensor) -> tuple[torch.Tensor, ...]:
            p_vals = all_args[:n_params]
            b_vals = all_args[n_params : n_params + n_buffers]
            t_vals = all_args[n_params + n_buffers :]
            state_dict: dict[str, torch.Tensor] = {}
            for (name, _), val in zip(named_params, p_vals, strict=True):
                state_dict[name] = val
            for (name, _), val in zip(named_buffers, b_vals, strict=True):
                state_dict[name] = val
            rec_inputs = _reconstruct_inputs(t_vals)
            if call_adapter is not None:
                raw = call_adapter.invoke(
                    lambda *a, **kw: torch.func.functional_call(module, state_dict, a, kw),
                    rec_inputs,
                )
            else:
                raw = torch.func.functional_call(module, state_dict, rec_inputs)
            # Materialize non-aliasing outputs for `aot_export_joint_simple` so modules returning
            # views of intermediates (e.g. 3D `nn.Linear` -> `addmm()._unsafe_view()`) export
            # cleanly; Inductor elides redundant contiguous clones during codegen.
            return tuple(o.clone() for o in _flatten_tensor_outputs(raw))

        # Probe output count, metadata, and differentiability once with detached clones.
        sample_params = tuple(p.detach().requires_grad_(p.requires_grad) for _, p in named_params)
        sample_buffers = tuple(b.detach() for _, b in named_buffers)
        sample_tensors = tuple(t.detach().requires_grad_(t.requires_grad) for t in flat_tensors)
        sample_all = sample_params + sample_buffers + sample_tensors

        probe_outs = _joint_fn(*sample_all)
        num_outputs = len(probe_outs)
        output_metas = tuple((tuple(o.shape), o.dtype, o.device) for o in probe_outs)
        tangent_output_indices = tuple(
            i for i, o in enumerate(probe_outs) if o.requires_grad
        )
        del probe_outs

        joint_gm = aot_export_joint_simple(
            _joint_fn,
            sample_all,
            trace_joint=True,
            num_params_buffers=n_params + n_buffers,
        )
        _annotate_joint_sac_policy(joint_gm, remat_mode)
        fwd_gm, bwd_gm = min_cut_rematerialization_partition(
            joint_gm,
            [],
            compiler="inductor",
            num_fwd_outputs=num_outputs,
            static_lifetime_input_indices=list(range(n_params + n_buffers)),
        )

        fwd_out_node = next(n for n in fwd_gm.graph.nodes if n.op == "output")
        fwd_outs = list(fwd_out_node.args[0])
        num_saved = len(fwd_outs) - num_outputs

        bwd_phs = [n for n in bwd_gm.graph.nodes if n.op == "placeholder"]
        bwd_out_node = next(n for n in bwd_gm.graph.nodes if n.op == "output")
        bwd_outs = list(bwd_out_node.args[0])
        if len(bwd_phs) - num_saved != len(tangent_output_indices):
            raise RuntimeError(
                f"AOTAutograd tangent mismatch: bwd placeholders={len(bwd_phs)}, "
                f"saved={num_saved}, differentiable outputs={len(tangent_output_indices)}."
            )

        bw_out_exprs = bwd_outs[:n_params]
        bx_out_exprs = bwd_outs[n_params + n_buffers :]
        bw_out_nodes = [n for n in bw_out_exprs if isinstance(n, fx.Node)]
        bx_out_nodes = [n for n in bx_out_exprs if isinstance(n, fx.Node)]
        bw_out_set = set(bw_out_nodes)
        bx_out_set = set(bx_out_nodes)

        # Strictly disjoint reverse-reachability slicing: V_x = Ancestors(O_x), V_w = Ancestors(O_w) \ V_x.
        bx_nodes = _reverse_reachable(bx_out_nodes)
        bw_reach = _reverse_reachable(bw_out_nodes)
        bw_nodes = bw_reach - bx_nodes

        cut_nodes = [
            n
            for n in bwd_gm.graph.nodes
            if n in bx_nodes and (n in bw_out_set or any(u in bw_nodes for u in n.users))
        ]
        bx_used_phs = [
            p for p in bwd_phs if p in bx_out_set or any(u in bx_nodes for u in p.users)
        ]
        bw_used_phs = [
            p for p in bwd_phs if p in bw_out_set or any(u in bw_nodes for u in p.users)
        ]

        ph_index = {p: i for i, p in enumerate(bwd_phs)}
        bx_saved_indices = tuple(ph_index[p] for p in bx_used_phs if ph_index[p] < num_saved)
        bx_tangent_indices = tuple(
            ph_index[p] - num_saved for p in bx_used_phs if ph_index[p] >= num_saved
        )
        bw_saved_indices = tuple(ph_index[p] for p in bw_used_phs if ph_index[p] < num_saved)
        bw_tangent_indices = tuple(
            ph_index[p] - num_saved for p in bw_used_phs if ph_index[p] >= num_saved
        )

        has_bx_work = bool(bx_out_nodes or cut_nodes)
        has_bw_work = bool(bw_out_nodes)

        # Build functional signature for cross-layer Inductor artifact sharing.
        param_meta_sig = tuple(
            (tuple(p.shape), p.dtype, p.device, p.requires_grad) for _, p in named_params
        )
        buf_meta_sig = tuple((tuple(b.shape), b.dtype, b.device) for _, b in named_buffers)
        in_meta_sig = tuple(
            (tuple(t.shape), t.dtype, t.device, t.requires_grad) for t in flat_tensors
        )
        full_sig = (
            input_spec,
            tuple((pos, type(val), val) for pos, val in const_items),
            param_meta_sig,
            buf_meta_sig,
            in_meta_sig,
            remat_mode,
            compile_mode,
        )
        sub_meta_sig = (param_meta_sig, buf_meta_sig, in_meta_sig, remat_mode)

        fwd_fn = _compile_functional_gm(
            _relax_strict_views(fwd_gm), compile_mode, ("fwd", sub_meta_sig)
        )
        fwd_nosave_fn = (
            _compile_functional_gm(
                _relax_strict_views(_build_outputs_only_fwd_gm(fwd_gm, num_outputs)),
                compile_mode,
                ("fwd_nosave", sub_meta_sig),
            )
            if remat_mode == "full"
            else None
        )
        bwd_combined_fn = _compile_functional_gm(
            _relax_strict_views(bwd_gm), compile_mode, ("bwd_combined", sub_meta_sig)
        )

        bx_fn: Callable[..., tuple[Any, ...]] | None = None
        if has_bx_work:
            bx_gm = _relax_strict_views(
                _build_sliced_subgm(
                    bwd_gm,
                    bx_used_phs,
                    [],
                    bx_nodes,
                    bx_out_exprs + cut_nodes,
                )
            )
            bx_fn = _compile_functional_gm(bx_gm, compile_mode, ("bx", sub_meta_sig))

        bw_fn: Callable[..., tuple[Any, ...]] | None = None
        if has_bw_work:
            bw_gm = _relax_strict_views(
                _build_sliced_subgm(
                    bwd_gm,
                    bw_used_phs,
                    cut_nodes,
                    bw_nodes,
                    bw_out_exprs,
                )
            )
            bw_fn = _compile_functional_gm(bw_gm, compile_mode, ("bw", sub_meta_sig))

        bwd_total_nodes = sum(
            1 for n in bwd_gm.graph.nodes if n.op not in ("placeholder", "output")
        )

        return cls(
            signature=full_sig,
            input_spec=input_spec,
            tensor_leaf_positions=tuple(tensor_positions),
            const_leaf_items=tuple(const_items),
            top_level_tensor_pos=tuple(top_level_tensor_pos),
            num_params=n_params,
            num_buffers=n_buffers,
            num_outputs=num_outputs,
            num_saved=num_saved,
            tangent_output_indices=tangent_output_indices,
            output_metas=output_metas,
            bx_saved_indices=bx_saved_indices,
            bx_tangent_indices=bx_tangent_indices,
            bw_saved_indices=bw_saved_indices,
            bw_tangent_indices=bw_tangent_indices,
            num_bx_grad_slots=len(bx_out_exprs),
            num_cut_tensors=len(cut_nodes),
            has_bw_work=has_bw_work,
            has_bx_work=has_bx_work,
            fwd_fn=fwd_fn,
            fwd_nosave_fn=fwd_nosave_fn,
            bx_fn=bx_fn,
            bw_fn=bw_fn,
            bwd_combined_fn=bwd_combined_fn,
            bwd_total_nodes=bwd_total_nodes,
            bx_nodes=len(bx_nodes),
            bw_nodes=len(bw_nodes),
        )


@dataclass(slots=True)
class SplitBackwardContext:
    """Execution bridge connecting `F`, `B_x`, and `B_w` for one block invocation."""

    leaf_inputs: tuple[Any, ...]
    raw_inputs: tuple[Any, ...]
    outputs: tuple[torch.Tensor, ...]
    remat_mode: str
    bx_done: bool = False
    bw_done: bool = False
    sac_consumed: bool = False
    # AOT joint-graph functional split state (non-None when executing compiled F/Bx/Bw graphs).
    aot_graph: AotJointSplitGraph | None = None
    aot_flat_inputs: tuple[torch.Tensor, ...] = ()
    aot_saved: tuple[Any, ...] = ()
    aot_bw_saved: tuple[Any, ...] = ()
    aot_bw_tangents: tuple[Any, ...] = ()
    aot_cut_tensors: tuple[Any, ...] = ()


class SplitBlockRunner:
    """Operator-agnostic `F / B_x / B_w` runner backed by AOTAutograd joint-graph slicing."""

    def __init__(
        self,
        module: nn.Module,
        *,
        remat_mode: str = "none",
        compile_mode: str = "ExplicitPythonOp",
        compiled_callable: Callable[..., Any] | None = None,
        call_adapter: Any | None = None,
        diff_input_mask: tuple[bool, ...] | None = None,
        split_bw: bool = False,
        non_exportable: bool = False,
    ) -> None:
        if remat_mode not in _VALID_REMAT_MODES:
            raise ValueError(
                f"Unsupported remat_mode {remat_mode!r}; expected one of {sorted(_VALID_REMAT_MODES)}."
            )
        self.module = module
        self.remat_mode = remat_mode
        self.compile_mode = compile_mode
        self._callable: Callable[..., Any] = compiled_callable if compiled_callable is not None else module
        self._call_adapter = call_adapter
        self._diff_input_mask = diff_input_mask
        self._split_bw = bool(split_bw)
        self._non_exportable = bool(non_exportable)
        self._use_aot_split: bool = self._split_bw and not self._non_exportable
        self._aot_cache: dict[tuple[Any, ...], AotJointSplitGraph] = {}
        self._aot_dynamic_ineligible: bool = False
        self._cached_params: tuple[nn.Parameter, ...] = tuple(module.parameters())
        self._cached_buffers: tuple[torch.Tensor, ...] = tuple(module.buffers())

    @property
    def active_aot_graph(self) -> AotJointSplitGraph | None:
        """Return the most recently compiled `AotJointSplitGraph`, if active."""
        if not self._aot_cache:
            return None
        return next(reversed(self._aot_cache.values()))

    def _trainable_params(self) -> tuple[nn.Parameter, ...]:
        return tuple(p for p in self.module.parameters() if p.requires_grad)

    def _call_adapted(self, *args: Any) -> Any:
        if self._call_adapter is not None:
            return self._call_adapter.invoke(self._callable, args)
        return self._callable(*args)

    def _invoke_autograd_module(self, args: tuple[Any, ...]) -> tuple[torch.Tensor, ...]:
        if self.remat_mode in ("attn_only", "ffn_only"):
            policy_fn = _selective_checkpoint_policy(self.remat_mode)
            raw = activation_checkpoint(
                self._call_adapted,
                *args,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(
                    policy_fn,
                    allow_cache_entry_mutation=True,
                ),
            )
            return _flatten_tensor_outputs(raw)
        raw = self._call_adapted(*args)
        return _flatten_tensor_outputs(raw)

    def _input_signature(self, leaf_tuple: tuple[Any, ...]) -> tuple[Any, ...]:
        flat_leaves, input_spec = tree_flatten(leaf_tuple)
        const_sig = tuple(
            (idx, type(v), v)
            for idx, v in enumerate(flat_leaves)
            if not isinstance(v, torch.Tensor)
        )
        tensor_sig = tuple(
            (tuple(v.shape), v.dtype, v.device, v.requires_grad)
            for v in flat_leaves
            if isinstance(v, torch.Tensor)
        )
        param_sig = tuple(
            (tuple(p.shape), p.dtype, p.device, p.requires_grad)
            for p in self._cached_params
        )
        buf_sig = tuple(
            (tuple(b.shape), b.dtype, b.device)
            for b in self._cached_buffers
        )
        return (
            input_spec,
            const_sig,
            param_sig,
            buf_sig,
            tensor_sig,
            self.remat_mode,
            self.compile_mode,
        )

    def _get_or_build_aot_graph(self, leaf_tuple: tuple[Any, ...]) -> AotJointSplitGraph | None:
        if not self._use_aot_split or self._aot_dynamic_ineligible:
            return None
        sig = self._input_signature(leaf_tuple)
        cached = self._aot_cache.get(sig)
        if cached is not None:
            return cached
        try:
            aot_graph = AotJointSplitGraph.build(
                self.module,
                leaf_tuple,
                call_adapter=self._call_adapter,
                remat_mode=self.remat_mode,
                compile_mode=self.compile_mode,
            )
        except (
            GuardOnDataDependentSymNode,
            DataDependentOutputException,
            DynamicOutputShapeException,
            NotImplementedError,
        ):
            # Data-dependent dynamic shapes (e.g. sparse MoE token routing via nonzero/where)
            # cannot be statically joint-exported; switch cleanly to PyTorch autograd reachability.
            self._aot_dynamic_ineligible = True
            return None
        except RuntimeError as exc:
            # Opaque custom CUDA/Triton/TileLang autograd.Functions (e.g. FLA Gated DeltaNet /
            # KDA, mamba_ssm) access raw data pointers and cannot execute under FakeTensorMode.
            msg = str(exc)
            if (
                "Cannot access data pointer" in msg
                or "FakeTensor" in msg
                or "FunctionalTensor" in msg
            ):
                self._aot_dynamic_ineligible = True
                return None
            raise
        self._aot_cache[sig] = aot_graph
        return aot_graph

    def _extract_flat_tensors(
        self, aot_graph: AotJointSplitGraph, inputs: tuple[Any, ...]
    ) -> tuple[torch.Tensor, ...]:
        flat_leaves, _ = tree_flatten(inputs)
        return tuple(flat_leaves[pos].detach() for pos in aot_graph.tensor_leaf_positions)

    def _prepare_tangents(
        self,
        aot_graph: AotJointSplitGraph,
        grad_outputs: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor, ...]:
        tangents: list[torch.Tensor] = []
        for out_idx in aot_graph.tangent_output_indices:
            go = grad_outputs[out_idx] if out_idx < len(grad_outputs) else None
            if go is None:
                shape, dtype, device = aot_graph.output_metas[out_idx]
                tangents.append(torch.zeros(shape, dtype=dtype, device=device))
            else:
                g = go.detach()
                tangents.append(g if g.is_contiguous() else g.contiguous())
        return tuple(tangents)

    def _accumulate_param_grads(self, grad_params: tuple[Any, ...]) -> None:
        with torch.no_grad():
            for param, gp in zip(self._cached_params, grad_params, strict=True):
                if gp is None or not param.requires_grad:
                    continue
                if gp.dtype != param.dtype:
                    gp = gp.to(param.dtype)
                if param.grad is None:
                    g_det = gp.detach()
                    param.grad = g_det if g_det.is_contiguous() else g_det.contiguous()
                else:
                    param.grad.add_(gp)

    def run_forward(
        self,
        inputs: tuple[Any, ...],
        *,
        is_recompute: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], SplitBackwardContext]:
        """Run `Forward` (`F`), producing detached outputs and a `SplitBackwardContext`."""
        leaf_inputs: list[Any] = []
        raw_inputs: list[Any] = []
        for idx, item in enumerate(inputs):
            if isinstance(item, torch.Tensor):
                if self._diff_input_mask is not None and idx < len(self._diff_input_mask):
                    req = bool(self._diff_input_mask[idx]) and torch.is_floating_point(item)
                else:
                    req = item.requires_grad or torch.is_floating_point(item)
                leaf = item.detach().requires_grad_(req)
                leaf_inputs.append(leaf)
                raw_inputs.append(item.detach())
            else:
                leaf_inputs.append(item)
                raw_inputs.append(item)

        leaf_tuple = tuple(leaf_inputs)
        raw_tuple = tuple(raw_inputs)

        aot_graph = self._get_or_build_aot_graph(leaf_tuple)
        if aot_graph is not None:
            flat_tensors = self._extract_flat_tensors(aot_graph, raw_tuple)
            all_args = self._cached_params + self._cached_buffers + flat_tensors
            if self.remat_mode == "full" and not is_recompute and aot_graph.fwd_nosave_fn is not None:
                with torch.no_grad():
                    fwd_res = aot_graph.fwd_nosave_fn(*all_args)
                outs = tuple(t.detach() for t in fwd_res[: aot_graph.num_outputs])
                ctx = SplitBackwardContext(
                    leaf_inputs=leaf_tuple,
                    raw_inputs=raw_tuple,
                    outputs=outs,
                    remat_mode="full",
                    aot_graph=aot_graph,
                    aot_flat_inputs=flat_tensors,
                )
                return outs, ctx

            with torch.no_grad():
                fwd_res = aot_graph.fwd_fn(*all_args)
            outs = tuple(t.detach() for t in fwd_res[: aot_graph.num_outputs])
            saved = tuple(fwd_res[aot_graph.num_outputs :])
            ctx = SplitBackwardContext(
                leaf_inputs=leaf_tuple,
                raw_inputs=raw_tuple,
                outputs=(),
                remat_mode="none" if is_recompute else self.remat_mode,
                aot_graph=aot_graph,
                aot_flat_inputs=flat_tensors,
                aot_saved=saved,
            )
            return outs, ctx

        if self.remat_mode == "full" and not is_recompute:
            with torch.no_grad():
                outputs = self._invoke_autograd_module(raw_tuple)
            detached_outs = tuple(t.detach() for t in outputs)
            ctx = SplitBackwardContext(
                leaf_inputs=leaf_tuple,
                raw_inputs=raw_tuple,
                outputs=detached_outs,
                remat_mode="full",
            )
            return detached_outs, ctx

        outputs = self._invoke_autograd_module(leaf_tuple)
        ctx = SplitBackwardContext(
            leaf_inputs=leaf_tuple,
            raw_inputs=raw_tuple,
            outputs=outputs,
            remat_mode="none" if is_recompute else self.remat_mode,
        )
        return tuple(t.detach() for t in outputs), ctx

    def _materialize_for_backward(self, ctx: SplitBackwardContext) -> tuple[torch.Tensor, ...]:
        if ctx.aot_graph is not None:
            if ctx.remat_mode == "full" and not ctx.aot_saved:
                all_args = self._cached_params + self._cached_buffers + ctx.aot_flat_inputs
                with torch.no_grad():
                    fwd_res = ctx.aot_graph.fwd_fn(*all_args)
                ctx.aot_saved = tuple(fwd_res[ctx.aot_graph.num_outputs :])
                ctx.remat_mode = "none"
            return ()

        if ctx.remat_mode == "full":
            rebuilt_leaves: list[Any] = []
            for orig_leaf, raw in zip(ctx.leaf_inputs, ctx.raw_inputs, strict=True):
                if isinstance(raw, torch.Tensor):
                    rebuilt_leaves.append(
                        raw.detach().requires_grad_(orig_leaf.requires_grad)
                    )
                else:
                    rebuilt_leaves.append(raw)
            ctx.leaf_inputs = tuple(rebuilt_leaves)
            ctx.outputs = self._invoke_autograd_module(ctx.leaf_inputs)
            ctx.remat_mode = "none"
        return ctx.outputs

    def run_backward_input(
        self,
        ctx: SplitBackwardContext,
        grad_outputs: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor | None, ...]:
        """Run `BackwardInput` (`B_x`), computing only input gradients while deferring `B_w`."""
        if ctx.aot_graph is not None:
            aot_graph = ctx.aot_graph
            self._materialize_for_backward(ctx)
            tangents = self._prepare_tangents(aot_graph, grad_outputs)
            saved = ctx.aot_saved

            grad_inputs: list[torch.Tensor | None] = [None] * len(ctx.leaf_inputs)
            cut_tensors: tuple[Any, ...] = ()
            if aot_graph.has_bx_work and aot_graph.bx_fn is not None:
                bx_args = [saved[i] for i in aot_graph.bx_saved_indices] + [
                    tangents[i] for i in aot_graph.bx_tangent_indices
                ]
                with torch.no_grad():
                    bx_res = aot_graph.bx_fn(*bx_args)
                flat_gx = bx_res[: aot_graph.num_bx_grad_slots]
                cut_tensors = tuple(bx_res[aot_graph.num_bx_grad_slots :])
                for top_idx, flat_ti in enumerate(aot_graph.top_level_tensor_pos):
                    if flat_ti is not None and flat_ti < len(flat_gx):
                        grad_inputs[top_idx] = flat_gx[flat_ti]

            # Immediately drop activations used exclusively by `B_x`, retaining only `B_w` inputs.
            if aot_graph.has_bw_work:
                ctx.aot_bw_saved = tuple(saved[i] for i in aot_graph.bw_saved_indices)
                ctx.aot_bw_tangents = tuple(tangents[i] for i in aot_graph.bw_tangent_indices)
                ctx.aot_cut_tensors = cut_tensors
            else:
                ctx.bw_done = True
            ctx.aot_saved = ()
            ctx.outputs = ()
            ctx.bx_done = True
            return tuple(grad_inputs)

        outputs = self._materialize_for_backward(ctx)
        diff_pairs = [
            (out, go)
            for out, go in zip(outputs, grad_outputs, strict=True)
            if out.requires_grad and go is not None
        ]
        req_input_indices = [
            idx
            for idx, inp in enumerate(ctx.leaf_inputs)
            if isinstance(inp, torch.Tensor) and inp.requires_grad
        ]
        has_params = len(self._trainable_params()) > 0
        is_sac = ctx.remat_mode in ("attn_only", "ffn_only")
        grad_inputs = [None] * len(ctx.leaf_inputs)

        if diff_pairs and req_input_indices:
            out_tensors = tuple(p[0] for p in diff_pairs)
            go_tensors = tuple(p[1] for p in diff_pairs)
            in_tensors = tuple(ctx.leaf_inputs[i] for i in req_input_indices)
            computed = torch.autograd.grad(
                outputs=out_tensors,
                inputs=in_tensors,
                grad_outputs=go_tensors,
                retain_graph=(has_params and not is_sac),
                allow_unused=True,
            )
            for idx, g in zip(req_input_indices, computed, strict=True):
                grad_inputs[idx] = g

        ctx.bx_done = True
        if is_sac and has_params:
            ctx.outputs = ()
            ctx.sac_consumed = True
        elif not has_params:
            ctx.outputs = ()
            ctx.bw_done = True
        return tuple(grad_inputs)

    def run_backward_weight(
        self,
        ctx: SplitBackwardContext,
        grad_outputs: tuple[torch.Tensor | None, ...],
    ) -> None:
        """Run `BackwardWeight` (`B_w`), accumulating parameter gradients and freeing saved state."""
        if ctx.aot_graph is not None:
            aot_graph = ctx.aot_graph
            if not aot_graph.has_bw_work or aot_graph.bw_fn is None:
                ctx.aot_saved = ()
                ctx.aot_bw_saved = ()
                ctx.aot_bw_tangents = ()
                ctx.aot_cut_tensors = ()
                ctx.outputs = ()
                ctx.bw_done = True
                return
            if not ctx.bx_done:
                # Standalone `B_w` invocation (e.g. unit probe) without prior `B_x`: execute `B_x`
                # first to produce required boundary cut tensors if any exist.
                if aot_graph.num_cut_tensors > 0:
                    self.run_backward_input(ctx, grad_outputs)
                else:
                    self._materialize_for_backward(ctx)
                    tangents = self._prepare_tangents(aot_graph, grad_outputs)
                    ctx.aot_bw_saved = tuple(
                        ctx.aot_saved[i] for i in aot_graph.bw_saved_indices
                    )
                    ctx.aot_bw_tangents = tuple(
                        tangents[i] for i in aot_graph.bw_tangent_indices
                    )
                    ctx.aot_saved = ()
            bw_args = (*ctx.aot_bw_saved, *ctx.aot_bw_tangents, *ctx.aot_cut_tensors)
            with torch.no_grad():
                grad_params = aot_graph.bw_fn(*bw_args)
            self._accumulate_param_grads(grad_params)
            ctx.aot_saved = ()
            ctx.aot_bw_saved = ()
            ctx.aot_bw_tangents = ()
            ctx.aot_cut_tensors = ()
            ctx.outputs = ()
            ctx.bw_done = True
            return

        params = self._trainable_params()
        if not params:
            ctx.outputs = ()
            ctx.bw_done = True
            return

        if ctx.sac_consumed:
            rebuilt_leaves: list[Any] = []
            for orig_leaf, raw in zip(ctx.leaf_inputs, ctx.raw_inputs, strict=True):
                if isinstance(raw, torch.Tensor):
                    rebuilt_leaves.append(
                        raw.detach().requires_grad_(orig_leaf.requires_grad)
                    )
                else:
                    rebuilt_leaves.append(raw)
            ctx.leaf_inputs = tuple(rebuilt_leaves)
            ctx.outputs = _flatten_tensor_outputs(self._call_adapted(*ctx.leaf_inputs))
            ctx.sac_consumed = False

        outputs = self._materialize_for_backward(ctx)
        diff_pairs = [
            (out, go)
            for out, go in zip(outputs, grad_outputs, strict=True)
            if out.requires_grad and go is not None
        ]
        if diff_pairs:
            out_tensors = tuple(p[0] for p in diff_pairs)
            go_tensors = tuple(p[1] for p in diff_pairs)
            grad_params = torch.autograd.grad(
                outputs=out_tensors,
                inputs=params,
                grad_outputs=go_tensors,
                retain_graph=False,
                allow_unused=True,
            )
            for param, gp in zip(params, grad_params, strict=True):
                if gp is None:
                    continue
                if param.grad is None:
                    g_det = gp.detach()
                    param.grad = g_det if g_det.is_contiguous() else g_det.contiguous()
                else:
                    param.grad.add_(gp)

        ctx.outputs = ()
        ctx.bw_done = True

    def run_backward_combined(
        self,
        ctx: SplitBackwardContext,
        grad_outputs: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor | None, ...]:
        """Run combined `B_x + B_w` in a single fused backward pass."""
        if ctx.aot_graph is not None:
            aot_graph = ctx.aot_graph
            self._materialize_for_backward(ctx)
            tangents = self._prepare_tangents(aot_graph, grad_outputs)
            with torch.no_grad():
                bwd_res = aot_graph.bwd_combined_fn(*ctx.aot_saved, *tangents)
            grad_params = bwd_res[: aot_graph.num_params]
            flat_gx = bwd_res[aot_graph.num_params + aot_graph.num_buffers :]
            self._accumulate_param_grads(grad_params)
            grad_inputs: list[torch.Tensor | None] = [None] * len(ctx.leaf_inputs)
            for top_idx, flat_ti in enumerate(aot_graph.top_level_tensor_pos):
                if flat_ti is not None and flat_ti < len(flat_gx):
                    grad_inputs[top_idx] = flat_gx[flat_ti]
            ctx.aot_saved = ()
            ctx.aot_bw_saved = ()
            ctx.aot_bw_tangents = ()
            ctx.aot_cut_tensors = ()
            ctx.outputs = ()
            ctx.bx_done = True
            ctx.bw_done = True
            return tuple(grad_inputs)

        outputs = self._materialize_for_backward(ctx)
        params = self._trainable_params()
        req_input_indices = [
            idx
            for idx, inp in enumerate(ctx.leaf_inputs)
            if isinstance(inp, torch.Tensor) and inp.requires_grad
        ]
        diff_pairs = [
            (out, go)
            for out, go in zip(outputs, grad_outputs, strict=True)
            if out.requires_grad and go is not None
        ]
        grad_inputs = [None] * len(ctx.leaf_inputs)
        if diff_pairs and (req_input_indices or params):
            out_tensors = tuple(p[0] for p in diff_pairs)
            go_tensors = tuple(p[1] for p in diff_pairs)
            for idx in req_input_indices:
                ctx.leaf_inputs[idx].grad = None
            torch.autograd.backward(
                out_tensors,
                grad_tensors=go_tensors,
                retain_graph=False,
            )
            for idx in req_input_indices:
                grad_inputs[idx] = ctx.leaf_inputs[idx].grad

        ctx.outputs = ()
        ctx.bx_done = True
        ctx.bw_done = True
        return tuple(grad_inputs)


class AotBlockCompiler:
    """Compiles atomic blocks using Inductor / AOTInductor respecting explicit compile policy."""

    def __init__(self, policy: CompilePolicyConfig) -> None:
        self.policy = policy
        self._non_exportable = frozenset(policy.non_exportable_module_fqns)
        self._compiled_cache: dict[tuple[str, str], Callable[..., Any]] = {}

    def is_non_exportable(self, fqn: str, *, non_exportable: bool = False) -> bool:
        return bool(non_exportable or fqn in self._non_exportable)

    def compile_block(
        self,
        fqn: str,
        module: nn.Module,
        compile_mode: str,
        *,
        non_exportable: bool = False,
    ) -> Callable[..., Any]:
        """Return compiled callable for `module`, strictly honoring `compile_mode` without silent fallback."""
        if self.is_non_exportable(fqn, non_exportable=non_exportable) or compile_mode == "ExplicitPythonOp":
            return module

        cache_key = (fqn, compile_mode)
        if cache_key in self._compiled_cache:
            return self._compiled_cache[cache_key]

        if compile_mode not in _COMPILED_MODES:
            raise ValueError(f"Unsupported BlockCompileMode {compile_mode!r} for {fqn}.")

        _configure_inductor_runtime()
        # CUDA Graph capture is handled natively by `ep_plan_<hash>.so` at segment granularity;
        # Inductor fuses kernels inside each block and applies `AsyncEpOverlapPass` to both
        # forward and backward FX graphs without conflicting internal CUDA Graphs.
        compiled = torch.compile(
            module,
            backend=_make_ep_overlap_inductor_backend(compile_mode),
            dynamic=False,
        )
        self._compiled_cache[cache_key] = compiled
        return compiled

    def package_static_aoti_forward(
        self,
        fqn: str,
        module: nn.Module,
        sample_inputs: tuple[torch.Tensor, ...],
        output_dir: str | Path,
    ) -> Path:
        """Export and compile a static-shape module via AOTInductor into a `.pt2` native package."""
        out_path = Path(output_dir) / f"{fqn.replace('.', '_')}.pt2"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            ep = torch.export.export(module, sample_inputs)
            torch._inductor.aoti_compile_and_package(
                ep,
                package_path=str(out_path),
            )
        return out_path
