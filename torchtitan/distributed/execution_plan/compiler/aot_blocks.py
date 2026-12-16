# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Graph-level F / B_x / B_w block splitting and AOTInductor native block compilation.

Purpose and Design Rationale
----------------------------
Implements operator-agnostic Zero-Bubble `Forward` (`F`), `BackwardInput` (`B_x`), and
`BackwardWeight` (`B_w`) execution for arbitrary PyTorch modules (`nn.Linear`,
`torch._grouped_mm`, `torch._scaled_mm`, `Conv`, `RMSNorm`, custom `Attention`/`MoE`)
without monkey-patching individual module classes:
- ``SplitBlockRunner`` detaches block inputs into leaf tensors during `F` so PyTorch's
  reverse-mode autograd reachability engine computes strictly activation gradients in
  `B_x` (pruning all `dW` GEMMs and `AccumulateGrad` ops) and strictly weight gradients
  in `B_w` (pruning all `dX` GEMMs and freeing saved tensors immediately after `B_w`).
- Supports selective activation checkpointing (`remat_mode` in `{"none", "full",
  "attn_only", "ffn_only"}`) and explicit `non_exportable` module declarations.
- ``AotBlockCompiler`` compiles static blocks with ``torch.compile(..., backend="inductor")``
  or packages static AOTInductor artifacts via ``torch._inductor.aoti_compile_and_package``
  according to ``CompilePolicyConfig``, failing loudly if a non-excluded block violates
  compilation invariants.

Academic Background and Formal Definitions
------------------------------------------
- **Operator-Agnostic `F / B_x / B_w` Decomposition**: Given a differentiable block
  `y = f(x; theta)`, reverse-mode differentiation yields two independent vector-Jacobian
  products: `g_x = (df/dx)^T g_y` (`B_x`, on the pipeline critical path) and
  `g_theta = (df/dtheta)^T g_y` (`B_w`, deferrable into pipeline bubbles). When
  ``defer_linear_bw=True``, a model-agnostic ``TorchFunctionMode`` intercepts
  ``F.linear`` so `B_x` performs a single non-retained backward pass computing all
  activation gradients (`dX = dY W`) and non-Linear parameter gradients while enqueuing
  `(weight, bias, x, dY)` tuples; `B_w` then executes strictly the deferred weight GEMMs
  (`dW = dY^T X`), achieving exact `1.0x`-FLOP decomposition and immediate autograd-graph
  reclamation across unmodified HuggingFace modules. For selective checkpointing or
  FSDP2-wrapped modules, `SplitBlockRunner` uses PyTorch's reachability splitting via
  `autograd.grad(y, x, ...)` and `autograd.grad(y, theta, ...)`.

Public API Overview
-------------------
- ``SplitBackwardContext``: Holds detached leaf inputs, outputs, and recompute metadata
  between `F`, `B_x`, and `B_w` for one `(unit_id, microbatch)` invocation.
- ``SplitBlockRunner``: Executable wrapper providing ``run_forward(...)``,
  ``run_backward_input(...)``, ``run_backward_weight(...)``, and
  ``run_backward_combined(...)``.
- ``AotBlockCompiler``: Compiles captured ``nn.Module`` blocks according to
  ``BlockCompileMode`` and ``CompilePolicyConfig``.

Example
-------
>>> import torch, torch.nn as nn
>>> from torchtitan.distributed.execution_plan.compiler.aot_blocks import SplitBlockRunner
>>> lin = nn.Linear(8, 8)
>>> runner = SplitBlockRunner(lin, remat_mode="none")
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
"""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.overrides import TorchFunctionMode
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint as activation_checkpoint,
    create_selective_checkpoint_contexts,
)

from torchtitan.distributed.execution_plan.config import CompilePolicyConfig

_VALID_REMAT_MODES = frozenset({"none", "full", "attn_only", "ffn_only"})


class _DeferLinearWeightGrad(torch.autograd.Function):
    """Exact 1.0x-FLOP linear autograd split: computes `dX` in `B_x` and defers `dW`/`dBias` to `B_w`."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: nn.Parameter,
        bias: nn.Parameter | None,
        queue: list[tuple[nn.Parameter | None, nn.Parameter | None, torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.weight_ref = weight
        ctx.bias_ref = bias
        ctx.queue = queue
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None]:
        x, weight = ctx.saved_tensors
        grad_input: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            w_eff = weight.to(grad_output.dtype) if weight.dtype != grad_output.dtype else weight
            grad_input = grad_output.matmul(w_eff)
        w_target = ctx.weight_ref if ctx.needs_input_grad[1] else None
        b_target = ctx.bias_ref if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        if w_target is not None or b_target is not None:
            ctx.queue.append((w_target, b_target, x.detach(), grad_output.detach()))
        return grad_input, None, None, None


class _DeferLinearWeightGradMode(TorchFunctionMode):
    """Model-agnostic `TorchFunctionMode` redirecting `F.linear` to `_DeferLinearWeightGrad`."""

    def __init__(
        self,
        queue: list[tuple[nn.Parameter | None, nn.Parameter | None, torch.Tensor, torch.Tensor]],
    ) -> None:
        self._queue = queue

    def __torch_function__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func is F.linear and torch.is_grad_enabled():
            kw = kwargs or {}
            x = args[0] if len(args) > 0 else kw.get("input")
            weight = args[1] if len(args) > 1 else kw.get("weight")
            bias = args[2] if len(args) > 2 else kw.get("bias")
            if (
                isinstance(x, torch.Tensor)
                and isinstance(weight, nn.Parameter)
                and weight.requires_grad
                and (bias is None or isinstance(bias, nn.Parameter))
            ):
                return _DeferLinearWeightGrad.apply(x, weight, bias, self._queue)
        return func(*args, **(kwargs or {}))


@dataclass(slots=True)
class SplitBackwardContext:
    """Autograd bridge connecting `F`, `B_x`, and `B_w` for one block invocation."""

    leaf_inputs: tuple[Any, ...]
    raw_inputs: tuple[Any, ...]
    outputs: tuple[torch.Tensor, ...]
    remat_mode: str
    bx_done: bool = False
    bw_done: bool = False
    sac_consumed: bool = False
    deferred_linear_bw: bool = False
    pending_linear_bws: list[
        tuple[nn.Parameter | None, nn.Parameter | None, torch.Tensor, torch.Tensor]
    ] = field(default_factory=list)


def _flatten_tensor_outputs(raw: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(raw, torch.Tensor):
        return (raw,)
    if isinstance(raw, (tuple, list)):
        out = tuple(t for t in raw if isinstance(t, torch.Tensor))
        if out:
            return out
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


class SplitBlockRunner:
    """Operator-agnostic `F / B_x / B_w` runner with optional selective activation remat."""

    def __init__(
        self,
        module: nn.Module,
        *,
        remat_mode: str = "none",
        compiled_callable: Callable[..., Any] | None = None,
        call_adapter: Any | None = None,
        diff_input_mask: tuple[bool, ...] | None = None,
        defer_linear_bw: bool = False,
    ) -> None:
        if remat_mode not in _VALID_REMAT_MODES:
            raise ValueError(
                f"Unsupported remat_mode {remat_mode!r}; expected one of {sorted(_VALID_REMAT_MODES)}."
            )
        self.module = module
        self.remat_mode = remat_mode
        self._callable: Callable[..., Any] = compiled_callable if compiled_callable is not None else module
        self._call_adapter = call_adapter
        self._diff_input_mask = diff_input_mask
        self._defer_linear_bw: bool = (
            bool(defer_linear_bw)
            and (compiled_callable is None or compiled_callable is module)
            and not isinstance(module, FSDPModule)
            and remat_mode in ("none", "full")
        )

    def _trainable_params(self) -> tuple[nn.Parameter, ...]:
        return tuple(p for p in self.module.parameters() if p.requires_grad)

    def _call_adapted(self, *args: Any) -> Any:
        if self._call_adapter is not None:
            return self._call_adapter.invoke(self._callable, args)
        return self._callable(*args)

    def _invoke_module(
        self,
        args: tuple[Any, ...],
        pending_linear_bws: list[
            tuple[nn.Parameter | None, nn.Parameter | None, torch.Tensor, torch.Tensor]
        ]
        | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if self.remat_mode in ("attn_only", "ffn_only"):
            if isinstance(self.module, FSDPModule):
                # Keep FSDP2 AllGather outside the SAC region so recomputed tensor shapes match.
                self.module.unshard()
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
        mode_ctx = (
            _DeferLinearWeightGradMode(pending_linear_bws)
            if (pending_linear_bws is not None and self._defer_linear_bw)
            else nullcontext()
        )
        with mode_ctx:
            raw = self._call_adapted(*args)
        return _flatten_tensor_outputs(raw)

    def run_forward(
        self,
        inputs: tuple[Any, ...],
        *,
        is_recompute: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], SplitBackwardContext]:
        """Run `Forward` (`F`), detaching leaf inputs for clean `B_x` / `B_w` graph splitting."""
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

        if self.remat_mode == "full" and not is_recompute:
            with torch.no_grad():
                outputs = self._invoke_module(raw_tuple)
            detached_outs = tuple(t.detach() for t in outputs)
            ctx = SplitBackwardContext(
                leaf_inputs=leaf_tuple,
                raw_inputs=raw_tuple,
                outputs=detached_outs,
                remat_mode="full",
                deferred_linear_bw=self._defer_linear_bw,
            )
            return detached_outs, ctx

        pending_bws: list[
            tuple[nn.Parameter | None, nn.Parameter | None, torch.Tensor, torch.Tensor]
        ] = []
        outputs = self._invoke_module(leaf_tuple, pending_linear_bws=pending_bws)
        ctx = SplitBackwardContext(
            leaf_inputs=leaf_tuple,
            raw_inputs=raw_tuple,
            outputs=outputs,
            remat_mode="none" if is_recompute else self.remat_mode,
            deferred_linear_bw=self._defer_linear_bw,
            pending_linear_bws=pending_bws,
        )
        return tuple(t.detach() for t in outputs), ctx

    def _materialize_for_backward(self, ctx: SplitBackwardContext) -> tuple[torch.Tensor, ...]:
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
            ctx.pending_linear_bws.clear()
            ctx.outputs = self._invoke_module(
                ctx.leaf_inputs,
                pending_linear_bws=ctx.pending_linear_bws if ctx.deferred_linear_bw else None,
            )
            ctx.remat_mode = "none"
        return ctx.outputs

    def run_backward_input(
        self,
        ctx: SplitBackwardContext,
        grad_outputs: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor | None, ...]:
        """Run `BackwardInput` (`B_x`), computing only input gradients while deferring `B_w`."""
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
        grad_inputs: list[torch.Tensor | None] = [None] * len(ctx.leaf_inputs)

        if ctx.deferred_linear_bw:
            # 1.0x-FLOP exact Zero-Bubble split: run one non-retained backward pass that computes
            # all dX and non-Linear gradients, defers Linear dW/dBias to `ctx.pending_linear_bws`,
            # and frees the entire autograd graph immediately.
            if diff_pairs and (req_input_indices or has_params):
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
            if not ctx.pending_linear_bws:
                ctx.bw_done = True
            return tuple(grad_inputs)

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
        if ctx.deferred_linear_bw:
            with torch.no_grad():
                for weight, bias, x, go in ctx.pending_linear_bws:
                    go_2d = go.reshape(-1, go.shape[-1])
                    if weight is not None:
                        x_2d = x.reshape(-1, x.shape[-1])
                        if x_2d.dtype != go_2d.dtype:
                            x_2d = x_2d.to(go_2d.dtype)
                        dw = go_2d.transpose(0, 1).matmul(x_2d)
                        if dw.dtype != weight.dtype:
                            dw = dw.to(weight.dtype)
                        if weight.grad is None:
                            weight.grad = dw
                        else:
                            weight.grad.add_(dw)
                    if bias is not None:
                        db = go_2d.sum(dim=0)
                        if db.dtype != bias.dtype:
                            db = db.to(bias.dtype)
                        if bias.grad is None:
                            bias.grad = db
                        else:
                            bias.grad.add_(db)
            ctx.pending_linear_bws.clear()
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
            if isinstance(self.module, FSDPModule):
                torch.autograd.backward(
                    out_tensors,
                    grad_tensors=go_tensors,
                    inputs=params,
                    retain_graph=False,
                )
            else:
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
                        param.grad = gp.detach().clone()
                    else:
                        param.grad.add_(gp)

        ctx.outputs = ()
        ctx.bw_done = True

    def run_backward_combined(
        self,
        ctx: SplitBackwardContext,
        grad_outputs: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor | None, ...]:
        """Run combined `B_x + B_w` in a single autograd pass (for non-split blocks)."""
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
        grad_inputs: list[torch.Tensor | None] = [None] * len(ctx.leaf_inputs)
        if diff_pairs and (req_input_indices or params):
            out_tensors = tuple(p[0] for p in diff_pairs)
            go_tensors = tuple(p[1] for p in diff_pairs)
            if isinstance(self.module, FSDPModule) and ctx.remat_mode in ("attn_only", "ffn_only"):
                self.module.unshard()
            for idx in req_input_indices:
                ctx.leaf_inputs[idx].grad = None
            torch.autograd.backward(
                out_tensors,
                grad_tensors=go_tensors,
                retain_graph=False,
            )
            for idx in req_input_indices:
                grad_inputs[idx] = ctx.leaf_inputs[idx].grad

        if ctx.deferred_linear_bw and ctx.pending_linear_bws:
            self.run_backward_weight(ctx, grad_outputs)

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

    def compile_block(
        self,
        fqn: str,
        module: nn.Module,
        compile_mode: str,
        *,
        non_exportable: bool = False,
    ) -> Callable[..., Any]:
        """Return compiled callable for `module`, strictly honoring `compile_mode` without silent fallback."""
        if non_exportable or fqn in self._non_exportable or compile_mode == "ExplicitPythonOp":
            return module

        cache_key = (fqn, compile_mode)
        if cache_key in self._compiled_cache:
            return self._compiled_cache[cache_key]

        if compile_mode in ("AotInductorCudaGraph", "AotInductorEager", "FusedKernelVariant"):
            # Multi-layer Transformer models instantiate dozens of structurally identical blocks
            # with distinct layer_idx attributes; raise Dynamo's cache limit so every layer compiles,
            # and disable donated-buffer mutation so split B_x/B_w (retain_graph=True) stays valid.
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                torch._dynamo.config.cache_size_limit = max(
                    int(torch._dynamo.config.cache_size_limit), 256
                )
            if hasattr(torch, "_functorch") and hasattr(torch._functorch, "config"):
                torch._functorch.config.donated_buffer = False
        if compile_mode == "AotInductorCudaGraph":
            # CUDA Graph capture is handled natively by plan_<hash>.so at segment granularity;
            # Inductor fuses kernels inside each block without conflicting internal CUDA Graphs.
            compiled = torch.compile(module, backend="inductor", mode="default")
        elif compile_mode == "AotInductorEager":
            compiled = torch.compile(module, backend="inductor", mode="default")
        elif compile_mode == "FusedKernelVariant":
            compiled = torch.compile(module, backend="inductor", mode="max-autotune-no-cudagraphs")
        else:
            raise ValueError(f"Unsupported BlockCompileMode {compile_mode!r} for {fqn}.")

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
