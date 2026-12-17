# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Two-stage kernel override registry with live empirical A/B autotuning.

Purpose and Design Rationale
----------------------------
Establishes a clean, non-invasive Stage-1 -> Stage-2 optimization workflow:

- **Stage 1 (Zero-Touch Automatic Optimization)**:
  The system applies automatic kernel fusion (TorchInductor with epilogue fusion,
  vectorized 3D ``torch._grouped_mm`` experts, and chunked cross-entropy) alongside
  global distributed planning.
- **Stage 2 (Surgical Manual Kernel Refinement without Modifying Model Source)**:
  Users inspect the Stage-1 ``OptimizationReport``, implement or import a specialized
  kernel (Triton, TileLang, CUTLASS, DeepGEMM, FlashAttention-3, Liger, or a pure
  C++/CUDA ``EpNativeOpFn`` callback), and register it via ``@register_kernel(...)``
  or ``KernelRegistry.register(...)`` matching by declarative ``ComponentRole`` or
  structural predicate. When ``autotune_against_default=True``, the registry
  micro-benchmarks the candidate against the Stage-1 default on live hardware and
  retains whichever achieves lower latency.

Because the distributed planner's oracle re-probes the active module after kernel
substitution, Stage-2 kernel speedups automatically trigger re-balanced pipeline,
sharding, and recomputation schedules with zero manual parallel retuning.

Public API Overview
-------------------
- ``KernelOverride``: Immutable descriptor for one pluggable kernel implementation.
- ``KernelBenchmarkResult``: Empirical A/B timing comparison between Stage-1 default
  and a Stage-2 candidate kernel.
- ``KernelRegistry``: Open-Closed registry managing kernel overrides and A/B selection.
- ``get_default_kernel_registry``: Return the process-global default ``KernelRegistry``.
- ``register_kernel``: Decorator registering a kernel factory on a ``KernelRegistry``.
- ``fused_chunked_cross_entropy``: Memory-efficient chunked LM-head + cross-entropy
  avoiding giant ``[B*S, V]`` FP32 logits materialization.

Example
-------
>>> import torch, torch.nn as nn
>>> from torchtitan.distributed.execution_plan.annotations import ComponentRole, mark_component
>>> from torchtitan.distributed.execution_plan.compiler.kernel_registry import KernelRegistry
>>> reg = KernelRegistry()
>>> @reg.register_kernel(name="fast_mlp", role=ComponentRole.DENSE_BLOCK, autotune_against_default=False)
... def _wrap_mlp(mod: nn.Module) -> nn.Module:
...     return mod
>>> net = nn.Sequential(mark_component(nn.Linear(8, 8), role=ComponentRole.DENSE_BLOCK))
>>> results = reg.apply(net)
>>> len(results) == 1 and results[0].selected == "fast_mlp"
True
"""

from collections.abc import Callable
from dataclasses import dataclass
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.annotations import (
    ComponentRole,
    get_component_spec,
)
from torchtitan.distributed.execution_plan.compiler.fused_moe_ops import (
    fused_ce_chunk_grad_inplace,
    fused_ce_chunk_loss_and_grad_inplace,
    fused_ce_chunk_loss_sum,
)


@dataclass(frozen=True, slots=True)
class KernelOverride:
    """Immutable registration entry for a Stage-2 custom kernel or operator backend."""

    name: str
    factory: Callable[[nn.Module], nn.Module]
    role: ComponentRole | None = None
    matcher: Callable[[nn.Module], bool] | None = None
    priority: int = 0
    autotune_against_default: bool = True
    native_op_fn: Any | None = None

    def matches(self, module: nn.Module) -> bool:
        """Return True if this override applies to ``module``."""
        if self.role is not None:
            spec = get_component_spec(module)
            if spec is None or spec.role != self.role:
                return False
        if self.matcher is not None:
            return bool(self.matcher(module))
        return self.role is not None


@dataclass(frozen=True, slots=True)
class KernelBenchmarkResult:
    """Empirical A/B comparison record produced when applying a ``KernelOverride``."""

    module_fqn: str
    override_name: str
    default_us: float | None
    override_us: float | None
    selected: str
    speedup: float


def _has_meta_tensors(module: nn.Module) -> bool:
    for p in module.parameters():
        if p.is_meta:
            return True
    for b in module.buffers():
        if b.is_meta:
            return True
    return False


def _benchmark_module_us(
    module: nn.Module,
    sample_args: tuple[Any, ...],
    sample_kwargs: dict[str, Any],
    *,
    warmup: int = 2,
    iters: int = 5,
) -> float:
    """Measure median forward latency (microseconds) on CUDA events or CPU perf_counter."""
    is_cuda = any(
        isinstance(t, torch.Tensor) and t.is_cuda
        for t in (*sample_args, *sample_kwargs.values())
    )
    if not is_cuda:
        for p in module.parameters():
            if p.is_cuda:
                is_cuda = True
                break

    with torch.no_grad():
        for _ in range(max(1, warmup)):
            _ = module(*sample_args, **sample_kwargs)
        if is_cuda:
            torch.cuda.synchronize()
            times_us: list[float] = []
            for _ in range(max(1, iters)):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                _ = module(*sample_args, **sample_kwargs)
                ev1.record()
                torch.cuda.synchronize()
                times_us.append(float(ev0.elapsed_time(ev1)) * 1000.0)
        else:
            times_us = []
            for _ in range(max(1, iters)):
                t0 = time.perf_counter()
                _ = module(*sample_args, **sample_kwargs)
                times_us.append((time.perf_counter() - t0) * 1e6)

    times_us.sort()
    return times_us[len(times_us) // 2]


class KernelRegistry:
    """Open-Closed registry of pluggable Stage-2 kernel overrides with A/B autotuning."""

    def __init__(self) -> None:
        self._overrides: list[KernelOverride] = []

    def register(self, override: KernelOverride) -> KernelOverride:
        """Register ``override`` (replacing any existing override with the same name)."""
        self._overrides = [o for o in self._overrides if o.name != override.name]
        self._overrides.append(override)
        self._overrides.sort(key=lambda o: (-o.priority, o.name))
        return override

    def register_kernel(
        self,
        *,
        name: str,
        role: ComponentRole | None = None,
        matcher: Callable[[nn.Module], bool] | None = None,
        priority: int = 0,
        autotune_against_default: bool = True,
        native_op_fn: Any | None = None,
    ) -> Callable[[Callable[[nn.Module], nn.Module]], Callable[[nn.Module], nn.Module]]:
        """Decorator registering a factory ``(orig_module) -> replacement_module``."""
        if role is None and matcher is None:
            raise ValueError("register_kernel requires at least one of `role` or `matcher`.")

        def _decorator(
            factory: Callable[[nn.Module], nn.Module],
        ) -> Callable[[nn.Module], nn.Module]:
            self.register(
                KernelOverride(
                    name=name,
                    factory=factory,
                    role=role,
                    matcher=matcher,
                    priority=priority,
                    autotune_against_default=autotune_against_default,
                    native_op_fn=native_op_fn,
                )
            )
            return factory

        return _decorator

    def unregister(self, name: str) -> bool:
        """Remove an override by name; returns True if found and removed."""
        before = len(self._overrides)
        self._overrides = [o for o in self._overrides if o.name != name]
        return len(self._overrides) < before

    def clear(self) -> None:
        """Remove all registered overrides."""
        self._overrides.clear()

    def list_overrides(self) -> tuple[KernelOverride, ...]:
        """Return all registered overrides ordered by descending priority."""
        return tuple(self._overrides)

    def resolve(
        self,
        module: nn.Module,
        *,
        forced_name: str | None = None,
    ) -> KernelOverride | None:
        """Return the highest-priority matching ``KernelOverride`` (or forced name)."""
        if forced_name is not None:
            for ov in self._overrides:
                if ov.name == forced_name:
                    return ov
            raise KeyError(f"Forced kernel override {forced_name!r} is not registered.")
        for ov in self._overrides:
            if ov.matches(module):
                return ov
        return None

    def apply(
        self,
        model: nn.Module,
        *,
        sample_inputs_by_fqn: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] | None = None,
        forced_by_fqn: dict[str, str] | None = None,
        dry_run: bool = False,
    ) -> list[KernelBenchmarkResult]:
        """Apply matching registered overrides to ``model`` in-place with optional A/B timing.

        Parameters
        ----------
        model:
            Root model whose submodules are inspected and replaced in-place.
        sample_inputs_by_fqn:
            Optional mapping ``fqn -> (args, kwargs)`` enabling live A/B micro-benchmarking
            when an override has ``autotune_against_default=True``.
        forced_by_fqn:
            Optional mapping ``fqn -> override_name`` from ``PlanConstraints`` pinning a
            specific registered override on matching submodules.
        dry_run:
            When True, evaluate matches and timings without mutating ``model``.
        """
        if not self._overrides:
            return []

        results: list[KernelBenchmarkResult] = []
        # Collect targets first so tree replacement never mutates live iteration.
        targets: list[tuple[nn.Module, str, str, nn.Module, KernelOverride, bool]] = []
        for parent_fqn, parent in model.named_modules():
            for child_name, child in parent.named_children():
                child_fqn = f"{parent_fqn}.{child_name}" if parent_fqn else child_name
                forced = forced_by_fqn.get(child_fqn) if forced_by_fqn else None
                ov = self.resolve(child, forced_name=forced)
                if ov is not None:
                    targets.append((parent, child_name, child_fqn, child, ov, forced is not None))

        for parent, child_name, child_fqn, orig_mod, ov, is_forced in targets:
            cand_mod = ov.factory(orig_mod)
            # Preserve any declarative component annotation attached to the original module.
            orig_spec = get_component_spec(orig_mod)
            if orig_spec is not None and get_component_spec(cand_mod) is None:
                setattr(cand_mod, "_ep_component_spec", orig_spec)
            if ov.native_op_fn is not None:
                setattr(cand_mod, "_ep_native_op_fn", ov.native_op_fn)

            default_us: float | None = None
            override_us: float | None = None
            use_override = True
            speedup = 1.0

            sample = sample_inputs_by_fqn.get(child_fqn) if sample_inputs_by_fqn else None
            if (
                not is_forced
                and ov.autotune_against_default
                and sample is not None
                and not _has_meta_tensors(orig_mod)
                and not _has_meta_tensors(cand_mod)
            ):
                s_args, s_kwargs = sample
                default_us = _benchmark_module_us(orig_mod, s_args, s_kwargs)
                override_us = _benchmark_module_us(cand_mod, s_args, s_kwargs)
                speedup = default_us / max(override_us, 1e-6)
                use_override = override_us < default_us

            selected = ov.name if use_override else "default"
            if not dry_run and use_override:
                setattr(cand_mod, "_ep_kernel_backend", ov.name)
                setattr(parent, child_name, cand_mod)
            elif not dry_run:
                setattr(orig_mod, "_ep_kernel_backend", "default")

            results.append(
                KernelBenchmarkResult(
                    module_fqn=child_fqn,
                    override_name=ov.name,
                    default_us=default_us,
                    override_us=override_us,
                    selected=selected,
                    speedup=speedup,
                )
            )

        return results


_DEFAULT_KERNEL_REGISTRY = KernelRegistry()


def get_default_kernel_registry() -> KernelRegistry:
    """Return the process-global default ``KernelRegistry``."""
    return _DEFAULT_KERNEL_REGISTRY


def register_kernel(
    *,
    name: str,
    role: ComponentRole | None = None,
    matcher: Callable[[nn.Module], bool] | None = None,
    priority: int = 0,
    autotune_against_default: bool = True,
    native_op_fn: Any | None = None,
    registry: KernelRegistry | None = None,
) -> Callable[[Callable[[nn.Module], nn.Module]], Callable[[nn.Module], nn.Module]]:
    """Register a Stage-2 custom kernel factory on the default (or supplied) ``KernelRegistry``."""
    target = registry if registry is not None else _DEFAULT_KERNEL_REGISTRY
    return target.register_kernel(
        name=name,
        role=role,
        matcher=matcher,
        priority=priority,
        autotune_against_default=autotune_against_default,
        native_op_fn=native_op_fn,
    )


def chunked_linear_cross_entropy_forward_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    chunk_size: int = 2048,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, int]:
    """Compute exact chunked LM-head + mean cross-entropy loss without materializing ``[N, V]``."""
    h_2d = hidden.reshape(-1, hidden.shape[-1])
    t_1d = targets.reshape(-1)
    n_tok = int(h_2d.shape[0])
    valid_count = int((t_1d != ignore_index).sum().item())
    if n_tok == 0 or valid_count == 0:
        return hidden.new_zeros((), dtype=torch.float32), 0

    total_loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        logits_c = F.linear(h_2d[start:end], weight, bias)
        total_loss = total_loss + fused_ce_chunk_loss_sum(
            logits_c,
            t_1d[start:end],
            ignore_index=ignore_index,
        )
    return total_loss / float(valid_count), valid_count


def chunked_linear_cross_entropy_backward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    chunk_size: int = 2048,
    ignore_index: int = -100,
    valid_count: int | None = None,
    need_grad_h: bool = True,
    need_grad_w: bool = True,
    need_grad_b: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute exact chunked gradients ``(grad_hidden, grad_weight, grad_bias)``."""
    h_2d = hidden.reshape(-1, hidden.shape[-1])
    t_1d = targets.reshape(-1)
    n_tok = int(h_2d.shape[0])
    if valid_count is None:
        valid_count = int((t_1d != ignore_index).sum().item())

    grad_h = torch.zeros_like(h_2d) if need_grad_h else None
    grad_w = torch.zeros_like(weight) if need_grad_w else None
    grad_b = torch.zeros_like(bias) if (need_grad_b and bias is not None) else None
    if n_tok == 0 or valid_count == 0:
        return (
            grad_h.reshape(hidden.shape) if grad_h is not None else None,
            grad_w,
            grad_b,
        )

    scale = grad_out.to(dtype=torch.float32) / float(valid_count)
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        h_c = h_2d[start:end]
        t_c = t_1d[start:end]
        logits_c = F.linear(h_c, weight, bias)
        grad_logits_c = fused_ce_chunk_grad_inplace(
            logits_c,
            t_c,
            scale,
            ignore_index=ignore_index,
        )
        if grad_h is not None:
            grad_h[start:end] = grad_logits_c @ weight
        if grad_w is not None:
            grad_w.addmm_(grad_logits_c.t(), h_c)
        if grad_b is not None:
            grad_b.add_(grad_logits_c.sum(dim=0))

    return (
        grad_h.reshape(hidden.shape) if grad_h is not None else None,
        grad_w,
        grad_b,
    )


def chunked_linear_cross_entropy_fwd_bwd(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    chunk_size: int = 2048,
    ignore_index: int = -100,
    need_grad_h: bool = True,
    need_grad_w: bool = True,
    need_grad_b: bool = False,
) -> tuple[
    torch.Tensor,
    int,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Single-pass chunked LM-head + cross-entropy computing loss and gradients without recompute."""
    h_2d = hidden.reshape(-1, hidden.shape[-1])
    t_1d = targets.reshape(-1)
    n_tok = int(h_2d.shape[0])
    valid_count = int((t_1d != ignore_index).sum().item())

    grad_h = torch.zeros_like(h_2d) if need_grad_h else None
    grad_w = torch.zeros_like(weight) if need_grad_w else None
    grad_b = torch.zeros_like(bias) if (need_grad_b and bias is not None) else None
    if n_tok == 0 or valid_count == 0:
        return (
            hidden.new_zeros((), dtype=torch.float32),
            0,
            grad_h.reshape(hidden.shape) if grad_h is not None else None,
            grad_w,
            grad_b,
        )

    total_loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
    scale = grad_out.to(dtype=torch.float32) / float(valid_count)
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        h_c = h_2d[start:end]
        t_c = t_1d[start:end]
        logits_c = F.linear(h_c, weight, bias)
        loss_c, grad_logits_c = fused_ce_chunk_loss_and_grad_inplace(
            logits_c,
            t_c,
            scale,
            ignore_index=ignore_index,
        )
        total_loss = total_loss + loss_c
        if grad_h is not None:
            grad_h[start:end] = grad_logits_c @ weight
        if grad_w is not None:
            grad_w.addmm_(grad_logits_c.t(), h_c)
        if grad_b is not None:
            grad_b.add_(grad_logits_c.sum(dim=0))

    return (
        total_loss / float(valid_count),
        valid_count,
        grad_h.reshape(hidden.shape) if grad_h is not None else None,
        grad_w,
        grad_b,
    )


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Exact chunked LM-head projection + cross-entropy avoiding ``[N, V]`` FP32 peaks."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        loss, valid_count = chunked_linear_cross_entropy_forward_loss(
            hidden,
            weight,
            targets,
            bias=bias,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
        )
        ctx.save_for_backward(
            hidden,
            weight,
            targets,
            bias if bias is not None else hidden.new_empty(0),
        )
        ctx.has_bias = bias is not None
        ctx.chunk_size = int(chunk_size)
        ctx.ignore_index = int(ignore_index)
        ctx.valid_count = valid_count
        return loss

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        hidden, weight, targets, bias_tok = ctx.saved_tensors
        bias = bias_tok if ctx.has_bias else None
        grad_h, grad_w, grad_b = chunked_linear_cross_entropy_backward(
            hidden,
            weight,
            targets,
            grad_out,
            bias=bias,
            chunk_size=ctx.chunk_size,
            ignore_index=ctx.ignore_index,
            valid_count=ctx.valid_count,
            need_grad_h=bool(ctx.needs_input_grad[0]),
            need_grad_w=bool(ctx.needs_input_grad[1]),
            need_grad_b=bool(ctx.has_bias and ctx.needs_input_grad[2]),
        )
        return grad_h, grad_w, grad_b, None, None, None


def fused_chunked_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    chunk_size: int = 2048,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute exact LM-head projection and mean cross-entropy without ``[N, V]`` FP32 spikes."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}.")
    return _ChunkedLinearCrossEntropyFn.apply(
        hidden_states,
        lm_head_weight,
        bias,
        targets,
        int(chunk_size),
        int(ignore_index),
    )


@dataclass(frozen=True, slots=True)
class ChunkedCrossEntropyLoss:
    """Declarative fused LM-head + chunked cross-entropy loss descriptor.

    Pass an instance as ``loss_fn`` to ``ExecutionPlanEngineBridge.train_step(...)`` to
    fuse the terminal ``nn.Linear`` LM head directly with chunked cross-entropy --
    eliminating giant ``[B*S, V]`` FP32 logits and grad-logits HBM spikes while keeping
    exact gradients and full compatibility with ZeRO-3, CPU offload, and Zero-Bubble
    schedules. When called directly on materialized logits, falls back to standard
    ``F.cross_entropy``.
    """

    chunk_size: int = 1024
    ignore_index: int = -100

    def __call__(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=self.ignore_index,
        )
