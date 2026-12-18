# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Declarative component-aware mixed-precision policy and opt-in Hopper/Blackwell FP8.

Purpose and Design Rationale
----------------------------
Enforces TorchTitan's lossless-by-default contract while providing an expressive,
component-aware declarative ``PrecisionPolicy`` matching frontier LLM training recipes
(DeepSeek-V3 / V4, Qwen, Mistral, Kimi):

- **Lossless by Default**: The compiler NEVER silently lowers precision. Low-precision
  execution activates ONLY when the user explicitly supplies a ``PrecisionPolicy`` (e.g.
  ``PrecisionPolicy.deepseek_v3_fp8()`` or ``PrecisionPolicy.moe_experts_fp8()``) or calls
  ``apply_selective_low_precision(...)``.
- **Component-Aware Rules**: Rules target semantic ``ComponentRole``s (resolved via
  ``ComponentMatcherRegistry`` -- honoring user ``@component`` / ``mark_component``
  annotations as well as structural auto-detection on unmodified HF/TorchTitan models),
  FQN glob patterns, or custom predicates:
  - ``PrecisionMode.FP32``: Protects numerically sensitive components such as MoE routers
    (``ComponentRole.MOE_ROUTER``) by promoting direct router weights to FP32 and upcasting
    router inputs via a zero-FQN-mutation pre-hook so logits, softmax, and top-k execute in
    exact FP32 without altering ``state_dict`` keys or DCP checkpoints.
  - ``PrecisionMode.FP8_ROWWISE``: Hopper/Blackwell SM90 dynamic per-row FP8 E4M3 via
    ``torch._scaled_mm`` / ``torch._scaled_grouped_mm`` with single-pass Triton quantization.
  - ``PrecisionMode.FP8_BLOCKWISE``: DeepSeek-V3 style ``BlockWise1x128`` activation x
    ``BlockWise128x128`` weight FP8 E4M3 routed through ``DeepGEMM`` (when installed) or
    PyTorch 2.14 native ``F.scaled_mm`` / ``F.scaled_grouped_mm``.
  - ``PrecisionMode.BF16``: Protects attention, embeddings, and LM-head in lossless BF16.

Public API Overview
-------------------
- ``PrecisionMode``: ``BF16``, ``FP32``, ``FP8_ROWWISE``, ``FP8_BLOCKWISE``.
- ``PrecisionRule``: Immutable rule binding a role/glob/predicate to a ``PrecisionMode``.
- ``PrecisionPolicy``: Declarative policy with built-in industry presets
  (``bf16()``, ``moe_experts_fp8()``, ``deepseek_v3_fp8()``) and ``apply(model)``.
- ``PrecisionPolicyReport``: Summary of modules converted to FP8 / promoted to FP32 /
  kept in BF16.
- ``LowPrecisionSpec`` / ``Fp8Linear`` / ``apply_selective_low_precision``.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from fnmatch import fnmatchcase
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.annotations import (
    ComponentMatcherRegistry,
    ComponentRole,
    build_default_component_registry,
)
from torchtitan.distributed.execution_plan.compiler.kernel_backends import (
    dispatch_fp8_linear,
)
from torchtitan.distributed.execution_plan.parallel.ep import (
    LocalGrouped3dExpertsShard,
    ShardedGrouped3dExperts,
    is_3d_gated_experts_module,
)
from torchtitan.distributed.execution_plan.parallel.ep_ops import get_ep_op_registry

_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0


class PrecisionMode(str, Enum):
    """Canonical per-component compute precision modes."""

    BF16 = "bf16"
    FP32 = "fp32"
    FP8_ROWWISE = "fp8_e4m3_rowwise"
    FP8_BLOCKWISE = "fp8_e4m3_blockwise"

    @property
    def is_fp8(self) -> bool:
        return self in (PrecisionMode.FP8_ROWWISE, PrecisionMode.FP8_BLOCKWISE)

    @property
    def is_blockwise(self) -> bool:
        return self == PrecisionMode.FP8_BLOCKWISE


@dataclass(frozen=True, slots=True)
class PrecisionRule:
    """Declarative rule mapping matching components/submodules to a ``PrecisionMode``."""

    mode: PrecisionMode
    role: ComponentRole | None = None
    fqn_pattern: str | None = None
    predicate: Callable[[str, nn.Module], bool] | None = None

    def __post_init__(self) -> None:
        if self.role is None and self.fqn_pattern is None and self.predicate is None:
            raise ValueError(
                "PrecisionRule requires at least one of `role`, `fqn_pattern`, or `predicate`."
            )

    def matches(
        self,
        fqn: str,
        module: nn.Module,
        resolved_role: ComponentRole | None,
    ) -> bool:
        if self.role is not None and resolved_role != self.role:
            return False
        if self.fqn_pattern is not None and not fnmatchcase(fqn, self.fqn_pattern):
            return False
        if self.predicate is not None and not bool(self.predicate(fqn, module)):
            return False
        return True


@dataclass(frozen=True, slots=True)
class PrecisionPolicyReport:
    """Audit record returned by ``PrecisionPolicy.apply(...)``."""

    policy_name: str
    default_mode: str
    fp8_modules: tuple[str, ...]
    fp32_modules: tuple[str, ...]
    protected_bf16_modules: tuple[str, ...]

    @property
    def has_low_precision(self) -> bool:
        return bool(self.fp8_modules)

    def cache_key_payload(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "default_mode": self.default_mode,
            "fp8_count": len(self.fp8_modules),
            "fp32_count": len(self.fp32_modules),
            "fp8_sample": list(self.fp8_modules[:16]),
            "fp32_sample": list(self.fp32_modules[:16]),
        }


@dataclass(frozen=True, slots=True)
class LowPrecisionSpec:
    """Explicit opt-in specification for selective FP8 linear/expert GEMM acceleration."""

    fwd_dtype: torch.dtype = torch.float8_e4m3fn
    bwd_dtype: torch.dtype = torch.float8_e5m2
    min_dim_multiple: int = 16
    blockwise: bool = False


def _to_fp8_dynamic(
    tensor: torch.Tensor,
    fp8_dtype: torch.dtype,
    fp8_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    amax = tensor.detach().abs().amax().to(dtype=torch.float32).clamp_min(1e-12)
    scale = amax / fp8_max
    inv_scale = (1.0 / scale).to(dtype=torch.float32)
    q = (tensor.to(dtype=torch.float32) * inv_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return q, scale.reshape(1)


@torch.library.custom_op("torchtitan_ep::fp8_linear_fwd", mutates_args=())
def _fp8_linear_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    blockwise: bool,
) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

    y_2d = dispatch_fp8_linear(
        x_2d,
        weight,
        blockwise=bool(blockwise),
        out_dtype=out_dtype,
        use_fast_accum=True,
    )
    if y_2d is not None:
        if y_2d.dtype != x.dtype:
            y_2d = y_2d.to(dtype=x.dtype)
    else:
        y_2d = F.linear(x_2d, weight)

    if bias is not None:
        y_2d = y_2d + bias
    return y_2d.reshape(*orig_shape[:-1], weight.shape[0])


@_fp8_linear_fwd_op.register_fake
def _fp8_linear_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    blockwise: bool,
) -> torch.Tensor:
    del bias, blockwise
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@torch.library.custom_op("torchtitan_ep::fp8_linear_bwd", mutates_args=())
def _fp8_linear_bwd_op(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    blockwise: bool,
    need_grad_x: bool,
    need_grad_w: bool,
    need_grad_b: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    go_2d = grad_out.reshape(-1, weight.shape[0]).contiguous()
    out_dtype = go_2d.dtype if go_2d.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    bw = bool(blockwise)

    if need_grad_x:
        grad_x_2d = dispatch_fp8_linear(
            go_2d,
            weight,
            blockwise=bw,
            transpose_weight=True,
            out_dtype=out_dtype,
            use_fast_accum=True,
        )
        if grad_x_2d is not None:
            grad_x_2d = grad_x_2d.to(dtype=x_2d.dtype)
        else:
            grad_x_2d = go_2d @ weight
        grad_x = grad_x_2d.reshape(orig_shape)
    else:
        grad_x = x.new_empty(0)

    if need_grad_w:
        grad_w = dispatch_fp8_linear(
            go_2d.t().contiguous(),
            x_2d.t().contiguous(),
            blockwise=bw,
            cache_weight=False,
            out_dtype=out_dtype,
            use_fast_accum=True,
        )
        if grad_w is None:
            grad_w = go_2d.t() @ x_2d
        grad_w = grad_w.to(dtype=weight.dtype)
    else:
        grad_w = weight.new_empty(0)

    if has_bias and need_grad_b:
        grad_b = go_2d.sum(dim=0).to(dtype=weight.dtype)
    else:
        grad_b = weight.new_empty(0)

    return grad_x, grad_w, grad_b


@_fp8_linear_bwd_op.register_fake
def _fp8_linear_bwd_fake(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    blockwise: bool,
    need_grad_x: bool,
    need_grad_w: bool,
    need_grad_b: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del grad_out, blockwise
    return (
        x.new_empty(x.shape) if need_grad_x else x.new_empty(0),
        weight.new_empty(weight.shape) if need_grad_w else weight.new_empty(0),
        weight.new_empty((weight.shape[0],)) if (has_bias and need_grad_b) else weight.new_empty(0),
    )


def _fp8_linear_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    del output
    x, weight, bias, blockwise = inputs
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None
    ctx.blockwise = bool(blockwise)


def _fp8_linear_autograd_bwd(
    ctx: Any,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
    x, weight = ctx.saved_tensors
    need_x = bool(ctx.needs_input_grad[0])
    need_w = bool(ctx.needs_input_grad[1])
    need_b = bool(ctx.has_bias and ctx.needs_input_grad[2])
    gx, gw, gb = torch.ops.torchtitan_ep.fp8_linear_bwd(
        grad_out,
        x,
        weight,
        bool(ctx.has_bias),
        bool(ctx.blockwise),
        need_x,
        need_w,
        need_b,
    )
    return (
        gx if need_x else None,
        gw if need_w else None,
        gb if need_b else None,
        None,
    )


_fp8_linear_fwd_op.register_autograd(
    _fp8_linear_autograd_bwd,
    setup_context=_fp8_linear_setup_context,
)


class Fp8Linear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` executing explicit opt-in FP8 GEMMs."""

    _execution_plan_low_precision: bool = True

    def __init__(self, linear: nn.Linear, *, blockwise: bool = False) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.blockwise = bool(blockwise)
        self._execution_plan_fp8_blockwise = bool(blockwise)
        self._ep_kernel_backend = "fp8_blockwise" if blockwise else "fp8_rowwise"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.torchtitan_ep.fp8_linear_fwd(
            x,
            self.weight,
            self.bias,
            self.blockwise,
        )


def _cast_floating_tensors_fp32(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() and obj.dtype != torch.float32:
            return obj.to(dtype=torch.float32)
        return obj
    if isinstance(obj, tuple):
        return tuple(_cast_floating_tensors_fp32(v) for v in obj)
    if isinstance(obj, list):
        return [_cast_floating_tensors_fp32(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _cast_floating_tensors_fp32(v) for k, v in obj.items()}
    return obj


def _fp32_promote_pre_hook(
    _module: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    return _cast_floating_tensors_fp32(args), _cast_floating_tensors_fp32(kwargs)


def _promote_module_to_fp32_(module: nn.Module) -> None:
    """Promote direct weights to FP32 and attach an idempotent FP32 input pre-hook.

    Preserves exact module class, attributes, return tuple structure (e.g. HuggingFace
    ``TopkRouter`` returning ``(logits, weights, indices)``), and logical ``state_dict`` FQNs.
    Works identically on both live tensors and zero-memory meta tensors.
    """
    with torch.no_grad():
        for p in module.parameters(recurse=False):
            if p.is_floating_point() and p.dtype != torch.float32:
                p.data = p.data.to(dtype=torch.float32)
        for b in module.buffers(recurse=False):
            if b.is_floating_point() and b.dtype != torch.float32:
                b.data = b.data.to(dtype=torch.float32)
    if not getattr(module, "_ep_fp32_promoted", False):
        module.register_forward_pre_hook(_fp32_promote_pre_hook, with_kwargs=True)
        setattr(module, "_ep_fp32_promoted", True)
        setattr(module, "_ep_precision_mode", PrecisionMode.FP32.value)


def _set_submodule_by_fqn(root: nn.Module, fqn: str, new_mod: nn.Module) -> None:
    parts = fqn.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


@dataclass(frozen=True, slots=True)
class PrecisionPolicy:
    """Declarative component-aware mixed-precision policy applied prior to FX capture."""

    name: str
    default_mode: PrecisionMode = PrecisionMode.BF16
    rules: tuple[PrecisionRule, ...] = ()

    @property
    def has_low_precision(self) -> bool:
        return self.default_mode.is_fp8 or any(r.mode.is_fp8 for r in self.rules)

    @classmethod
    def bf16(cls) -> "PrecisionPolicy":
        """Lossless BF16 everywhere (framework default)."""
        return cls(name="bf16", default_mode=PrecisionMode.BF16, rules=())

    @classmethod
    def moe_experts_fp8(cls, *, blockwise: bool = False) -> "PrecisionPolicy":
        """Industry MoE recipe: FP32 router, FP8 routed/shared experts, BF16 attention/head."""
        fp8_mode = PrecisionMode.FP8_BLOCKWISE if blockwise else PrecisionMode.FP8_ROWWISE
        return cls(
            name="moe_experts_fp8_blockwise" if blockwise else "moe_experts_fp8_rowwise",
            default_mode=PrecisionMode.BF16,
            rules=(
                PrecisionRule(mode=PrecisionMode.FP32, role=ComponentRole.MOE_ROUTER),
                PrecisionRule(mode=PrecisionMode.BF16, role=ComponentRole.EMBEDDING),
                PrecisionRule(mode=PrecisionMode.BF16, role=ComponentRole.LM_HEAD),
                PrecisionRule(mode=PrecisionMode.BF16, role=ComponentRole.ATTENTION),
                PrecisionRule(mode=PrecisionMode.BF16, role=ComponentRole.LINEAR_ATTENTION),
                PrecisionRule(mode=fp8_mode, role=ComponentRole.MOE_EXPERTS),
                PrecisionRule(mode=fp8_mode, role=ComponentRole.SHARED_EXPERT),
            ),
        )

    @classmethod
    def deepseek_v3_fp8(
        cls,
        *,
        blockwise: bool = True,
        fp8_attention_projections: bool = False,
    ) -> "PrecisionPolicy":
        """DeepSeek-V3/V4 recipe: FP32 router, BF16 embed/head/norm, FP8 experts + dense FFNs.

        When ``fp8_attention_projections=True``, Q/K/V/O ``nn.Linear`` projections inside
        attention blocks also execute in FP8 (while SDPA / softmax / linear-attention
        recurrences remain in BF16/FP32).
        """
        fp8_mode = PrecisionMode.FP8_BLOCKWISE if blockwise else PrecisionMode.FP8_ROWWISE
        rules: list[PrecisionRule] = [
            PrecisionRule(mode=PrecisionMode.FP32, role=ComponentRole.MOE_ROUTER),
            PrecisionRule(mode=PrecisionMode.BF16, role=ComponentRole.NORM),
            PrecisionRule(mode=PrecisionMode.BF16, role=ComponentRole.EMBEDDING),
            PrecisionRule(mode=PrecisionMode.BF16, role=ComponentRole.LM_HEAD),
        ]
        if not fp8_attention_projections:
            rules.extend(
                (
                    PrecisionRule(mode=PrecisionMode.BF16, role=ComponentRole.ATTENTION),
                    PrecisionRule(mode=PrecisionMode.BF16, role=ComponentRole.LINEAR_ATTENTION),
                )
            )
        rules.extend(
            (
                PrecisionRule(mode=fp8_mode, role=ComponentRole.MOE_EXPERTS),
                PrecisionRule(mode=fp8_mode, role=ComponentRole.SHARED_EXPERT),
                PrecisionRule(
                    mode=fp8_mode,
                    predicate=lambda _fqn, mod: isinstance(mod, nn.Linear),
                ),
            )
        )
        suffix = "blockwise" if blockwise else "rowwise"
        if fp8_attention_projections:
            suffix = f"{suffix}_all_linear"
        return cls(
            name=f"deepseek_v3_fp8_{suffix}",
            default_mode=PrecisionMode.BF16,
            rules=tuple(rules),
        )

    def _resolve_direct_mode(
        self,
        fqn: str,
        module: nn.Module,
        role: ComponentRole | None,
    ) -> PrecisionMode | None:
        for rule in self.rules:
            if rule.matches(fqn, module, role):
                return rule.mode
        return None

    def apply(
        self,
        model: nn.Module,
        *,
        component_registry: ComponentMatcherRegistry | None = None,
    ) -> PrecisionPolicyReport:
        """Apply this declarative policy to ``model`` in-place, respecting component hierarchy."""
        registry = component_registry or build_default_component_registry()

        # Pass 1: Resolve semantic roles and explicit rule assignments top-down so container
        # protections (e.g. ATTENTION -> BF16, MOE_ROUTER -> FP32, SHARED_EXPERT -> FP8)
        # propagate cleanly to descendant leaves without overriding more specific rules.
        container_mode: dict[str, PrecisionMode] = {}
        fp32_targets: list[tuple[str, nn.Module]] = []
        fp8_linear_targets: list[tuple[str, nn.Linear, bool]] = []
        fp8_expert_targets: list[tuple[str, nn.Module, bool]] = []
        protected_bf16: list[str] = []

        for fqn, sub in model.named_modules():
            if not fqn:
                continue
            spec = registry.resolve(fqn, sub, root_model=model)
            role = spec.role if spec is not None else None

            # Check inherited container mode from nearest matching ancestor.
            inherited: PrecisionMode | None = None
            parts = fqn.split(".")
            for depth in range(len(parts) - 1, 0, -1):
                anc = ".".join(parts[:depth])
                if anc in container_mode:
                    inherited = container_mode[anc]
                    break

            direct = self._resolve_direct_mode(fqn, sub, role)

            # High-priority ancestor protection (BF16/FP32 on ATTENTION, LM_HEAD, EMBEDDING,
            # MOE_ROUTER) beats a generic leaf predicate (e.g. `isinstance(mod, nn.Linear)`),
            # while explicit role-specific rules always apply.
            if inherited is not None and not inherited.is_fp8 and role is None:
                eff_mode = inherited
            elif direct is not None:
                eff_mode = direct
            elif inherited is not None:
                eff_mode = inherited
            else:
                eff_mode = self.default_mode

            # Record container-level assignments (non-leaf roles or explicit glob containers)
            # so descendants inherit them cleanly.
            if direct is not None and role in (
                ComponentRole.ATTENTION,
                ComponentRole.LINEAR_ATTENTION,
                ComponentRole.MOE_ROUTER,
                ComponentRole.MOE_EXPERTS,
                ComponentRole.SHARED_EXPERT,
                ComponentRole.EMBEDDING,
                ComponentRole.LM_HEAD,
                ComponentRole.NORM,
            ):
                container_mode[fqn] = eff_mode

            if eff_mode == PrecisionMode.FP32 and (
                role == ComponentRole.MOE_ROUTER
                or isinstance(sub, nn.Linear)
                or (direct == PrecisionMode.FP32 and any(True for _ in sub.parameters(recurse=False)))
            ):
                fp32_targets.append((fqn, sub))
            elif eff_mode.is_fp8:
                if isinstance(sub, nn.Linear):
                    fp8_linear_targets.append((fqn, sub, eff_mode.is_blockwise))
                elif (
                    isinstance(sub, (ShardedGrouped3dExperts, LocalGrouped3dExpertsShard))
                    or is_3d_gated_experts_module(sub)
                ):
                    fp8_expert_targets.append((fqn, sub, eff_mode.is_blockwise))
            elif direct == PrecisionMode.BF16 and role in (
                ComponentRole.ATTENTION,
                ComponentRole.LINEAR_ATTENTION,
                ComponentRole.EMBEDDING,
                ComponentRole.LM_HEAD,
            ):
                protected_bf16.append(fqn)

        # Pass 2: Mutate collected targets cleanly (never mutating during tree traversal).
        fp32_fqns: list[str] = []
        for fqn, mod in fp32_targets:
            _promote_module_to_fp32_(mod)
            fp32_fqns.append(fqn)

        fp8_fqns: list[str] = []
        for fqn, lin, is_bw in fp8_linear_targets:
            _set_submodule_by_fqn(model, fqn, Fp8Linear(lin, blockwise=is_bw))
            fp8_fqns.append(fqn)

        reg = get_ep_op_registry()
        for fqn, exp_mod, is_bw in fp8_expert_targets:
            setattr(exp_mod, "_execution_plan_low_precision", True)
            setattr(exp_mod, "_execution_plan_fp8_blockwise", bool(is_bw))
            setattr(
                exp_mod,
                "_ep_kernel_backend",
                "fp8_blockwise_grouped_mm" if is_bw else "fp8_rowwise_grouped_mm",
            )
            ctx_id = getattr(exp_mod, "_ep_ctx_id", None)
            if isinstance(ctx_id, int):
                reg.set_context_fp8(ctx_id, True, blockwise=is_bw)
            fp8_fqns.append(fqn)

        if fp8_fqns:
            fp8_set = set(fp8_fqns)
            for fqn, sub in model.named_modules():
                if fqn in fp8_set or any(c.startswith(f"{fqn}.") for c in fp8_fqns):
                    setattr(sub, "_execution_plan_low_precision", True)

        return PrecisionPolicyReport(
            policy_name=self.name,
            default_mode=self.default_mode.value,
            fp8_modules=tuple(sorted(fp8_fqns)),
            fp32_modules=tuple(sorted(fp32_fqns)),
            protected_bf16_modules=tuple(sorted(protected_bf16)),
        )


def apply_selective_low_precision(
    model: nn.Module,
    target: Callable[[str, nn.Module], bool] | Iterable[str],
    *,
    spec: LowPrecisionSpec | None = None,
    include_experts: bool = True,
) -> list[str]:
    """Explicitly convert matching ``nn.Linear`` and 3D MoE expert modules to opt-in FP8."""
    eff_spec = spec or LowPrecisionSpec()
    if callable(target):
        predicate = target
    else:
        target_tokens = tuple(target)

        def predicate(fqn: str, _mod: nn.Module) -> bool:
            return any(fqn == tok or tok in fqn for tok in target_tokens)

    to_convert: list[tuple[str, nn.Linear]] = []
    expert_targets: list[tuple[str, nn.Module]] = []
    for fqn, sub in model.named_modules():
        if not fqn or not predicate(fqn, sub):
            continue
        if isinstance(sub, nn.Linear):
            to_convert.append((fqn, sub))
        elif include_experts and (
            isinstance(sub, (ShardedGrouped3dExperts, LocalGrouped3dExpertsShard))
            or is_3d_gated_experts_module(sub)
        ):
            expert_targets.append((fqn, sub))

    converted_fqns: list[str] = []
    for fqn, lin in to_convert:
        fp8_mod = Fp8Linear(lin, blockwise=eff_spec.blockwise)
        _set_submodule_by_fqn(model, fqn, fp8_mod)
        converted_fqns.append(fqn)

    reg = get_ep_op_registry()
    for fqn, exp_mod in expert_targets:
        setattr(exp_mod, "_execution_plan_low_precision", True)
        setattr(exp_mod, "_execution_plan_fp8_blockwise", bool(eff_spec.blockwise))
        ctx_id = getattr(exp_mod, "_ep_ctx_id", None)
        if isinstance(ctx_id, int):
            reg.set_context_fp8(ctx_id, True, blockwise=eff_spec.blockwise)
        converted_fqns.append(fqn)

    if converted_fqns:
        for fqn, sub in model.named_modules():
            if any(c == fqn or c.startswith(f"{fqn}.") for c in converted_fqns):
                setattr(sub, "_execution_plan_low_precision", True)

    return sorted(converted_fqns)
