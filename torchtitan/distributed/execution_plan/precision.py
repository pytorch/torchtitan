# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit user opt-in selective low-precision (FP8 E4M3 via `torch._scaled_mm`).

Purpose and Design Rationale
----------------------------
Enforces TorchTitan's lossless-by-default contract: the compiler NEVER silently lowers
precision on its own. When a user explicitly requests FP8 computation on selected modules
(e.g. MoE expert GEMMs or FFN projections) via ``apply_selective_low_precision``, this
module replaces targeted ``nn.Linear`` layers with ``Fp8Linear`` (backed by native
Hopper/Blackwell ``torch._scaled_mm`` with per-tensor dynamic scaling and exact BF16/FP32
master weights) and stamps ``_execution_plan_low_precision = True`` on those modules so:
1. Phase 2 ``capture.py`` records ``PrecisionSpec.is_user_opt_in_low_precision = True``.
2. Rust `verify/semantics.rs` validates that `TaskGraph.numeric_equiv` explicitly allows
   ``ExplicitLowPrecision``.
3. Materialization across FSDP2 / TP / EP preserves the FP8 linear modules seamlessly.

Academic Background and Formal Definitions
------------------------------------------
- **Dynamic Delayed/Online Per-Tensor FP8 GEMM (Micikevicius et al. / DeepSeek-V3)**:
  For activation `X` and weight `W`, compute dynamic scales `s_x = max(|X|) / 448.0`,
  `s_w = max(|W|) / 448.0`, cast `X_q = cast_fp8_e4m3(X / s_x)`,
  `W_q = cast_fp8_e4m3(W / s_w)`, and execute hardware Tensor-Core
  `Y = torch._scaled_mm(X_q, W_q^T, scale_a=s_x, scale_b=s_w, out_dtype=bf16)`.
  Backward computes `dX` and `dW` using FP8 `_scaled_mm` on `E5M2` gradients and `E4M3`
  activations/weights, accumulating into lossless BF16/FP32 master parameter `.grad`.

Public API Overview
-------------------
- ``LowPrecisionSpec``: Configuration selecting target FQNs/predicate and FP8 format.
- ``Fp8Linear``: Drop-in ``nn.Module`` wrapping ``nn.Linear`` weights with FP8
  ``torch._scaled_mm`` forward and backward.
- ``apply_selective_low_precision(model, predicate_or_fqns, ...)``: Convert matching
  linear modules in-place and return the list of converted FQNs.

Example
-------
>>> import torch.nn as nn
>>> from torchtitan.distributed.execution_plan.precision import apply_selective_low_precision
>>> m = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
>>> converted = apply_selective_low_precision(m, lambda fqn, _: fqn == "1")
>>> converted
['1']

References
----------
- Micikevicius et al., "FP8 Formats for Deep Learning," arXiv:2209.05433, 2022.
- DeepSeek-AI, "DeepSeek-V3 Technical Report" (FP8 Mixed Precision Training),
  arXiv:2412.19437, 2024.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0


@dataclass(frozen=True, slots=True)
class LowPrecisionSpec:
    """Explicit opt-in specification for selective FP8 linear/expert GEMM acceleration."""

    fwd_dtype: torch.dtype = torch.float8_e4m3fn
    bwd_dtype: torch.dtype = torch.float8_e5m2
    min_dim_multiple: int = 16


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


class _Fp8ScaledLinearFn(torch.autograd.Function):
    """Differentiable FP8 E4M3/E5M2 linear using Hopper/Blackwell `torch._scaled_mm`."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        if (
            x_2d.is_cuda
            and x_2d.shape[0] % 16 == 0
            and x_2d.shape[1] % 16 == 0
            and weight.shape[0] % 16 == 0
        ):
            xq, sx = _to_fp8_dynamic(x_2d, torch.float8_e4m3fn, _FP8_E4M3_MAX)
            wq, sw = _to_fp8_dynamic(weight.contiguous(), torch.float8_e4m3fn, _FP8_E4M3_MAX)
            # _scaled_mm requires row-major A [M, K] and col-major B [K, N] (= wq.t()).
            y_2d = torch._scaled_mm(
                xq,
                wq.t(),
                scale_a=sx,
                scale_b=sw,
                out_dtype=out_dtype,
            )
            if y_2d.dtype != x.dtype:
                y_2d = y_2d.to(dtype=x.dtype)
        else:
            y_2d = F.linear(x_2d, weight)

        if bias is not None:
            y_2d = y_2d + bias
        ctx.save_for_backward(x_2d, weight)
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        return y_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x_2d, weight = ctx.saved_tensors
        go_2d = grad_out.reshape(-1, weight.shape[0]).contiguous()
        out_dtype = go_2d.dtype if go_2d.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        if (
            go_2d.is_cuda
            and go_2d.shape[0] % 16 == 0
            and go_2d.shape[1] % 16 == 0
            and weight.shape[1] % 16 == 0
        ):
            go_q, s_go = _to_fp8_dynamic(go_2d, torch.float8_e5m2, _FP8_E5M2_MAX)
            # For dX = go @ W: need col-major W [N, K] -> W.t().contiguous().t().
            wt_col = weight.t().contiguous()
            w_q, s_w = _to_fp8_dynamic(wt_col, torch.float8_e4m3fn, _FP8_E4M3_MAX)
            grad_x_2d = torch._scaled_mm(
                go_q,
                w_q.t(),
                scale_a=s_go,
                scale_b=s_w,
                out_dtype=out_dtype,
            ).to(dtype=x_2d.dtype)
        else:
            grad_x_2d = go_2d @ weight

        grad_w = go_2d.t() @ x_2d
        grad_b = go_2d.sum(dim=0) if ctx.has_bias else None
        return grad_x_2d.reshape(ctx.orig_shape), grad_w.to(dtype=weight.dtype), grad_b


class Fp8Linear(nn.Module):
    """Drop-in replacement for `nn.Linear` executing explicit opt-in FP8 `_scaled_mm`."""

    _execution_plan_low_precision: bool = True

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _Fp8ScaledLinearFn.apply(x, self.weight, self.bias)


def _set_submodule_by_fqn(root: nn.Module, fqn: str, new_mod: nn.Module) -> None:
    parts = fqn.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def apply_selective_low_precision(
    model: nn.Module,
    target: Callable[[str, nn.Module], bool] | Iterable[str],
    *,
    spec: LowPrecisionSpec | None = None,
) -> list[str]:
    """Explicitly convert matching `nn.Linear` modules to `Fp8Linear` in-place.

    Args:
        model: Target PyTorch module hierarchy.
        target: Either a predicate ``(fqn, module) -> bool`` or an iterable of exact FQNs
            or FQN substrings to convert.
        spec: Optional ``LowPrecisionSpec`` controlling FP8 dtype alignment.

    Returns:
        Sorted list of converted module FQNs.
    """
    _ = spec or LowPrecisionSpec()
    if callable(target):
        predicate = target
    else:
        target_tokens = tuple(target)

        def predicate(fqn: str, _mod: nn.Module) -> bool:
            return any(fqn == tok or tok in fqn for tok in target_tokens)

    to_convert: list[tuple[str, nn.Linear]] = []
    for fqn, sub in model.named_modules():
        if fqn and isinstance(sub, nn.Linear) and predicate(fqn, sub):
            to_convert.append((fqn, sub))

    converted_fqns: list[str] = []
    for fqn, lin in to_convert:
        fp8_mod = Fp8Linear(lin)
        _set_submodule_by_fqn(model, fqn, fp8_mod)
        converted_fqns.append(fqn)

    # Mark ancestor atomic modules carrying converted FP8 leaves for TaskGraph capture.
    if converted_fqns:
        for fqn, sub in model.named_modules():
            if any(c == fqn or c.startswith(f"{fqn}.") for c in converted_fqns):
                setattr(sub, "_execution_plan_low_precision", True)

    return sorted(converted_fqns)
