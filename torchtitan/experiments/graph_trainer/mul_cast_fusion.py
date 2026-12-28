# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fuse a single-use FP32 product and BF16 cast in a joint FX graph.

A recipe opts in before regional compilation with the following lines::

    from torchtitan.experiments.graph_trainer.mul_cast_fusion import mul_cast_fusion_pass

    config.compile.extra_passes.append(mul_cast_fusion_pass.__name__)

The CUDA kernel loads both operands and writes BF16 directly. This avoids
materializing the FP32 product if the two ops would otherwise run separately.
"""

from __future__ import annotations

import torch
from torch import fx
from torch._subclasses import FakeTensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from torchtitan.experiments.graph_trainer.registry import register_graph_pass


def _ref(a, b):
    if not (a.is_floating_point() and b.is_floating_point()):
        raise TypeError("mul_cast expects floating-point inputs")
    return (a * b).to(torch.bfloat16)


def _same_shape(a, b):
    return a.ndim == b.ndim and all(
        statically_known_true(x == y) for x, y in zip(a.shape, b.shape, strict=True)
    )


def _layout(a, b):
    """Return (dense, scale, elements per scale) without guarding symbolic rows."""
    if (
        a.ndim < 1
        or a.ndim != b.ndim
        or a.device != b.device
        or a.layout != torch.strided
        or b.layout != torch.strided
        or {a.dtype, b.dtype} - {torch.bfloat16, torch.float32}
        or torch.float32 not in (a.dtype, b.dtype)
    ):
        return None
    if _same_shape(a, b):
        return a, b, 1
    if statically_known_true(a.size(-1) == 1):
        a, b = b, a
    if not statically_known_true(b.size(-1) == 1) or not all(
        statically_known_true(x == y)
        for x, y in zip(a.shape[:-1], b.shape[:-1], strict=True)
    ):
        return None
    return a, b, a.size(-1)


def _cuda(a, b):
    layout = _layout(a, b)
    if layout is None:
        return _ref(a, b)
    x, scale, divisor = layout
    if (
        x.numel() == 0
        or x.numel() >= 2**31 - 1024
        or any(not t.is_contiguous() or t.is_neg() or t.is_conj() for t in (x, scale))
    ):
        return _ref(a, b)
    try:
        from .mul_cast_kernel import launch
    except ModuleNotFoundError as e:
        if e.name != "triton":
            raise
        return _ref(a, b)
    with torch.cuda.device(x.device):
        return launch(x, scale, divisor)


_lib = torch.library.Library("torchtitan", "FRAGMENT")
_lib.define("gt_mul_cast_bf16(Tensor a, Tensor b) -> Tensor")
_lib.impl("gt_mul_cast_bf16", _ref, "CPU")
_lib.impl("gt_mul_cast_bf16", _cuda, "CUDA")
torch.library.register_fake("torchtitan::gt_mul_cast_bf16", _ref)
mul_cast = torch.ops.torchtitan.gt_mul_cast_bf16.default


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad):
    a, b = ctx.saved_tensors
    # Direct calls can also take the native fallback. Match the product dtype
    # before reducing a broadcast gradient, then cast to each input dtype.
    g = grad.to(torch.result_type(a, b))
    return (g * b).sum_to_size(a.size()).to(a.dtype), (g * a).sum_to_size(b.size()).to(
        b.dtype
    )


torch.library.register_autograd(mul_cast, _backward, setup_context=_save)


def _match(cast):
    if (
        cast.op != "call_function"
        or cast.target is not torch.ops.aten._to_copy.default
        or len(cast.args) != 1
        or cast.kwargs.get("dtype") != torch.bfloat16
        or cast.kwargs.keys()
        - {"dtype", "layout", "device", "memory_format", "pin_memory", "non_blocking"}
        or cast.kwargs.get("layout") not in (None, torch.strided)
        or cast.kwargs.get("memory_format") not in (None, torch.preserve_format)
        or cast.kwargs.get("pin_memory")
        or cast.kwargs.get("non_blocking")
    ):
        return None
    mul = cast.args[0]
    if (
        not isinstance(mul, fx.Node)
        or mul.op != "call_function"
        or mul.target is not torch.ops.aten.mul.Tensor
        or len(mul.users) != 1
        or len(mul.args) != 2
        or mul.kwargs
        or not all(isinstance(n, fx.Node) for n in mul.args)
    ):
        return None
    vals = [n.meta.get("val") for n in (*mul.args, mul, cast)]
    # The kernel is local. Tensor subclasses may require their own dispatch.
    if not all(
        type(t) in (torch.Tensor, FakeTensor) and t.layout == torch.strided
        for t in vals
    ):
        return None
    x, y, prod, out = vals
    if (
        x.device.type not in ("cpu", "cuda", "meta")
        or not all(t.device == x.device for t in vals)
        or cast.kwargs.get("device") not in (None, x.device)
        or prod.dtype != torch.float32
        or out.dtype != torch.bfloat16
    ):
        return None
    layout = _layout(x, y)
    if layout is None or not _same_shape(prod, layout[0]) or not _same_shape(prod, out):
        return None
    return mul


@register_graph_pass
def mul_cast_fusion_pass(gm: fx.GraphModule, example_inputs=None) -> fx.GraphModule:
    """Fuse a single-use FP32 mul into its BF16 cast across pure tensor ops."""
    del example_inputs
    changed = False
    pending: set[fx.Node] = set()
    for node in list(gm.graph.nodes):
        if node.target is torch.ops.aten.mul.Tensor:
            pending.add(node)
            continue
        if not pending:
            continue
        # Fusion delays both input reads until the cast. A write through any
        # alias or an opaque operation can invalidate all pending products.
        if (
            node.op != "call_function"
            or not isinstance(node.target, torch._ops.OpOverload)
            or node.target.namespace not in {"aten", "prims"}
            or node.is_impure()
        ):
            pending.clear()
            continue
        mul = _match(node)
        if mul is None or mul not in pending:
            continue
        pending.remove(mul)
        # Retain the cast node and its metadata, including the BF16 output.
        node.target, node.args, node.kwargs = mul_cast, mul.args, {}
        gm.graph.erase_node(mul)
        changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()
    return gm
