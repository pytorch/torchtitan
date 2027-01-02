# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Exercise the fusion on plain FX graphs without an MoE or communication."""

from unittest.mock import patch

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan.experiments.graph_trainer.mul_cast_fusion import (
    mul_cast,
    mul_cast_fusion_pass,
)


def _reference(a, b):
    return (a * b).to(torch.bfloat16)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "shape", ["dense", "broadcast", "reversed", "empty", "strided"]
)
def test_forward_and_gradients(device, shape):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    generator = torch.Generator(device=device).manual_seed(37)
    rows = 0 if shape == "empty" else 53
    width = 257
    a = torch.randn(
        rows, width, device=device, dtype=torch.bfloat16, generator=generator
    )
    if shape == "strided":
        a = a.T.contiguous().T
    b = torch.randn(
        rows,
        1 if shape in ("broadcast", "reversed") else width,
        device=device,
        generator=generator,
    )
    if shape == "reversed":
        a, b = b, a
    gm = mul_cast_fusion_pass(make_fx(_reference)(a, b))
    assert sum(n.target is mul_cast for n in gm.graph.nodes) == 1
    a.requires_grad_(True)
    b.requires_grad_(True)
    if device == "cuda" and shape not in ("empty", "strided"):
        pytest.importorskip("triton")
        from torchtitan.experiments.graph_trainer import mul_cast_kernel

        with patch.object(
            mul_cast_kernel, "launch", wraps=mul_cast_kernel.launch
        ) as launch:
            out = gm(a, b)
            launch.assert_called_once()
    else:
        out = gm(a, b)
    ref = _reference(a, b)
    dy = torch.randn(ref.shape, device=device, dtype=ref.dtype, generator=generator)
    actual = (out, *torch.autograd.grad(out, (a, b), dy))
    expected = (ref, *torch.autograd.grad(ref, (a, b), dy))
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case",
    [
        "dtype",
        "multi",
        "mutation",
        "random",
        "layout",
        "product",
        "metadata",
        "subclass",
    ],
)
def test_reject_unsupported_pattern(case):
    a = torch.randn(7, 13)
    b = torch.randn(1 if case == "layout" else 7, 13)
    if case == "product":
        a = a.half()
        b = b.half()

    def pattern(x, y):
        prod = x * y
        if case == "mutation":
            x.view(-1).add_(1)
        other = torch.rand_like(x) if case == "random" else x
        out = prod.to(torch.float16 if case == "dtype" else torch.bfloat16)
        return out, prod if case == "multi" else other

    gm = make_fx(pattern)(a, b)
    if case == "metadata":
        next(iter(gm.graph.nodes)).meta.clear()
    if case == "subclass":

        class Wrapped(torch.Tensor):
            pass

        next(iter(gm.graph.nodes)).meta["val"] = a.as_subclass(Wrapped)
    before = str(gm.graph)
    mul_cast_fusion_pass(gm)
    assert str(gm.graph) == before


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_fallback_reduces_at_product_precision(dtype):
    generator = torch.Generator().manual_seed(37)
    a = torch.randn(53, 1, dtype=dtype, generator=generator, requires_grad=True)
    b = torch.randn(53, 257, dtype=dtype, generator=generator, requires_grad=True)
    dy = torch.randn(53, 257, dtype=torch.bfloat16, generator=generator)
    actual = torch.autograd.grad(mul_cast(a, b), (a, b), dy)
    expected = torch.autograd.grad(_reference(a, b), (a, b), dy)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_symbolic_rows_and_op_registration():
    a = torch.randn(9, 17, requires_grad=True)
    b = torch.randn(9, 1, requires_grad=True)
    torch.library.opcheck(mul_cast, (a, b))
    gm = mul_cast_fusion_pass(make_fx(_reference, tracing_mode="symbolic")(a, b))
    assert any(n.target is mul_cast for n in gm.graph.nodes)
    for rows in (0, 1, 13):
        x = torch.randn(rows, 17)
        scale = torch.randn(rows, 1)
        torch.testing.assert_close(gm(x, scale), _reference(x, scale), rtol=0, atol=0)


def test_joint_graph_training():
    from torchtitan.experiments.graph_trainer.passes import (
        resolve_registered_graph_passes,
    )

    def loss_fn(scale, x):
        prod = x * scale
        # A separate reduction and view can be scheduled before the cast.
        bias = x.float().sum(dim=1).view(-1, 1)
        return (prod.bfloat16().float() + bias).square().mean()

    generator = torch.Generator().manual_seed(42)
    x = torch.randn(31, 67, dtype=torch.bfloat16, generator=generator)
    scale = torch.randn(31, 1, generator=generator)
    step = torch.func.grad_and_value(loss_fn)
    gm = make_fx(step)(scale, x)
    # Backward has its own adjacent mul/cast. Check the forward pair directly.
    prod = next(n for n in gm.graph.nodes if n.target is torch.ops.aten.mul.Tensor)
    (cast,) = prod.users
    (rewrite,) = resolve_registered_graph_passes(["mul_cast_fusion_pass"])
    gm = rewrite(gm, (scale, x))
    assert cast.target is mul_cast
    for _ in range(20):
        x = torch.randn(31, 67, dtype=torch.bfloat16, generator=generator)
        grad, loss = gm(scale, x)
        ref_grad, ref_loss = step(scale, x)
        # Check the gradient itself so a norm-preserving error cannot pass.
        torch.testing.assert_close((loss, grad), (ref_loss, ref_grad), rtol=0, atol=0)
        scale = scale - 0.1 * grad
