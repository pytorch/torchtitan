# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dense SDPA against stock single-segment varlen and the math backend, and a
check that its metadata builds without a host sync."""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan_recipes.overrides.dense_causal_sdpa import DenseCausalBf16SDPA

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _skip_without_fused_backend(head_dim: int, value_dim: int) -> None:
    """Skip head dims no configured fused backend runs on this GPU, e.g. on
    A10G, where Flash needs equal Q/K and V head dims and cuDNN caps them at 128."""
    query = torch.zeros(
        1, 1, 8, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    value = torch.zeros(
        1, 1, 8, value_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    try:
        with sdpa_kernel(DenseCausalBf16SDPA.Config().build().sdpa_backends):
            F.scaled_dot_product_attention(
                query, query, value, is_causal=True
            ).sum().backward()
    except RuntimeError as error:
        if "No available kernel" not in str(error):
            raise
        pytest.skip(f"no fused SDPA backend for head dims {head_dim}/{value_dim}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("head_dim,value_dim", [(128, 128), (192, 128)])
def test_dense_causal_sdpa_matches_stock_varlen_on_one_row(dtype, head_dim, value_dim):
    """Dense SDPA replaces single-segment varlen; both see one causal row and,
    for full-precision projections, run in BF16 and return the input dtype."""
    _skip_without_fused_backend(head_dim, value_dim)
    torch.manual_seed(42)
    num_tokens = 256
    positions = torch.arange(num_tokens, device="cuda")
    shapes = (
        (num_tokens, 4, head_dim),
        (num_tokens, 4, head_dim),
        (num_tokens, 4, value_dim),
    )
    inputs = [torch.randn(shape, device="cuda", dtype=dtype) for shape in shapes]
    gradient = torch.randn(num_tokens, 4, value_dim, device="cuda", dtype=dtype)
    results = []
    for config in (VarlenInnerAttention.Config(), DenseCausalBf16SDPA.Config()):
        metadata = config.build_attention_metadata(
            positions, max_num_documents=1, max_context_length=num_tokens
        )
        leaves = [value.clone().requires_grad_() for value in inputs]
        output = config.build()(*leaves, attention_metadata=metadata)
        output.backward(gradient)
        results.append((output, *(leaf.grad for leaf in leaves)))
    for name, varlen, dense in zip(("output", "dq", "dk", "dv"), *results, strict=True):
        assert dense.dtype == dtype, f"{name} dtype {dense.dtype} != {dtype}"
        torch.testing.assert_close(dense, varlen, rtol=0.02, atol=0.02, msg=name)


@pytest.mark.parametrize(
    "head_dim,value_dim,kv_heads", [(64, 64, 4), (192, 128, 4), (64, 64, 2)]
)
def test_dense_causal_sdpa_matches_math_outputs_and_gradients(
    head_dim, value_dim, kv_heads
):
    _skip_without_fused_backend(head_dim, value_dim)
    torch.manual_seed(42)
    inputs = (
        torch.randn(
            128, 4, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
        ),
        torch.randn(
            128,
            kv_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        ),
        torch.randn(
            128,
            kv_heads,
            value_dim,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        ),
    )
    reference_inputs = tuple(
        value.detach().clone().requires_grad_() for value in inputs
    )
    attention = DenseCausalBf16SDPA.Config().build()
    metadata = attention.Config().build_attention_metadata(
        torch.arange(128, device="cuda")
    )
    actual = attention(*inputs, attention_metadata=metadata, enable_gqa=kv_heads != 4)
    with sdpa_kernel(SDPBackend.MATH):
        expected = (
            F.scaled_dot_product_attention(
                *(value.transpose(0, 1).unsqueeze(0) for value in reference_inputs),
                is_causal=True,
                enable_gqa=kv_heads != 4,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    for value, reference in zip(inputs, reference_inputs, strict=True):
        torch.testing.assert_close(value.grad, reference.grad, rtol=0.03, atol=0.03)


def test_dense_causal_sdpa_metadata_does_not_synchronize():
    """Preprocessing builds this metadata for every microbatch of a step before the
    step's graph runs, so a host sync here idles the GPU once per microbatch."""
    positions = torch.arange(4096, device="cuda")
    padding_mask = torch.zeros_like(positions, dtype=torch.bool)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        metadata = DenseCausalBf16SDPA.Config().build_attention_metadata(
            positions, padding_mask=padding_mask
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.testing.assert_close(
        metadata.cu_seq_q.cpu(), torch.tensor([0, 4096], dtype=torch.int32)
    )
