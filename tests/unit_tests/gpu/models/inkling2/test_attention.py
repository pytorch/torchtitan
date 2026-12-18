# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from scripts.checkpoint_conversion.numerical_tests_inkling2 import (
    eager_relative_attention,
)
from torchtitan.models.common.attention import (
    create_varlen_metadata_for_document,
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)
from torchtitan.models.inkling2.attention import relative_attention, short_convolution

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("full", [False, True], ids=["sliding", "full"])
def test_fp32_compiled_relative_attention_output_and_gradients(full: bool) -> None:
    torch.manual_seed(2026)
    positions = torch.cat([torch.arange(n, device="cuda") for n in (19, 1, 127)])
    # Distinct from the head and relative-state widths, so only the bias table
    # has t * num_heads * extent elements (including reshaped views of it).
    extent = 13 if full else 9
    num_heads = 4
    config = (
        FlexInnerAttention.Config()
        if full
        else SlidingWindowFlexInnerAttention.Config(sliding_window_size=extent)
    )
    mask = config.build_attention_metadata(positions)
    t = positions.numel()

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", requires_grad=True)

    inputs = (
        sample(t, num_heads, 16),
        sample(t, 2, 16),
        sample(t, 2, 16),
        sample(t, num_heads, 4),
        sample(4, extent),
        sample(t, num_heads),
    )
    expected = eager_relative_attention(
        *inputs, mask, kernel_options=config.kernel_options
    )
    table_numel = t * num_heads * extent

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        assert (
            tensor.numel() != table_numel
        ), f"Saved the relative bias table: {tensor.shape}"
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        actual = relative_attention(*inputs, mask, kernel_options=config.kernel_options)
    torch.testing.assert_close(actual, expected)
    probe = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, probe),
        torch.autograd.grad(expected, inputs, probe),
    )


@pytest.mark.skipif(
    torch.version.hip is not None, reason="Attention Gym short conv requires NVIDIA"
)
def test_attn_gym_short_convolution_matches_pytorch_windows() -> None:
    torch.manual_seed(2026)
    # Documents shorter than, equal to and longer than the taps, then padding,
    # with spare document slots so the offsets repeat their terminal T.
    lengths = (1, 4, 300, 5)
    positions = torch.cat([torch.arange(n, device="cuda") for n in lengths])
    padding_mask = torch.zeros_like(positions, dtype=torch.bool)
    padding_mask[-lengths[-1] :] = True
    cu_seqlens = create_varlen_metadata_for_document(
        positions,
        padding_mask=padding_mask,
        max_num_documents=8,
        max_context_length=positions.numel(),
    ).cu_seq_q
    x = torch.randn(
        positions.numel(), 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    weight = torch.randn(256, 1, 4, device="cuda", requires_grad=True)
    actual = short_convolution(x, weight, positions, cu_seqlens=cu_seqlens)
    # The PyTorch window path, which other devices run, is the reference.
    ref_x, ref_weight = (t.detach().cpu().requires_grad_() for t in (x, weight))
    expected = short_convolution(
        ref_x, ref_weight, positions.cpu(), cu_seqlens=cu_seqlens.cpu()
    )
    torch.testing.assert_close(actual.cpu(), expected)
    probe = torch.randn_like(expected)
    torch.testing.assert_close(
        [g.cpu() for g in torch.autograd.grad(actual, (x, weight), probe.cuda())],
        list(torch.autograd.grad(expected, (ref_x, ref_weight), probe)),
    )
