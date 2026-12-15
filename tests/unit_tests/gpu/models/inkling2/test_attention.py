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
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)
from torchtitan.models.inkling2.attention import relative_attention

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
