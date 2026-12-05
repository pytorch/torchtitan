# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest import mock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from torchtitan.models.qwen3_8_flash_next.attention import QSAInnerAttention


class _OpRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qsa_teacher_uses_bmm_in_batch_invariant_mode():
    torch.manual_seed(0)
    inner = QSAInnerAttention.Config(compress_ratio=4).build()
    num_tokens, num_heads, num_kv_heads, head_dim = 32, 8, 2, 64
    num_blocks = 4
    num_selected = num_blocks * inner.compress_ratio
    scale = head_dim**-0.5

    query_THK = torch.randn(
        num_tokens, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    key_THK = torch.randn(
        num_tokens, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    selected_TJ = torch.randint(
        0, num_tokens, (num_tokens, num_selected), device="cuda", dtype=torch.int64
    )
    # Include both partially masked rows and fully padded (-1) query rows.
    selected_TJ[:, -3:] = -1
    selected_TJ[::5] = -1

    with _OpRecorder() as default_ops:
        out_default = inner._teacher(
            query_THK, key_THK, selected_TJ, num_blocks, scale=scale
        )
    assert any("baddbmm" in op for op in default_ops.ops)

    with mock.patch(
        "torchtitan.models.qwen3_8_flash_next.attention.is_in_batch_invariant_mode",
        return_value=True,
    ):
        with _OpRecorder() as batch_invariant_ops:
            out_batch_invariant = inner._teacher(
                query_THK, key_THK, selected_TJ, num_blocks, scale=scale
            )

    # Exact match: batch-invariant mode overrides aten::bmm, not aten::bmm.out.
    assert "aten.bmm.default" in batch_invariant_ops.ops
    assert not any(
        "baddbmm" in op or op == "aten.bmm.out" for op in batch_invariant_ops.ops
    )
    assert torch.equal(
        out_batch_invariant[::5], torch.zeros_like(out_batch_invariant[::5])
    )
    torch.testing.assert_close(out_batch_invariant, out_default, atol=1e-5, rtol=1e-5)
