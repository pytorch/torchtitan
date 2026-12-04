# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.models.deepseek_v4.attention import (
    DeepSeekV4CompressedSparseAttentionMetadata,
)
from torchtitan.models.deepseek_v4.compressor import (
    compressed_gather_indices,
    SparseIndexerLoss,
)


class TestSparseIndexerTeacherBmm(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp32_output_bmm_matches_fp64_reference(self) -> None:
        """CUDA bf16/fp16 _teacher matches fp64 reference to fp32 precision."""
        torch.manual_seed(0)
        seq_len, num_heads, dim, topk, ratio = 160, 16, 128, 32, 1
        scale = dim**-0.5
        loss_fn = SparseIndexerLoss.Config(
            coeff=1.0,
            softmax_scale=scale,
            num_heads=num_heads,
            compress_ratio=ratio,
            chunk_size=64,
        ).build()

        cu = torch.tensor([0, 80, seq_len], device="cuda", dtype=torch.int32)
        empty = torch.empty(0, dtype=torch.int32, device="cuda")
        meta = DeepSeekV4CompressedSparseAttentionMetadata(
            cu_seq_q=cu,
            cu_seq_k=cu,
            max_q=80,
            max_k=80,
            window_size=(-1, -1),
            cu_seq_compressed=cu,
            group_start=empty,
            group_first=torch.empty(0, dtype=torch.bool, device="cuda"),
        )
        rows = torch.arange(seq_len, device="cuda")
        doc_pos = rows % 80
        slots = torch.arange(topk, device="cuda").unsqueeze(0)
        topk_idx = torch.where(
            slots <= doc_pos.unsqueeze(1),
            slots,
            torch.full((seq_len, topk), -1, device="cuda", dtype=torch.int32),
        )
        lse = torch.randn(seq_len, num_heads, device="cuda", dtype=torch.float32) + 4.0

        # The dtypes that take the bmm path.
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                q = torch.randn(seq_len, num_heads, dim, device="cuda", dtype=dtype)
                k = torch.randn(seq_len, dim, device="cuda", dtype=dtype)
                actual = loss_fn._teacher(q, k, topk_idx, lse, meta)

                gather = compressed_gather_indices(topk_idx, meta, ratio)
                logits64 = (
                    torch.einsum("thd,tkd->thk", q.double(), k[gather].double()) * scale
                )
                logits64 = logits64 - lse[:, :, None].double()
                logits64 = logits64.masked_fill(~(topk_idx >= 0)[:, None], -torch.inf)
                expected = logits64.exp().sum(dim=1) / num_heads

                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(
                    actual.double(), expected, rtol=1e-5, atol=1e-6
                )


if __name__ == "__main__":
    unittest.main()
