# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from torch.testing._internal.common_utils import DeterministicGuard

from torchtitan.models.deepseek_v4.attention import (
    DeepSeekV4CompressedSparseAttentionMetadata,
)
from torchtitan.models.deepseek_v4.compressor import (
    compressed_gather_indices,
    InnerIndexer,
)


class TestInnerIndexerGather(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_embedding_gather_forward_bitwise_and_k_grad_accurate(self) -> None:
        """InnerIndexer scores match bf16 indexing bitwise; k.grad stays close to fp64 and deterministic."""
        torch.manual_seed(0)
        # At (ratio=1, T=256, K=128), per-add bf16 indexing backward has k_rel ~1.1e-2
        # (and >5e-3 at ratio=4 when duplicates collide), while F.embedding stays <5e-3.
        for ratio, seq_len, topk in ((1, 256, 128), (4, 128, 16)):
            with self.subTest(ratio=ratio, seq_len=seq_len, topk=topk):
                num_heads, head_dim = 4, 64
                num_k = seq_len // ratio
                indexer = InnerIndexer.Config(topk=topk, ratio=ratio).build().cuda()
                half = seq_len // 2
                cu_q = torch.tensor(
                    [0, half, seq_len], device="cuda", dtype=torch.int32
                )
                cu_k = torch.tensor(
                    [0, half // ratio, num_k], device="cuda", dtype=torch.int32
                )
                empty = torch.empty(0, dtype=torch.int32, device="cuda")
                meta = DeepSeekV4CompressedSparseAttentionMetadata(
                    cu_seq_q=cu_q,
                    cu_seq_k=cu_q,
                    max_q=half,
                    max_k=half,
                    window_size=(-1, -1),
                    cu_seq_compressed=cu_k,
                    group_start=empty,
                    group_first=torch.empty(0, dtype=torch.bool, device="cuda"),
                )

                q0 = torch.randn(
                    seq_len, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
                )
                k0 = torch.randn(num_k, head_dim, device="cuda", dtype=torch.bfloat16)
                w0 = torch.randn(
                    seq_len, num_heads, device="cuda", dtype=torch.bfloat16
                )

                q_bf = q0.clone().requires_grad_()
                k_bf = k0.clone().requires_grad_()
                w_bf = w0.clone().requires_grad_()
                with DeterministicGuard(True):
                    topk_idx, scores_bf = indexer(
                        q_bf, k_bf, w_bf, attention_metadata=meta, return_scores=True
                    )
                    valid = topk_idx >= 0
                    grad_out = torch.randn_like(scores_bf) * valid
                    scores_bf.masked_fill(~valid, 0.0).backward(grad_out)

                # Forward matches bf16 indexing bit for bit on valid slots.
                gather = compressed_gather_indices(topk_idx, meta, ratio)
                ref_scores_bf = (
                    torch.einsum("thd,tkd->thk", q0, k0[gather]).relu()
                    * w0.unsqueeze(-1)
                ).sum(dim=1)
                torch.testing.assert_close(
                    scores_bf[valid], ref_scores_bf[valid], rtol=0, atol=0
                )
                self.assertTrue(torch.isneginf(scores_bf[~valid]).all())

                # Key gradient stays close to an fp64 golden (catches bf16 serial rounding).
                q64 = q0.double().requires_grad_()
                k64 = k0.double().requires_grad_()
                w64 = w0.double().requires_grad_()
                logits64 = torch.einsum("thd,tkd->thk", q64, k64[gather])
                scores64 = (logits64.relu() * w64.unsqueeze(-1)).sum(dim=1)
                scores64.masked_fill(~valid, 0.0).backward(grad_out.double())

                assert k_bf.grad is not None and k64.grad is not None
                k_rel = (
                    (k_bf.grad.double() - k64.grad).norm() / k64.grad.norm()
                ).item()
                # ratio=1 (T=256, K=128) tests the tight 5e-3 fp32-accumulation bound;
                # ratio=4 (K=16) has a smaller pool so a looser 1e-2 bound suffices.
                self.assertLess(k_rel, 5e-3 if ratio == 1 else 1e-2)
                self.assertTrue(torch.isfinite(k_bf.grad).all())


if __name__ == "__main__":
    unittest.main()
