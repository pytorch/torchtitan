# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.gpt_oss.model import apply_attention_sink_rescale


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestGptOssAttentionSinkCompile(unittest.TestCase):
    def setUp(self):
        LocalCompileConfig(regions=["gpt_oss_attention_sink"]).apply()

    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_compiled_sink_rescale_matches_fp64_and_is_batch_invariant(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        num_tokens, num_heads, head_dim = 128, 64, 64
        out = torch.randn(
            num_tokens,
            num_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        ).requires_grad_(True)
        # Varlen and vLLM pass lse as a transposed [T, H] view of [H, T].
        lse_ht = torch.randn(
            num_heads, num_tokens, device="cuda", dtype=torch.float32, generator=gen
        )
        lse = lse_ht.transpose(0, 1).detach().requires_grad_(True)
        sinks = torch.randn(
            num_heads, device="cuda", dtype=torch.bfloat16, generator=gen
        ).requires_grad_(True)
        grad_out = torch.randn(
            out.shape, device="cuda", dtype=torch.bfloat16, generator=gen
        )

        res = apply_attention_sink_rescale(out, lse, sinks)
        res.backward(grad_out)

        # Trainer (with_grad, T=128) and dynamic no_grad generator slices (incl. T=1)
        # must match bit for bit within the default recompile limit.
        slice_sizes = (1, 2, 16, 45, 64)
        no_grad_parts = []
        offset = 0
        with torch.no_grad():
            for size in slice_sizes:
                end = offset + size
                part_lse = lse_ht[:, offset:end].transpose(0, 1)
                no_grad_parts.append(
                    apply_attention_sink_rescale(
                        out.detach()[offset:end], part_lse, sinks.detach()
                    )
                )
                offset = end
        self.assertTrue(torch.equal(res.detach(), torch.cat(no_grad_parts)))

        # Batch invariance on with-grad forward and per-token gradients (128 vs 64 + 64).
        part_res, part_grad_out, part_grad_lse = [], [], []
        for idx in (slice(0, 64), slice(64, 128)):
            out_part = out.detach()[idx].clone().requires_grad_(True)
            lse_part = lse_ht[:, idx].transpose(0, 1).clone().requires_grad_(True)
            sinks_part = sinks.detach().clone().requires_grad_(True)

            res_part = apply_attention_sink_rescale(out_part, lse_part, sinks_part)
            res_part.backward(grad_out[idx])

            part_res.append(res_part.detach())
            part_grad_out.append(out_part.grad.detach())
            part_grad_lse.append(lse_part.grad.detach())

        self.assertTrue(torch.equal(res.detach(), torch.cat(part_res)))
        self.assertTrue(torch.equal(out.grad.detach(), torch.cat(part_grad_out)))
        self.assertTrue(torch.equal(lse.grad.detach(), torch.cat(part_grad_lse)))

        # Forward and gradients match FP64; tight lse.grad tolerance pins the compiled path
        # (eager rounds sink_scale to bf16 and incurs ~3e-2 error on lse.grad).
        out64 = out.detach().double().requires_grad_(True)
        lse64 = lse.detach().double().requires_grad_(True)
        sinks64 = sinks.detach().double().requires_grad_(True)
        res64 = out64 * torch.sigmoid(lse64 - sinks64.view(1, -1)).unsqueeze(-1)
        res64.backward(grad_out.double())

        torch.testing.assert_close(res, res64.bfloat16(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(
            out.grad, out64.grad.bfloat16(), rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(lse.grad, lse64.grad.float(), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(
            sinks.grad, sinks64.grad.bfloat16(), rtol=2e-2, atol=2e-2
        )


if __name__ == "__main__":
    unittest.main()
