# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from torch._inductor.utils import run_and_get_code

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
        generator = torch.Generator(device="cuda").manual_seed(0)
        num_tokens, num_heads, head_dim = 128, 64, 64
        out = torch.randn(
            num_tokens,
            num_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        ).requires_grad_(True)
        # Varlen and vLLM pass lse as a transposed [T, H] view of [H, T].
        lse_ht = torch.randn(
            num_heads,
            num_tokens,
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
        lse = lse_ht.transpose(0, 1).detach().requires_grad_(True)
        sinks = torch.randn(
            num_heads, device="cuda", dtype=torch.bfloat16, generator=generator
        ).requires_grad_(True)
        grad_out = torch.randn(
            out.shape, device="cuda", dtype=torch.bfloat16, generator=generator
        )

        output, codes = run_and_get_code(apply_attention_sink_rescale, out, lse, sinks)
        self.assertGreater(len(codes), 0)
        output.backward(grad_out)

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

        torch.testing.assert_close(
            output.detach(), torch.cat(no_grad_parts), rtol=0, atol=0
        )

        # Batch invariance on with-grad forward and per-token gradients (128 vs 64 + 64).
        output_parts, part_grad_out, part_grad_lse = [], [], []
        for token_slice in (slice(0, 64), slice(64, 128)):
            out_part = out.detach()[token_slice].clone().requires_grad_(True)
            lse_part = (
                lse_ht[:, token_slice].transpose(0, 1).clone().requires_grad_(True)
            )
            sinks_part = sinks.detach().clone().requires_grad_(True)

            res_part = apply_attention_sink_rescale(out_part, lse_part, sinks_part)
            res_part.backward(grad_out[token_slice])

            output_parts.append(res_part.detach())
            part_grad_out.append(out_part.grad.detach())
            part_grad_lse.append(lse_part.grad.detach())

        torch.testing.assert_close(
            output.detach(), torch.cat(output_parts), rtol=0, atol=0
        )
        torch.testing.assert_close(
            out.grad.detach(), torch.cat(part_grad_out), rtol=0, atol=0
        )
        torch.testing.assert_close(
            lse.grad.detach(), torch.cat(part_grad_lse), rtol=0, atol=0
        )

        # Forward and gradients match fp64. sink_scale stays fp32 until the output,
        # so lse.grad holds 1e-3.
        out64 = out.detach().double().requires_grad_(True)
        lse64 = lse.detach().double().requires_grad_(True)
        sinks64 = sinks.detach().double().requires_grad_(True)
        res64 = out64 * torch.sigmoid(lse64 - sinks64.view(1, -1)).unsqueeze(-1)
        res64.backward(grad_out.double())

        torch.testing.assert_close(output, res64.bfloat16(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(
            out.grad, out64.grad.bfloat16(), rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(lse.grad, lse64.grad.float(), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(
            sinks.grad, sinks64.grad.bfloat16(), rtol=2e-2, atol=2e-2
        )


if __name__ == "__main__":
    unittest.main()
