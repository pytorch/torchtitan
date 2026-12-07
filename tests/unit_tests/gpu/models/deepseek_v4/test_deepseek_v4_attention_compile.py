# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.deepseek_v4 import build_model_config

TOKENS = 1027


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestAttentionRoPELocalCompile(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        attention_config = (
            build_model_config("debugmodel", parallelism=ParallelismConfig())
            .layers[2]
            .attention
        )
        with torch.device("cuda"):
            self.attention = attention_config.build()
            self.attention.init_states(buffer_device=torch.device("cuda"))

        self.positions = torch.randperm(TOKENS, device="cuda")
        heads, head_dim = self.attention.n_heads, self.attention.head_dim
        self.q = torch.randn(TOKENS, heads, head_dim, device="cuda").bfloat16()
        self.kv = torch.randn(TOKENS, head_dim, device="cuda").bfloat16()
        # Match gather_attn's head-major output strides (D, T * D, 1).
        self.o_head_major = (
            torch.randn(1, heads, TOKENS, head_dim, device="cuda")
            .bfloat16()
            .squeeze(0)
            .transpose(0, 1)
        )

    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def _run(self, fn, *inputs):
        grad_inputs = [tensor.detach().clone().requires_grad_() for tensor in inputs]
        outputs = fn(*grad_inputs, self.positions)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)

        generator = torch.Generator(device="cuda").manual_seed(1)
        grad_outputs = [
            torch.randn(out.shape, dtype=out.dtype, device="cuda", generator=generator)
            for out in outputs
        ]
        grads = torch.autograd.grad(outputs, grad_inputs, grad_outputs)
        return (*outputs, *grads)

    def _compiled_and_eager(self, region, fn, *inputs):
        LocalCompileConfig().apply()
        eager = self._run(fn, *inputs)

        # Include "rope" to exercise the production nested-compile path.
        LocalCompileConfig(regions=["rope", region]).apply()
        return self._run(fn, *inputs), eager

    def test_q_norm_rope_matches_eager(self):
        compiled, eager = self._compiled_and_eager(
            "q_norm_rope", self.attention._q_norm_rope, self.q, self.kv
        )

        # The compiled per-head RMS keeps fp32 intermediates; eager squares in bf16.
        for actual, expected in zip(compiled, eager, strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    def test_inverse_partial_rope_matches_eager(self):
        compiled, eager = self._compiled_and_eager(
            "inverse_partial_rope",
            self.attention._inverse_partial_rope,
            self.o_head_major,
        )

        for actual, expected in zip(compiled, eager, strict=True):
            torch.testing.assert_close(actual, expected)

        # o is stored group-major so wo_a's einsum runs a plain bmm.
        self.assertTrue(compiled[0].transpose(0, 1).is_contiguous())
        self.assertTrue(eager[0].transpose(0, 1).is_contiguous())

    def test_inverse_partial_rope_batch_invariant(self):
        LocalCompileConfig(regions=["rope", "inverse_partial_rope"]).apply()
        full_in = self.o_head_major.detach().clone().requires_grad_()
        full_out = self.attention._inverse_partial_rope(full_in, self.positions)
        grad_out = torch.randn_like(full_out)
        (full_grad,) = torch.autograd.grad(full_out, full_in, grad_out)

        half = TOKENS // 2
        half_in = self.o_head_major[:half].detach().clone().requires_grad_()
        half_out = self.attention._inverse_partial_rope(half_in, self.positions[:half])
        (half_grad,) = torch.autograd.grad(half_out, half_in, grad_out[:half])

        self.assertTrue(torch.equal(full_out[:half], half_out))
        self.assertTrue(torch.equal(full_grad[:half], half_grad))


if __name__ == "__main__":
    unittest.main()
