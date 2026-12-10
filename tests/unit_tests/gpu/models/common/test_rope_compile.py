# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.rope import ComplexVisionRoPE, CosSinVisionRoPE


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestVisionRoPELocalCompile(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        query = torch.randn(64, 8, 72, device="cuda", dtype=torch.bfloat16)
        key = torch.randn(64, 8, 72, device="cuda", dtype=torch.bfloat16)
        positions = torch.randint(0, 32, (64, 2), device="cuda")
        self.inputs = (
            query,
            key,
            positions,
            torch.randn_like(query),
            torch.randn_like(key),
        )

    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def _vision_rope_cases(self):
        return (
            (
                "cossin",
                CosSinVisionRoPE.Config(dim=72, max_context_length=64),
                True,
            ),
            (
                "complex_interleaved",
                ComplexVisionRoPE.Config(
                    dim=72, max_context_length=64, pair_layout="interleaved"
                ),
                False,
            ),
            (
                "complex_concatenated",
                ComplexVisionRoPE.Config(
                    dim=72, max_context_length=64, pair_layout="concatenated"
                ),
                False,
            ),
        )

    def _run_fwd_bwd(self, rope, query, key, positions, grad_query, grad_key):
        query_leaf = query.detach().clone().requires_grad_()
        key_leaf = key.detach().clone().requires_grad_()

        outputs = rope(query_leaf, key_leaf, positions)
        grads = torch.autograd.grad(
            outputs, (query_leaf, key_leaf), (grad_query, grad_key)
        )
        return (*outputs, *grads)

    def test_forward_and_backward_match_eager(self):
        for name, config, exact in self._vision_rope_cases():
            with self.subTest(variant=name):
                torch._dynamo.reset()
                rope = config.build().cuda()

                LocalCompileConfig().apply()
                eager = self._run_fwd_bwd(rope, *self.inputs)

                LocalCompileConfig(regions=["vision_rope"]).apply()
                compiled = self._run_fwd_bwd(rope, *self.inputs)

                tol = {"rtol": 0, "atol": 0} if exact else {}
                for got, expected in zip(compiled, eager, strict=True):
                    torch.testing.assert_close(got, expected, **tol)

    def test_forward_and_backward_are_batch_invariant(self):
        for name, config, _ in self._vision_rope_cases():
            with self.subTest(variant=name):
                torch._dynamo.reset()
                LocalCompileConfig(regions=["vision_rope"]).apply()
                rope = config.build().cuda()

                full = self._run_fwd_bwd(rope, *self.inputs)
                first, second = (
                    self._run_fwd_bwd(rope, *halves)
                    for halves in zip(
                        *(tensor.chunk(2) for tensor in self.inputs), strict=True
                    )
                )

                for whole, *parts in zip(full, first, second, strict=True):
                    torch.testing.assert_close(whole, torch.cat(parts), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
