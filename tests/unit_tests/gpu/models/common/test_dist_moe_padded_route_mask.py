# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.dist_moe.routed_experts import _mask_padded_routes


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDistMoePaddedRouteMaskLocalCompile(unittest.TestCase):
    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def _run(self, expert_ids_TK, scores_TK, padding_mask_T, grad_TK):
        scores_TK = scores_TK.detach().requires_grad_()
        masked_ids_TK, masked_scores_TK = _mask_padded_routes(
            expert_ids_TK, scores_TK, padding_mask_T
        )
        (grad_scores_TK,) = torch.autograd.grad(masked_scores_TK, scores_TK, grad_TK)
        return masked_ids_TK, masked_scores_TK.detach(), grad_scores_TK

    def test_forward_and_backward_match_eager_bitwise(self):
        generator = torch.Generator(device="cuda").manual_seed(0)
        for dtype in (torch.float32, torch.bfloat16):
            cases = []
            for num_tokens in (64, 37, 1):
                expert_ids_TK = torch.randint(
                    0, 64, (num_tokens, 8), device="cuda", generator=generator
                )
                scores_TK = torch.randn(
                    num_tokens, 8, device="cuda", generator=generator
                ).to(dtype)
                padding_mask_T = (
                    torch.rand(num_tokens, device="cuda", generator=generator) < 0.3
                )
                padding_mask_T[-1] = True
                grad_TK = torch.randn(
                    num_tokens, 8, device="cuda", generator=generator
                ).to(dtype)
                cases.append((expert_ids_TK, scores_TK, padding_mask_T, grad_TK))

            LocalCompileConfig().apply()
            expected = [self._run(*case) for case in cases]
            LocalCompileConfig(regions=["dist_moe_padded_route_mask"]).apply()
            actual = [self._run(*case) for case in cases]

            for eager, compiled in zip(expected, actual, strict=True):
                for eager_TK, compiled_TK in zip(eager, compiled, strict=True):
                    self.assertEqual(compiled_TK.dtype, eager_TK.dtype)
                    self.assertTrue(
                        torch.equal(
                            compiled_TK.view(torch.uint8), eager_TK.view(torch.uint8)
                        )
                    )


if __name__ == "__main__":
    unittest.main()
