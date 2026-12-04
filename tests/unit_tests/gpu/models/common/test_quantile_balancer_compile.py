# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.moe.moe import QuantileBalancer


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestQuantileBalancerLocalCompile(unittest.TestCase):
    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_compiled_histogram_matches_eager(self):
        """Kimi K3 sizes: without eager division rounding, a few tokens change bins."""
        num_experts, top_k, num_bins = 384, 8, 1000
        generator = torch.Generator(device="cuda").manual_seed(0)
        inputs = []
        # The second size recompiles with a dynamic T, as training does.
        for num_tokens in (1024, 2048):
            scores_TE = torch.rand(
                num_tokens, num_experts, device="cuda", generator=generator
            )
            expert_bias_E = 0.1 * torch.randn(
                num_experts, device="cuda", generator=generator
            )
            biased_scores_TE = scores_TE + expert_bias_E
            cutoff_T1 = biased_scores_TE.topk(top_k + 1, dim=-1).values[:, top_k:]
            padding_mask_T = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")
            padding_mask_T[::7] = True
            inputs.append((scores_TE, cutoff_T1, expert_bias_E, padding_mask_T))

        histograms = {}
        for regions in ([], ["quantile_balancer"]):
            LocalCompileConfig(regions=regions).apply()
            balancer = (
                QuantileBalancer.Config(
                    num_experts=num_experts, top_k=top_k, num_bins=num_bins
                )
                .build()
                .cuda()
            )
            histograms[tuple(regions)] = []
            for scores_TE, cutoff_T1, expert_bias_E, padding_mask_T in inputs:
                balancer.observe(scores_TE, cutoff_T1, expert_bias_E, padding_mask_T)
                histograms[tuple(regions)].append(
                    balancer.required_bias_histogram_EB.clone()
                )

        for eager_EB, compiled_EB in zip(
            histograms[()], histograms[("quantile_balancer",)], strict=True
        ):
            torch.testing.assert_close(compiled_EB, eager_EB, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
