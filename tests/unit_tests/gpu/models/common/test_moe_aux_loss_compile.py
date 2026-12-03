# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from torch._inductor.utils import run_and_get_code

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.moe.moe import (
    _microbatch_load_balance_local_stats,
    BatchWiseLoadBalanceLoss,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestMoEAuxLossLocalCompile(unittest.TestCase):
    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_forward_and_backward_match_eager(self):
        generator = torch.Generator(device="cuda").manual_seed(0)
        scores_TE = torch.rand(
            128,
            64,
            device="cuda",
            dtype=torch.float32,
            generator=generator,
            requires_grad=True,
        )
        expert_ids_TK = torch.topk(
            scores_TE.detach(), k=8, dim=-1, sorted=False
        ).indices
        routing_map_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(
            -1, expert_ids_TK, True
        )
        padding_mask_T = torch.zeros(128, device="cuda", dtype=torch.bool)
        padding_mask_T[::11] = True
        grad_prob_sums_E = torch.randn(
            64,
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )

        LocalCompileConfig().apply()
        eager_counts_E, eager_prob_sums_E = _microbatch_load_balance_local_stats(
            scores_TE,
            routing_map_TE,
            padding_mask_T,
        )
        eager_grad_TE = torch.autograd.grad(
            eager_prob_sums_E, scores_TE, grad_prob_sums_E
        )[0]

        LocalCompileConfig(regions=["moe_aux_loss"]).apply()
        compiled_counts_E, compiled_prob_sums_E = _microbatch_load_balance_local_stats(
            scores_TE,
            routing_map_TE,
            padding_mask_T,
        )
        compiled_grad_TE = torch.autograd.grad(
            compiled_prob_sums_E, scores_TE, grad_prob_sums_E
        )[0]

        torch.testing.assert_close(compiled_counts_E, eager_counts_E, rtol=0, atol=0)
        torch.testing.assert_close(
            compiled_prob_sums_E, eager_prob_sums_E, rtol=1e-6, atol=1e-5
        )
        torch.testing.assert_close(
            compiled_grad_TE,
            eager_grad_TE,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_batchwise_load_balance_loss_compiled_matches_eager(self):
        generator = torch.Generator(device="cuda").manual_seed(1)
        scores_TE = torch.softmax(
            torch.randn(
                128, 64, device="cuda", dtype=torch.float32, generator=generator
            ),
            dim=-1,
        )
        expert_ids_TK = torch.topk(scores_TE, k=8, dim=-1, sorted=False).indices
        routing_map_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(
            -1, expert_ids_TK, True
        )
        padding_mask_T = torch.zeros(128, device="cuda", dtype=torch.bool)
        padding_mask_T[::11] = True
        carrier_TD = torch.randn(
            128, 32, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        denominator = torch.tensor(float((~padding_mask_T).sum().item()), device="cuda")

        aux_loss = (
            BatchWiseLoadBalanceLoss.Config(num_experts=64, coeff=0.01).build().cuda()
        )

        def run_step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            scores = scores_TE.detach().clone().requires_grad_(True)
            carrier = carrier_TD.detach().clone().requires_grad_(True)
            out = aux_loss(
                scores,
                routing_map_TE,
                carrier=carrier,
                padding_mask_T=padding_mask_T,
                denominator=denominator,
            )
            out.sum().backward()
            assert scores.grad is not None
            return (
                scores.grad.clone(),
                aux_loss._cumulative_expert_counts_E.clone(),
                aux_loss.instance_acc.clone(),
            )

        LocalCompileConfig().apply()
        aux_loss._reset_accumulators()
        eager_grad, eager_counts, eager_metric = run_step()

        LocalCompileConfig(regions=["moe_aux_loss"]).apply()
        aux_loss._reset_accumulators()
        (compiled_grad, compiled_counts, compiled_metric), codes = run_and_get_code(
            run_step
        )

        self.assertGreater(len(codes), 0)
        torch.testing.assert_close(compiled_counts, eager_counts, rtol=0, atol=0)
        torch.testing.assert_close(compiled_metric, eager_metric, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(compiled_grad, eager_grad, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
