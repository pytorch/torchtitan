# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import NamedTuple

import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models import deepseek_v3, kimi_k2_7, kimi_k3, muse_spark, qwen3_5
from torchtitan.models.common.moe import (
    QuantileBalancedTopKRouter,
    TokenChoiceTopKRouter,
)

TOKENS = 256


class _RouterRunOutputs(NamedTuple):
    topk_scores: torch.Tensor
    topk_ids: torch.Tensor
    routing_map: torch.Tensor
    tokens_per_expert: torch.Tensor
    x_grad: torch.Tensor
    gate_weight_grad: torch.Tensor
    extra_buffers: tuple[torch.Tensor, ...]


def _flavor_router(model_config) -> TokenChoiceTopKRouter:
    """The last layer's router of a full-size flavor, on CUDA, with a bf16 gate."""
    config = model_config.layers[-1].feed_forward.router
    with torch.device("cuda"):
        router = config.build()
    router.init_states(buffer_device=torch.device("cuda"))
    with torch.no_grad():
        router.gate.weight.normal_(std=0.02)
    router.gate.to(torch.bfloat16)
    return router


# Entries: (router builder, pass expert_bias_E).
FLAVOR_ROUTERS = {
    # Softmax + route_norm + BatchWiseLoadBalanceLoss; no expert bias.
    "Qwen3.5-35B-A3B": (
        lambda: _flavor_router(
            qwen3_5.build_model_config("35B-A3B", parallelism=ParallelismConfig())
        ),
        False,
    ),
    # Sigmoid + route_norm + group-limited top-k (8 groups, 4 kept) + MicrobatchWiseLoadBalanceLoss.
    "DeepSeek-V3 671B": (
        lambda: _flavor_router(
            deepseek_v3.build_model_config("671B", parallelism=ParallelismConfig())
        ),
        True,
    ),
    # Sigmoid + route_norm.
    "Kimi-K2.5": (
        lambda: _flavor_router(
            kimi_k2_7.build_model_config("Kimi-K2.5", parallelism=ParallelismConfig())
        ),
        True,
    ),
    # Scaled sigmoid + route_norm.
    "Muse Spark 816B-A42B": (
        lambda: _flavor_router(muse_spark.build_model_config("816B-A42B")),
        True,
    ),
    # QuantileBalancedTopKRouter: sigmoid + top-16 of 896 + histogram observe.
    "Kimi K3": (
        lambda: _flavor_router(
            kimi_k3.build_model_config("Kimi-K3", parallelism=ParallelismConfig())
        ),
        True,
    ),
}


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestTokenChoiceRouterLocalCompile(unittest.TestCase):
    def tearDown(self):
        LocalCompileConfig(regions=[]).apply()
        torch._dynamo.reset()

    def _run(
        self,
        router,
        x,
        expert_bias_E=None,
        padding_mask_T=None,
        *,
        zero_main_grad: bool = False,
    ) -> _RouterRunOutputs:
        router.tokens_per_expert_E.zero_()
        if router.aux_loss is not None:
            router.aux_loss._reset_accumulators()
        if isinstance(router, QuantileBalancedTopKRouter):
            router.quantile_balancer.required_bias_histogram_EB.zero_()

        x = x.detach().requires_grad_()
        topk_scores_TK, topk_ids_TK, routing_map_TE = router(
            x,
            expert_bias_E=expert_bias_E,
            padding_mask_T=padding_mask_T,
            aux_loss_denominator=torch.tensor(float(TOKENS), device="cuda"),
        )

        # Compare per token in expert-id order: topk's id order is unspecified.
        order_TK = topk_ids_TK.argsort(dim=-1)
        topk_scores_TK = topk_scores_TK.gather(-1, order_TK)
        if zero_main_grad:
            grad_TK = torch.zeros_like(topk_scores_TK)
        else:
            generator = torch.Generator(device="cuda").manual_seed(1)
            grad_TK = torch.randn(
                topk_scores_TK.shape, device="cuda", generator=generator
            )
        topk_scores_TK.backward(grad_TK)

        extra_buffers: list[torch.Tensor] = []
        if router.aux_loss is not None:
            extra_buffers.extend(buffer.clone() for buffer in router.aux_loss.buffers())
        if isinstance(router, QuantileBalancedTopKRouter):
            extra_buffers.append(
                router.quantile_balancer.required_bias_histogram_EB.clone()
            )

        outputs = _RouterRunOutputs(
            topk_scores=topk_scores_TK.detach(),
            topk_ids=topk_ids_TK.gather(-1, order_TK),
            routing_map=routing_map_TE,
            tokens_per_expert=router.tokens_per_expert_E.clone(),
            x_grad=x.grad.clone(),
            gate_weight_grad=router.gate.weight.grad.clone(),
            extra_buffers=tuple(extra_buffers),
        )
        router.zero_grad(set_to_none=True)
        return outputs

    def test_flavor_routers_match_eager(self):
        """Full-size flavor routers: compiled fwd + bwd matches eager, with and without padding."""
        # Padding rows stay in routing_map_TE; stats exclude them.
        padded_T = torch.arange(TOKENS, device="cuda") % 11 == 0

        for flavor, (build_router, uses_bias) in FLAVOR_ROUTERS.items():
            for padding_mask_T in (None, padded_T):
                with self.subTest(flavor=flavor, padded=padding_mask_T is not None):
                    torch.manual_seed(0)
                    router = build_router()
                    dim = router.gate.weight.shape[1]
                    x = torch.randn(TOKENS, dim, device="cuda", dtype=torch.bfloat16)
                    expert_bias_E = (
                        1e-3 * torch.randn(router.num_experts, device="cuda")
                        if uses_bias
                        else None
                    )

                    LocalCompileConfig(regions=[]).apply()
                    eager = self._run(router, x, expert_bias_E, padding_mask_T)

                    LocalCompileConfig(regions=["moe_router_topk"]).apply()
                    compiled = self._run(router, x, expert_bias_E, padding_mask_T)
                    torch._dynamo.reset()

                    for actual, expected in zip(compiled[:-1], eager[:-1], strict=True):
                        torch.testing.assert_close(actual, expected)
                    for actual, expected in zip(
                        compiled.extra_buffers, eager.extra_buffers, strict=True
                    ):
                        torch.testing.assert_close(actual, expected)

                    # bf16's default rtol (1.6e-2) lets a 1% error pass; bound rel L2 tighter.
                    for actual, expected in (
                        (compiled.x_grad, eager.x_grad),
                        (compiled.gate_weight_grad, eager.gate_weight_grad),
                    ):
                        error_l2 = (actual - expected).float().norm()
                        self.assertLess(
                            (error_l2 / expected.float().norm()).item(), 1e-3
                        )

    def test_aux_loss_backward_matches_eager(self):
        """Isolate the compiled aux-loss backward gradient (zero main-path grad)."""
        padded_T = torch.arange(TOKENS, device="cuda") % 11 == 0

        for flavor in ("Qwen3.5-35B-A3B", "DeepSeek-V3 671B"):
            build_router, uses_bias = FLAVOR_ROUTERS[flavor]
            for padding_mask_T in (None, padded_T):
                with self.subTest(flavor=flavor, padded=padding_mask_T is not None):
                    torch.manual_seed(0)
                    router = build_router()
                    dim = router.gate.weight.shape[1]
                    x = torch.randn(TOKENS, dim, device="cuda", dtype=torch.bfloat16)
                    expert_bias_E = (
                        1e-3 * torch.randn(router.num_experts, device="cuda")
                        if uses_bias
                        else None
                    )

                    LocalCompileConfig(regions=[]).apply()
                    eager = self._run(
                        router, x, expert_bias_E, padding_mask_T, zero_main_grad=True
                    )

                    LocalCompileConfig(regions=["moe_router_topk"]).apply()
                    compiled = self._run(
                        router, x, expert_bias_E, padding_mask_T, zero_main_grad=True
                    )
                    torch._dynamo.reset()

                    self.assertGreater(compiled.x_grad.float().norm().item(), 0.0)
                    if padding_mask_T is not None:
                        self.assertEqual(
                            compiled.x_grad[padding_mask_T].abs().max().item(), 0.0
                        )
                    for actual, expected in (
                        (compiled.x_grad, eager.x_grad),
                        (compiled.gate_weight_grad, eager.gate_weight_grad),
                    ):
                        error_l2 = (actual - expected).float().norm()
                        self.assertLess(
                            (error_l2 / expected.float().norm()).item(), 1e-3
                        )


if __name__ == "__main__":
    unittest.main()
