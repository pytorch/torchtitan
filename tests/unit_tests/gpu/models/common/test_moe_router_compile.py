# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch_remat as remat
from torch._inductor.utils import run_and_get_code

from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common.activation import Sigmoid, Softmax
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe.moe import (
    BatchWiseLoadBalanceLoss,
    MicrobatchWiseLoadBalanceLoss,
    TokenChoiceTopKRouter,
)


def _extract_layer_saved_summary(report: str) -> str:
    for line in report.splitlines():
        if line.strip().startswith("layers.0:"):
            return line.strip()
    raise AssertionError(f"Expected 'layers.0:' summary in remat report:\n{report}")


class _RouterLayer(Module):
    def __init__(self, router: TokenChoiceTopKRouter) -> None:
        super().__init__()
        self.router = router

    def forward(
        self,
        x_TD: torch.Tensor,
        expert_bias_E: torch.Tensor | None,
        padding_mask_T: torch.Tensor | None,
        denominator: torch.Tensor | None,
    ):
        return self.router(
            x_TD,
            expert_bias_E=expert_bias_E,
            padding_mask_T=padding_mask_T,
            aux_loss_denominator=denominator,
        )


class _RematModel(Module):
    def __init__(self, router: TokenChoiceTopKRouter) -> None:
        super().__init__()
        self.layers = ModuleList([_RouterLayer(router)])

    def forward(
        self,
        x_TD: torch.Tensor,
        expert_bias_E: torch.Tensor | None,
        padding_mask_T: torch.Tensor | None,
        denominator: torch.Tensor | None,
    ):
        return self.layers[0](x_TD, expert_bias_E, padding_mask_T, denominator)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestMoERouterCompile(unittest.TestCase):
    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_compiled_router_matches_eager_and_preserves_remat_bytes(self):
        num_tokens, dim, num_experts, top_k = 128, 64, 32, 4
        cases = [
            dict(
                score_cls=Softmax,
                use_bias=False,
                aux_loss_config=None,
                route_norm=True,
                route_scale=1.0,
                use_padding_mask=False,
                remat_config=FullActivationRematConfig(),
            ),
            dict(
                score_cls=Softmax,
                use_bias=False,
                aux_loss_config=BatchWiseLoadBalanceLoss.Config(
                    coeff=1e-2, num_experts=num_experts
                ),
                route_norm=True,
                route_scale=1.0,
                use_padding_mask=True,
                remat_config=FullActivationRematConfig(),
            ),
            dict(
                score_cls=Sigmoid,
                use_bias=True,
                aux_loss_config=MicrobatchWiseLoadBalanceLoss.Config(coeff=1e-2),
                route_norm=False,
                route_scale=2.5,
                use_padding_mask=True,
                remat_config=DefaultActivationRematConfig(),
            ),
        ]

        for idx, case in enumerate(cases):
            with self.subTest(case=idx, score=case["score_cls"].__name__):
                torch.manual_seed(idx)
                x_base = torch.randn(
                    num_tokens, dim, device="cuda", dtype=torch.bfloat16
                )
                bias = (
                    torch.randn(num_experts, device="cuda", dtype=torch.float32) * 0.1
                    if case["use_bias"]
                    else None
                )
                padding_mask = (
                    (torch.arange(num_tokens, device="cuda") % 11 == 0)
                    if case["use_padding_mask"]
                    else None
                )
                denominator = (
                    torch.tensor(float(num_tokens), device="cuda")
                    if case["aux_loss_config"] is not None
                    else None
                )
                # Expert-indexed weights keep loss/grads invariant to topk(sorted=False) order.
                expert_weights = torch.randn(
                    num_tokens, num_experts, device="cuda", dtype=torch.float32
                )
                gate_weight = torch.randn(
                    num_experts, dim, device="cuda", dtype=torch.bfloat16
                )

                arms = {}
                for compiled in (False, True):
                    torch._dynamo.reset()
                    LocalCompileConfig(
                        regions=["moe_router"] if compiled else []
                    ).apply()

                    router_cfg = TokenChoiceTopKRouter.Config(
                        gate=HiMidLoLinear.Config(
                            in_features=dim, out_features=num_experts, bias=False
                        ),
                        num_experts=num_experts,
                        score_func=case["score_cls"].Config(),
                        top_k=top_k,
                        route_norm=case["route_norm"],
                        route_scale=case["route_scale"],
                        aux_loss=case["aux_loss_config"],
                    )
                    router = router_cfg.build().cuda()
                    router.gate.to(torch.bfloat16)
                    router.init_states(buffer_device=torch.device("cuda"))
                    with torch.no_grad():
                        router.gate.weight.copy_(gate_weight)
                    model = _RematModel(router)
                    case["remat_config"].apply(model, block_container_fqns=["layers"])

                    x_leaf = x_base.detach().clone().requires_grad_(True)
                    if compiled:
                        (scores, ids, routing_map), codes = run_and_get_code(
                            model, x_leaf, bias, padding_mask, denominator
                        )
                        self.assertGreater(len(codes), 0)
                    else:
                        scores, ids, routing_map = model(
                            x_leaf, bias, padding_mask, denominator
                        )
                    grad_weights = expert_weights.gather(dim=-1, index=ids)
                    loss = (scores * grad_weights).sum()
                    saved_summary = _extract_layer_saved_summary(
                        remat.format_saved_tensors_report(loss)
                    )
                    loss.backward()

                    sort_order = ids.argsort(dim=-1)
                    arms[compiled] = dict(
                        scores=scores.gather(-1, sort_order).detach(),
                        ids=ids.gather(-1, sort_order).detach(),
                        routing_map=routing_map.detach(),
                        grad_x=x_leaf.grad.detach(),
                        grad_gate_weight=router.gate.weight.grad.detach(),
                        saved_summary=saved_summary,
                    )

                eager, compiled_arm = arms[False], arms[True]
                self.assertEqual(compiled_arm["saved_summary"], eager["saved_summary"])

                for name in ("ids", "routing_map"):
                    torch.testing.assert_close(
                        compiled_arm[name], eager[name], rtol=0, atol=0
                    )

                torch.testing.assert_close(
                    compiled_arm["scores"], eager["scores"], rtol=1e-5, atol=1e-5
                )
                for name in ("grad_x", "grad_gate_weight"):
                    torch.testing.assert_close(
                        compiled_arm[name], eager[name], rtol=5e-4, atol=5e-4
                    )


if __name__ == "__main__":
    unittest.main()
