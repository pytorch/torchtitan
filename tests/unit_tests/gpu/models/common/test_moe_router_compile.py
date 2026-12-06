# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch_remat as remat
from torch._inductor.utils import run_and_get_code

from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import Sigmoid, Softmax
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe.moe import (
    BatchWiseLoadBalanceLoss,
    MicrobatchWiseLoadBalanceLoss,
    TokenChoiceTopKRouter,
)


def _sort_by_expert_id(
    scores_TK: torch.Tensor, ids_TK: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    order = ids_TK.argsort(dim=-1)
    return scores_TK.gather(-1, order), ids_TK.gather(-1, order)


class _RouterBlock(Module):
    def __init__(self, router: TokenChoiceTopKRouter) -> None:
        super().__init__()
        self.router = router

    def forward(
        self,
        hidden_TD: torch.Tensor,
        expert_weights_TE: torch.Tensor,
        bias_E: torch.Tensor | None,
        padding_mask_T: torch.Tensor | None,
        aux_denominator: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scores_TK, ids_TK, routing_map_TE = self.router(
            hidden_TD,
            bias_E,
            padding_mask_T=padding_mask_T,
            aux_loss_denominator=aux_denominator,
        )
        weighted = (scores_TK * expert_weights_TE.gather(-1, ids_TK)).sum()
        return weighted, scores_TK, ids_TK, routing_map_TE


class _RouterModel(Module):
    def __init__(self, router: TokenChoiceTopKRouter) -> None:
        super().__init__()
        self.layers = nn.ModuleDict({"0": _RouterBlock(router)})

    def forward(self, *args):
        return self.layers["0"](*args)


def _block_saved_summary(loss: torch.Tensor) -> str:
    """Return the per-block saved-tensors summary line from torch_remat."""
    report = remat.format_saved_tensors_report(loss)
    assert "routing_decision" in report
    for line in report.splitlines():
        if line.startswith("layers.0:"):
            return line
    raise AssertionError(f"layers.0 line missing from remat report:\n{report}")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestMoERouterCompile(unittest.TestCase):
    def tearDown(self) -> None:
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_compiled_router_matches_eager_and_preserves_remat(self) -> None:
        torch.manual_seed(0)
        device = torch.device("cuda")
        cases = (
            (Softmax, False, None, True, 1.0, False, FullActivationRematConfig()),
            (
                Softmax,
                False,
                BatchWiseLoadBalanceLoss.Config(num_experts=64, coeff=0.01),
                True,
                1.0,
                True,
                DefaultActivationRematConfig(),
            ),
            (
                Sigmoid,
                True,
                MicrobatchWiseLoadBalanceLoss.Config(coeff=0.01),
                False,
                2.5,
                True,
                FullActivationRematConfig(),
            ),
        )

        for (
            score_cls,
            use_bias,
            aux_loss_config,
            route_norm,
            route_scale,
            use_padding_mask,
            remat_config,
        ) in cases:
            with self.subTest(
                score=score_cls.__name__,
                bias=use_bias,
                aux=type(aux_loss_config).__name__ if aux_loss_config else None,
                norm=route_norm,
                pad=use_padding_mask,
                remat=type(remat_config).__name__,
            ):
                router_config = TokenChoiceTopKRouter.Config(
                    num_experts=64,
                    gate=HiMidLoLinear.Config(
                        in_features=128, out_features=64, bias=False
                    ),
                    top_k=8,
                    score_func=score_cls.Config(),
                    route_norm=route_norm,
                    route_scale=route_scale,
                    aux_loss=aux_loss_config,
                )
                router = router_config.build().to(device)
                torch.nn.init.normal_(router.gate.weight, std=0.02)
                model = _RouterModel(router)
                remat_config.apply(model)

                bias_E = (
                    torch.randn(64, device=device, dtype=torch.float32) * 0.01
                    if use_bias
                    else None
                )
                x0_TD = torch.randn(256, 128, device=device, dtype=torch.bfloat16)
                padding_mask_T = (
                    torch.arange(256, device=device) >= 220
                    if use_padding_mask
                    else None
                )
                # Use expert-indexed upstream weights so loss/grads are invariant
                # to topk(sorted=False) slot permutations.
                expert_weights_TE = torch.randn(256, 64, device=device)
                aux_denominator = (
                    torch.tensor(220.0, device=device) if aux_loss_config else None
                )

                results = {}
                for compiled in (False, True):
                    torch._dynamo.reset()
                    LocalCompileConfig(
                        regions=["moe_router"] if compiled else []
                    ).apply()
                    x_TD = x0_TD.clone().requires_grad_(True)
                    router.tokens_per_expert_E.zero_()

                    with patch.object(
                        router, "_select_experts", wraps=router._select_experts
                    ) as select_experts:
                        (
                            loss,
                            scores_TK,
                            ids_TK,
                            routing_map_TE,
                        ), codes = run_and_get_code(
                            model,
                            x_TD,
                            expert_weights_TE,
                            bias_E,
                            padding_mask_T,
                            aux_denominator,
                        )
                        saved_summary = _block_saved_summary(loss)
                        grad_x_TD, grad_w_ED = torch.autograd.grad(
                            loss, (x_TD, router.gate.weight)
                        )

                    self.assertEqual(select_experts.call_count, 1)
                    if compiled:
                        self.assertGreater(len(codes), 0)
                    else:
                        self.assertEqual(len(codes), 0)

                    sorted_scores, sorted_ids = _sort_by_expert_id(
                        scores_TK.detach(), ids_TK.detach()
                    )
                    results[compiled] = (
                        sorted_scores,
                        sorted_ids,
                        routing_map_TE.detach(),
                        grad_x_TD.detach(),
                        grad_w_ED.detach(),
                        router.tokens_per_expert_E.detach().clone(),
                        saved_summary,
                    )

                (
                    eager_scores,
                    eager_ids,
                    eager_rmap,
                    eager_dx,
                    eager_dw,
                    eager_counts,
                    eager_saved_summary,
                ) = results[False]
                (
                    comp_scores,
                    comp_ids,
                    comp_rmap,
                    comp_dx,
                    comp_dw,
                    comp_counts,
                    comp_saved_summary,
                ) = results[True]

                self.assertEqual(comp_saved_summary, eager_saved_summary)
                torch.testing.assert_close(comp_ids, eager_ids, rtol=0, atol=0)
                torch.testing.assert_close(comp_rmap, eager_rmap, rtol=0, atol=0)
                torch.testing.assert_close(comp_counts, eager_counts, rtol=0, atol=0)
                torch.testing.assert_close(
                    comp_scores, eager_scores, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(comp_dx, eager_dx, rtol=5e-4, atol=5e-4)
                torch.testing.assert_close(comp_dw, eager_dw, rtol=5e-4, atol=5e-4)

    def test_compiled_inference_mode_and_dynamic_token_counts(self) -> None:
        torch.manual_seed(1)
        device = torch.device("cuda")
        router = (
            TokenChoiceTopKRouter.Config(
                num_experts=64,
                gate=HiMidLoLinear.Config(in_features=128, out_features=64, bias=False),
                top_k=8,
                score_func=Softmax.Config(),
                route_norm=True,
            )
            .build()
            .to(device)
        )
        torch.nn.init.normal_(router.gate.weight, std=0.02)
        router.eval()

        inputs = [
            torch.randn(num_tokens, 128, device=device, dtype=torch.bfloat16)
            for num_tokens in (1, 64, 256)
        ]

        LocalCompileConfig(regions=[]).apply()
        with torch.inference_mode():
            eager_outs = [_sort_by_expert_id(*router(x)[:2]) for x in inputs]

        torch._dynamo.reset()
        LocalCompileConfig(regions=["moe_router"]).apply()
        with torch.inference_mode():
            (_, _, _), codes = run_and_get_code(router, inputs[0])
            self.assertGreater(len(codes), 0)
            comp_outs = [_sort_by_expert_id(*router(x)[:2]) for x in inputs]

        for (comp_sc, comp_id), (eager_sc, eager_id) in zip(
            comp_outs, eager_outs, strict=True
        ):
            torch.testing.assert_close(comp_id, eager_id, rtol=0, atol=0)
            torch.testing.assert_close(comp_sc, eager_sc, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
