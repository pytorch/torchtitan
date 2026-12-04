# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
from functools import partial

import pytest
import torch
import torch.nn as nn

from torchtitan.config import apply_overrides, OverrideConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform.base import convert_config_type
from torchtitan.models.common.activation import Softmax
from torchtitan.models.common.config_utils import make_router_config
from torchtitan.models.common.moe import TokenChoiceTopKRouter
from torchtitan.models.common.moe.moe import BatchWiseLoadBalanceLoss
from torchtitan.models.qwen3 import build_model_config
from torchtitan_recipes.overrides.fused_softmax_topk_router import (
    FusedSoftmaxTopKRouter,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _FixedLogits(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits_TE: torch.Tensor | None = None

    def forward(self, x_TD: torch.Tensor) -> torch.Tensor:
        del x_TD
        assert self.logits_TE is not None
        return self.logits_TE


def _routers(
    *,
    dim: int,
    num_experts: int,
    top_k: int,
    route_norm: bool,
    route_scale: float,
    aux_loss: bool = False,
):
    config = make_router_config(
        dim=dim,
        num_experts=num_experts,
        gate_param_init={"weight": partial(nn.init.normal_, std=0.05)},
        score_func=Softmax.Config(),
        top_k=top_k,
        route_norm=route_norm,
        route_scale=route_scale,
    )
    if aux_loss:
        config = dataclasses.replace(
            config,
            aux_loss=BatchWiseLoadBalanceLoss.Config(
                coeff=1e-3, num_experts=num_experts
            ),
        )
    with torch.device("cuda"):
        stock = config.build()
        fused = convert_config_type(config, FusedSoftmaxTopKRouter).build()
    stock.init_states()
    fused.init_states()
    fused.load_state_dict(stock.state_dict())
    return stock.eval(), fused.eval()


def _logits(kind: str, num_tokens: int, num_experts: int) -> torch.Tensor:
    shape = (num_tokens, num_experts)
    if kind == "normal":
        return torch.randn(shape, device="cuda") * 4
    if kind == "ties":
        return torch.randint(-2, 3, shape, device="cuda").float()
    if kind == "underflow":
        return torch.randn(shape, device="cuda") * 80
    assert kind == "nonfinite"
    logits_TE = torch.randn(shape, device="cuda")
    rows = torch.arange(0, num_tokens, 3, device="cuda")
    cols = torch.randint(0, num_experts, rows.shape, device="cuda")
    logits_TE[rows, cols] = torch.tensor(
        [float("inf"), float("nan")], device="cuda"
    ).repeat(rows.numel())[: rows.numel()]
    return logits_TE


def _assert_bitwise(actual, expected) -> None:
    for a, e in zip(actual, expected, strict=True):
        assert a.dtype == e.dtype and a.shape == e.shape
        if a.dtype == torch.float32:
            assert torch.equal(a.isnan(), e.isnan())
            a, e = a.nan_to_num().view(torch.int32), e.nan_to_num().view(torch.int32)
        assert torch.equal(a, e)


@pytest.mark.parametrize(
    "num_experts, top_k",
    [(8, 2), (64, 1), (160, 6), (512, 10)],
)
@pytest.mark.parametrize("kind", ["normal", "ties", "underflow", "nonfinite"])
@torch.inference_mode()
def test_fused_router_matches_stock_router_bitwise(num_experts, top_k, kind):
    torch.manual_seed(num_experts * 100 + top_k)
    for route_norm, route_scale, with_bias in (
        (True, 1.0, False),
        (False, 2.5, False),
        (True, 2.5, True),
    ):
        stock, fused = _routers(
            dim=16,
            num_experts=num_experts,
            top_k=top_k,
            route_norm=route_norm,
            route_scale=route_scale,
        )
        stock.gate = _FixedLogits()
        fused.gate = _FixedLogits()
        expert_bias_E = (
            torch.randint(-1, 2, (num_experts,), device="cuda").float() * 1e-3
            if with_bias
            else None
        )
        for num_tokens in (1, 7, 128, 2049) + ((5000,) if num_experts == 512 else ()):
            logits_TE = _logits(kind, num_tokens, num_experts)
            stock.gate.logits_TE = logits_TE
            fused.gate.logits_TE = logits_TE
            x_TD = torch.empty(num_tokens, 16, device="cuda")
            _assert_bitwise(fused(x_TD, expert_bias_E), stock(x_TD, expert_bias_E))


@pytest.mark.parametrize(
    "num_experts, top_k",
    [(8, 2), (64, 1), (160, 6)],
)
@pytest.mark.parametrize("kind", ["normal", "ties", "underflow"])
def test_fused_router_training_matches_stock_router_bitwise(num_experts, top_k, kind):
    torch.manual_seed(num_experts * 100 + top_k)
    for route_norm, route_scale, with_bias, aux_loss, with_padding in (
        (True, 1.0, False, True, True),
        (False, 2.5, False, False, False),
        (True, 2.5, True, True, False),
        (True, 1.0, False, False, True),
    ):
        stock, fused = _routers(
            dim=16,
            num_experts=num_experts,
            top_k=top_k,
            route_norm=route_norm,
            route_scale=route_scale,
            aux_loss=aux_loss,
        )
        stock.train()
        fused.train()
        stock.gate = _FixedLogits()
        fused.gate = _FixedLogits()
        expert_bias_E = (
            torch.randint(-1, 2, (num_experts,), device="cuda").float() * 1e-3
            if with_bias
            else None
        )
        for num_tokens in (1, 7, 128, 2049):
            logits_TE = _logits(kind, num_tokens, num_experts)
            padding_mask_T = (
                torch.rand(num_tokens, device="cuda") < 0.2 if with_padding else None
            )
            grad_scores_TK = torch.randn(num_tokens, top_k, device="cuda")
            denominator = torch.tensor(float(num_tokens), device="cuda")
            results = []
            for router in (stock, fused):
                router.gate.logits_TE = logits_TE.clone().requires_grad_(True)
                scores_TK, expert_ids_TK, routing_map_TE = router(
                    torch.empty(num_tokens, 16, device="cuda"),
                    expert_bias_E,
                    padding_mask_T=padding_mask_T,
                    aux_loss_denominator=denominator if aux_loss else None,
                )
                (scores_TK * grad_scores_TK).sum().backward()
                results.append(
                    (
                        scores_TK.detach(),
                        expert_ids_TK,
                        routing_map_TE,
                        router.gate.logits_TE.grad,
                        router.tokens_per_expert_E.clone(),
                    )
                    + ((router.aux_loss.instance_acc.clone(),) if aux_loss else ())
                )
            _assert_bitwise(results[1], results[0])


def test_override_replaces_every_router():
    model = build_model_config("debugmodel_moe", parallelism=ParallelismConfig())
    apply_overrides(
        OverrideConfig(
            imports=[
                "torchtitan_recipes.overrides.fused_softmax_topk_router."
                "fused_softmax_topk_router"
            ]
        ),
        model,
    )
    routers = [router for _, router, *_ in model.traverse(TokenChoiceTopKRouter.Config)]
    assert routers and all(
        type(router) is FusedSoftmaxTopKRouter.Config for router in routers
    )
