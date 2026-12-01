# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Router replay keeps the forced decision but recomputes differentiable weights."""

import copy

import pytest
import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.common.activation import Sigmoid, Softmax
from torchtitan.models.common.config_utils import make_router_config


@pytest.mark.parametrize("score_func", [Sigmoid.Config(), Softmax.Config()])
@pytest.mark.parametrize("route_norm", [False, True])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_forced_routes_use_fresh_gate_weights_and_gradients(
    score_func, route_norm, checkpoint
):
    torch.manual_seed(42)
    router = make_router_config(
        dim=4,
        num_experts=4,
        score_func=score_func,
        gate_param_init={"weight": torch.nn.init.normal_},
        top_k=2,
        route_norm=route_norm,
        route_scale=1.7,
    ).build()
    router.init_states()
    x = torch.randn(3, 4, requires_grad=True)
    forced = torch.tensor([[3, 2], [0, 2], [1, 3]], dtype=torch.uint8)
    fn = remat.checkpoint()(router) if checkpoint else router
    actual, ids, routing_map = fn(x, routed_expert_ids_TK=forced)
    weight = router.gate.weight.detach().clone().requires_grad_()
    oracle_x = x.detach().clone().requires_grad_()
    logits = F.linear(oracle_x, weight)
    scores = (
        torch.sigmoid(logits)
        if isinstance(score_func, Sigmoid.Config)
        else logits.softmax(-1)
    )
    expected = scores.gather(-1, forced.long())
    if route_norm:
        expected = expected / (
            expected.sum(-1, keepdim=True) + router.route_norm_epsilon
        )
    expected = expected * router.route_scale
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(ids, forced.long())
    assert torch.equal(routing_map.sum(-1), torch.full((3,), 2))
    factors = torch.arange(1, 7).reshape(3, 2)
    (actual * factors).sum().backward()
    (expected * factors).sum().backward()
    torch.testing.assert_close(x.grad, oracle_x.grad, rtol=0, atol=0)
    torch.testing.assert_close(router.gate.weight.grad, weight.grad, rtol=0, atol=0)
    assert router.gate.weight.grad.abs().sum() > 0
    # Backward recomputation must not count the same inputs twice.
    assert router.tokens_per_expert_E.sum() == 6


@pytest.mark.parametrize("checkpoint", [False, True])
def test_self_replay_is_bitwise_identical_including_padding_and_backward(checkpoint):
    torch.manual_seed(42)
    router = make_router_config(
        dim=4,
        num_experts=4,
        score_func=Softmax.Config(),
        gate_param_init={"weight": torch.nn.init.normal_},
        top_k=2,
        route_norm=True,
    ).build()
    router.init_states()
    replay = copy.deepcopy(router)
    x = torch.randn(5, 4, requires_grad=True)
    replay_x = x.detach().clone().requires_grad_()
    mask = torch.tensor([False, False, False, True, True])
    native_fn = remat.checkpoint()(router) if checkpoint else router
    replay_fn = remat.checkpoint()(replay) if checkpoint else replay
    native, ids, native_map = native_fn(x, padding_mask_T=mask)
    forced = ids.to(torch.uint8)
    forced[mask] = 0
    actual, actual_ids, actual_map = replay_fn(
        replay_x, padding_mask_T=mask, routed_expert_ids_TK=forced
    )
    assert torch.equal(native, actual)
    assert torch.equal(ids, actual_ids)
    assert torch.equal(native_map, actual_map)
    factors = torch.arange(1, 11).reshape(5, 2)
    (native * factors).sum().backward()
    (actual * factors).sum().backward()
    assert torch.equal(x.grad, replay_x.grad)
    assert torch.equal(router.gate.weight.grad, replay.gate.weight.grad)
    assert torch.equal(router.tokens_per_expert_E, replay.tokens_per_expert_E)


@pytest.mark.parametrize(
    "ids", [torch.zeros(3, 1, dtype=torch.uint8), torch.zeros(3, 2)]
)
def test_router_rejects_incompatible_replay_tensor(ids):
    router = make_router_config(
        dim=4,
        num_experts=4,
        score_func=Sigmoid.Config(),
        gate_param_init={"weight": torch.nn.init.zeros_},
        top_k=2,
    ).build()
    router.init_states()
    with pytest.raises(ValueError, match="routed_expert_ids_TK"):
        router(torch.ones(3, 4), routed_expert_ids_TK=ids)
