# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.inkling import build_model_config
from torchtitan.tools.utils import set_default_dtype


@pytest.mark.parametrize(
    ("flavor", "num_parameters"),
    [("2-small", 593_718_478_848), ("2-mini", 26_068_156_416)],
)
def test_production_checkpoint_parameter_count(flavor, num_parameters):
    # Counts from the canonical text checkpoints: shared Mini layers only count once.
    with torch.device("meta"):
        model = build_model_config(flavor, parallelism=ParallelismConfig()).build()
    assert (
        sum(p.numel() for p in model.parameters() if p.requires_grad) == num_parameters
    )


@pytest.mark.parametrize(
    ("parallelism", "message"),
    [
        (ParallelismConfig(tensor_parallel_degree=2), "TP"),
        (ParallelismConfig(context_parallel_degree=2), "CP"),
        (ParallelismConfig(pipeline_parallel_degree=2), "PP"),
        (ParallelismConfig(expert_parallel_degree=3), "must divide"),
    ],
)
def test_unsupported_inkling_parallelism_fails_before_build(parallelism, message):
    with pytest.raises(ValueError, match=message):
        build_model_config("debug-small", parallelism=parallelism)


def test_router_normalizes_unbiased_fp32_scores_after_corrected_topk():
    config = build_model_config("debug-small", parallelism=ParallelismConfig())
    with set_default_dtype(torch.bfloat16):
        moe = config.layers[0].feed_forward.build()
    gate = moe.router.gate.weight
    assert gate.dtype == moe.expert_bias_E.dtype == torch.float32
    x = torch.zeros(1, config.dim, dtype=torch.bfloat16)
    x[:, 0] = 1
    with torch.no_grad():
        gate.zero_()
        gate[:, 0] = torch.tensor([-1.001, -0.1251, 0.75, 2.123])
        moe.expert_bias_E.copy_(torch.tensor([1.0, 1.0, -1.0, -1.0]))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scores, ids, _ = moe.router(x, moe.expert_bias_E)
    order = ids.argsort()
    torch.testing.assert_close(ids.gather(-1, order), torch.tensor([[0, 1]]))
    selected = gate[:2, 0].sigmoid()
    expected = 8.0 * selected / selected.sum()
    actual = scores.gather(-1, order).squeeze(0)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual[0], gate)[0],
        torch.autograd.grad(expected[0], gate)[0],
    )


def test_weighted_expert_outputs_round_only_after_accumulation():
    config = build_model_config("debug-small", parallelism=ParallelismConfig())
    dispatcher = config.layers[0].feed_forward.routed_experts.token_dispatcher.build()
    x = torch.zeros(1, 1, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]])
    routing_map = torch.tensor([[True, True, False, False]])
    scores = torch.tensor([[1.001953125, 1.0]], requires_grad=True)
    _, _, metadata = dispatcher.dispatch(x, scores, ids, routing_map)
    outputs = torch.tensor(
        [[512.0], [-512.0]], dtype=torch.bfloat16, requires_grad=True
    )
    combined = dispatcher.combine(outputs, metadata, x)
    # 513 - 512 = 1. Rounding either product to BF16 before the sum gives zero.
    torch.testing.assert_close(combined, torch.ones_like(x), rtol=0, atol=0)
    combined.sum().backward()
    torch.testing.assert_close(scores.grad, outputs.detach().float().T)
    torch.testing.assert_close(outputs.grad, scores.detach().bfloat16().T)
