# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
import torch_remat as remat

from scripts.checkpoint_conversion.numerical_tests_inkling2 import (
    use_eager_reference_attention,
)
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import BlockRematOverride
from torchtitan.models.common.moe import MoE
from torchtitan.models.inkling2 import build_model_config
from torchtitan.tools.utils import set_default_dtype
from torchtitan_recipes.tests.models.inkling2 import inkling2_mini_debug


def test_missing_document_inputs_rejected():
    config = build_model_config("debug-small", parallelism=ParallelismConfig())
    model = config.build()
    model.init_states()
    with pytest.raises(ValueError, match="positions"):
        model(torch.arange(13))
    with pytest.raises(ValueError, match="attention metadata"):
        model(torch.arange(13), positions=torch.arange(13))


def test_all_parameters_receive_gradients_with_and_without_remat() -> None:
    """Compare the recipe's remat policy against ordinary backward (eager attention).

    Block 2, which the loop revisits, saves the attention core and the others
    recompute it.
    """
    torch.manual_seed(42)
    config = inkling2_mini_debug()
    policy = config.activation_remat
    regions = [r for r in policy.recompute_regions if r != "attention.inner_attention"]
    policy.block_overrides = [
        BlockRematOverride(blocks=["layers.2"], recompute_regions=regions)
    ]
    with set_default_dtype(torch.bfloat16):
        model = config.model.build()
    model.init_states()
    checkpointed = copy.deepcopy(model)
    config.activation_remat.apply(checkpointed)
    positions = torch.arange(13)
    tokens = 1 + 23 * positions
    metadata = model._get_attention_metadata(positions)

    def loss(decoder):
        logits = decoder(tokens, positions=positions, attention_metadata=metadata)
        return F.cross_entropy(logits, tokens.roll(-1))

    with use_eager_reference_attention():
        loss(model).backward()
        with remat.collect_trace() as trace:
            loss(checkpointed).backward()
    recompute = [
        e.recompute for e in trace.entries if e.name == "attention.inner_attention"
    ]
    # Debug Mini visits blocks 2-5 twice.
    visits = [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]
    assert recompute == [i != 2 for i in visits]
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.count_nonzero(), name
        torch.testing.assert_close(
            checkpointed.get_parameter(name).grad, param.grad, rtol=0, atol=0, msg=name
        )


@torch.no_grad()
def test_packed_documents_match_independent_logits_and_router_counts():
    """Compare packed and separate documents using uncompiled FlexAttention."""
    torch.manual_seed(42)
    model = inkling2_mini_debug().model.build()
    model.init_states()
    experts = [m for m in model.modules() if isinstance(m, MoE)]
    assert experts
    docs = [torch.tensor([3, 11, 21, 17, 2]), torch.tensor([18, 21, 7, 14])]
    positions = [torch.arange(len(doc)) for doc in docs]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = torch.cat(
            [
                model(
                    doc,
                    positions=pos,
                    attention_metadata=model._get_attention_metadata(pos),
                )
                for doc, pos in zip(docs, positions, strict=True)
            ]
        )
        counts = [m.router.tokens_per_expert_E.clone() for m in experts]
        for moe in experts:
            moe.router.tokens_per_expert_E.zero_()
        tokens = torch.cat([*docs, torch.tensor([4, 11, 17])])
        packed_positions = torch.cat([*positions, torch.arange(3)])
        actual = model(
            tokens,
            positions=packed_positions,
            attention_metadata=model._get_attention_metadata(packed_positions),
            padding_mask=torch.arange(len(tokens)) >= len(expected),
        )
    torch.testing.assert_close(actual[: len(expected)], expected)
    for moe, count in zip(experts, counts, strict=True):
        assert count.sum() >= len(expected) * moe.router.top_k
        torch.testing.assert_close(moe.router.tokens_per_expert_E, count)


def test_recurrent_compute_increases_without_duplicating_parameters():
    config = build_model_config("debug-mini", parallelism=ParallelismConfig())
    inputs = {
        "positions": torch.arange(12),
        "padding_mask": torch.zeros(12, dtype=torch.bool),
    }
    with torch.device("meta"):
        model = config.build()
    total = config.get_parameter_counts(model)
    before = config.build_flops_estimator(model, seq_len=12)(inputs)
    extra_pass = replace(
        config, loop=replace(config.loop, passes=config.loop.passes + 1)
    )
    with torch.device("meta"):
        repeated = extra_pass.build()
    assert extra_pass.get_parameter_counts(repeated) == total
    after = extra_pass.build_flops_estimator(repeated, seq_len=12)(inputs)

    # Both core blocks, including all four gates and their own query slices,
    # are revisited. Only the selected experts are active on each token.
    active = model.message_query.numel()
    for i in range(config.loop.start, config.loop.end):
        layer = model.layers[str(i)]
        active += sum(p.numel() for p in layer.parameters())
        experts = layer.feed_forward.routed_experts
        router = layer.feed_forward.router
        active -= (
            sum(p.numel() for p in experts.parameters())
            * (router.num_experts - router.top_k)
            // router.num_experts
        )
    num_keys = 2 * sum(min(i, 4) + i for i in range(1, 13))  # two sliding/full pairs
    assert after - before == 6 * (12 * active + num_keys * 4 * (16 + 16))
