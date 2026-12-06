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

from torchtitan.config.transform.lora import LoRATransform
from torchtitan.experiments.inkling import build_model_config


def test_revisited_attention_adapter_accumulates_both_visit_gradients():
    torch.manual_seed(42)
    cfg = LoRATransform(
        rank=4, alpha=4, target_modules=["layers.1.attn.wq_du"]
    ).transform(build_model_config("debugmodel"))
    model = cfg.build()
    model.init_states()
    projection = model.layers[1].attn.wq_du
    tokens = torch.tensor([12, 2, 45, 67, 8, 10])
    logits = model(tokens[:-1])
    F.cross_entropy(logits, tokens[1:]).backward()
    grad = projection.lora_b.weight.grad.clone()

    # Substitute independent, identically initialized adapters at each visit. The
    # tied projection's gradient must be the sum, not just the last pass's update.
    visits = [copy.deepcopy(projection) for _ in range(2)]
    for visit in visits:
        visit.zero_grad()
    untied = iter(visits)
    with projection.register_forward_hook(
        lambda module, args, out: next(untied)(*args)
    ):
        independent = model(tokens[:-1])
        F.cross_entropy(independent, tokens[1:]).backward()
    torch.testing.assert_close(independent, logits, rtol=0, atol=0)
    grads = [visit.lora_b.weight.grad for visit in visits]
    assert all(g is not None and g.count_nonzero() for g in grads)
    torch.testing.assert_close(grad, grads[0] + grads[1], rtol=0, atol=0)


def test_batch_and_future_tokens_do_not_change_prefix_logits():
    torch.manual_seed(42)
    model = build_model_config("debugmodel").build()
    model.init_states()
    # Cross both the short convolution and sliding-window boundary.
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [42, 31, 12, 8, 10, 9, 11]])
    with torch.no_grad():
        logits = model(tokens)
        changed = tokens.clone()
        changed[0, 5:] = 11
        changed[1] = 20
        actual = model(changed)
    torch.testing.assert_close(actual[0, :5], logits[0, :5], rtol=0, atol=0)
    assert not torch.equal(actual[0, 5:], logits[0, 5:])


def test_unrelated_context_does_not_change_adapter_gradient():
    torch.manual_seed(42)
    config = LoRATransform(rank=4, alpha=4, target_modules=["attn.wq_du"]).transform(
        replace(build_model_config("debugmodel"), max_context_length=7)
    )
    model = config.build()
    model.init_states()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [42, 31, 12, 8, 10, 9, 11]])
    param = model.layers[1].attn.wq_du.lora_b.weight

    def second_row_gradient(batch):
        logits = model(batch).reshape(2, 7, -1)[1, :-1]
        loss = F.cross_entropy(logits, tokens[1, 1:])
        return torch.autograd.grad(loss, param)[0]

    expected = second_row_gradient(tokens)
    assert expected.count_nonzero()
    tokens[0] = 20
    torch.testing.assert_close(
        second_row_gradient(tokens.flatten()), expected, rtol=0, atol=0
    )


def test_padding_cannot_split_a_training_document():
    model = build_model_config("debugmodel").build()
    tokens = torch.tensor([1, 0, 3])
    batch = {
        "input": tokens,
        "labels": torch.tensor([3, -100, 2]),
        "positions": torch.tensor([0, 0, 2]),
        "padding_mask": torch.tensor([False, True, False]),
    }
    with pytest.raises(ValueError, match="contiguous document"):
        model.preprocess_inputs(batch)


def test_parameter_counts_follow_per_layer_expert_settings():
    config = build_model_config("debugmodel")
    baseline_total, baseline_active = config.get_parameter_counts(config.build())
    first, *middle, last = config.layers
    config = replace(
        config,
        layers=[
            replace(first, mlp=replace(first.mlp, num_experts=5, intermediate_size=48)),
            *middle,
            replace(last, mlp=replace(last.mlp, experts_per_token=3)),
        ],
    )

    total, active = config.get_parameter_counts(config.build())

    # Layer 0 grows from four width-32 experts to five width-48 experts and
    # gains one router row plus bias. Layer 3 activates one more width-32 expert.
    router_delta = 32 + 1
    assert (total - baseline_total, active - baseline_active) == (
        router_delta + 3 * 32 * (5 * 48 - 4 * 32),
        router_delta + 3 * 32 * (2 * (48 - 32) + 32),
    )


def test_flops_count_nonpadding_and_visible_keys_per_visit():
    config = build_model_config("debugmodel")
    lora = LoRATransform(rank=4, alpha=4, target_modules=["attn.wq_du"])
    estimate = config.build_flops_estimator(lora.transform(config).build(), seq_len=8)

    def work(positions, padding):
        return estimate(
            {
                "input": torch.ones(len(positions), dtype=torch.long),
                "positions": torch.tensor(positions),
                "padding_mask": torch.tensor(padding, dtype=torch.bool),
            }
        )

    first = work([0], [False])
    # Hand-counted multiply-adds for the first token of the debug model:
    # 6 visits contribute 68,352 frozen attention, router, expert and conv MACs,
    # plus 2,112 for relative projections and full-attention dynamic taps.
    # The 2 later core visits add 4,096 controller MACs; the head adds 4,096.
    # The rank-4 query adapters add 1,536 trainable MACs across the 6 visits.
    # With one visible key, the score and value products add 384 MACs.
    assert first == 4 * 78_656 + 6 * (1_536 + 384)
    assert first == work([0, 0], [False, True])
    # Three full and three local visits. At position 5, full attention sees
    # five more keys than at position 0; local attention sees three more.
    assert work([5], [False]) - first == 6 * 4 * (8 + 8) * (3 * 5 + 3 * 3)
