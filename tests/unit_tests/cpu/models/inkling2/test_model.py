# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy

import pytest
import torch
import torch.nn.functional as F

from scripts.checkpoint_conversion.numerical_tests_inkling2 import (
    check_decoder_parity,
    use_eager_reference_attention,
)
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.moe import MoE
from torchtitan.models.inkling2 import build_model_config
from torchtitan.tools.utils import set_default_dtype
from torchtitan_recipes.tests.models.inkling2 import inkling2_small_debug


def test_eager_decoder_matches_hf_logits_and_parameter_gradients() -> None:
    pytest.importorskip("transformers.models.inkling2")
    check_decoder_parity("debug-small")


def test_missing_document_inputs_rejected():
    config = build_model_config("debug-small", parallelism=ParallelismConfig())
    model = config.build()
    model.init_states()
    with pytest.raises(ValueError, match="positions"):
        model(torch.arange(13))
    with pytest.raises(ValueError, match="attention metadata"):
        model(torch.arange(13), positions=torch.arange(13))


def test_all_parameters_receive_gradients_with_and_without_remat() -> None:
    """Compare the recipe's remat policy against ordinary backward (eager attention)."""
    torch.manual_seed(42)
    config = inkling2_small_debug()
    with set_default_dtype(torch.bfloat16):
        model = config.model.build()
    model.init_states()
    checkpointed = copy.deepcopy(model)
    config.activation_remat.apply(checkpointed)
    positions = torch.arange(13)
    tokens = 1 + 23 * positions
    metadata = model._get_attention_metadata(positions)
    with use_eager_reference_attention():
        for decoder in (model, checkpointed):
            F.cross_entropy(
                decoder(tokens, positions=positions, attention_metadata=metadata),
                tokens.roll(-1),
            ).backward()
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
    model = inkling2_small_debug().model.build()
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
