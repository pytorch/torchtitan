# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# T: main tokens, S: draft positions, V: vocabulary.

import pytest
import torch
import torch.nn.functional as F

from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.mtp import roll_mtp_sequence
from torchtitan.models.deepseek_v4_1 import build_model_config
from torchtitan.models.deepseek_v4_1.dspark import DSparkLoss


@pytest.fixture
def model():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = build_model_config(
        "debugmodel_dspark",
        parallelism=ParallelismConfig(),
        seq_len=32,
        attention_backend="reference",
        indexer_loss_coeff=0.0,
    )
    with torch.device("meta"):
        model = config.build()
    model.to_empty(device="cpu")
    model.init_states()
    model.eval()
    yield model
    torch.set_num_threads(previous)


def _draft(model, tokens_T, positions_T):
    rolled = [
        roll_mtp_sequence(
            tokens_T,
            shift=depth,
            positions=positions_T,
            fill_value=0,
            return_valid_mask=True,
        )
        for depth in range(1, model.num_mtp_depths + 1)
    ]
    _, draft_logits_TSV, confidence_TS = model(
        (tokens_T, *(tokens for tokens, _ in rolled)),
        positions=positions_T,
        attention_metadata=model._get_attention_metadata(positions=positions_T),
        mtp_input_valid_masks=tuple(valid for _, valid in rolled),
    )
    return draft_logits_TSV, confidence_TS


def test_draft_blocks_see_only_their_document_past_and_inputs(model):
    """Guards the draft attention indices: a leak across documents, into the
    future, or between blocks changes rows that must not change."""
    tokens_T = torch.randint(3, 2000, (24,))
    positions_T = torch.arange(24) % 12
    logits_TSV, confidence_TS = _draft(model, tokens_T, positions_T)

    changed_T = tokens_T.clone()
    changed_T[12:] = torch.randint(3, 2000, (12,))
    changed_logits_TSV, changed_confidence_TS = _draft(model, changed_T, positions_T)
    # Future routing changes grouped GEMM row counts and their FP32 rounding.
    torch.testing.assert_close(
        changed_logits_TSV[:12], logits_TSV[:12], rtol=0, atol=1e-6
    )
    torch.testing.assert_close(
        changed_confidence_TS[:12], confidence_TS[:12], rtol=0, atol=1e-6
    )
    assert not torch.allclose(changed_logits_TSV[12:], logits_TSV[12:])

    # Token 9 is an input of blocks 4..8 (as token p + k) and backbone context
    # from row 9 on; blocks 0..3 must not see it.
    later_T = tokens_T.clone()
    later_T[9] += 1
    later_logits_TSV, _ = _draft(model, later_T, positions_T)
    unchanged = [0, 1, 2, 3]
    torch.testing.assert_close(
        later_logits_TSV[unchanged], logits_TSV[unchanged], rtol=0, atol=1e-6
    )
    assert not torch.allclose(later_logits_TSV[8], logits_TSV[8])


def test_dspark_loss_pairs_each_depth_with_its_label_and_backbone_row():
    """Draft position k of block p predicts token p + 1 + k, which the backbone
    predicts at row p + k; a draft equal to that row has zero TV and an
    acceptance target of one."""
    num_tokens, block_size, vocab_size = 9, 3, 11
    main_logits_TV = torch.randn(num_tokens, vocab_size)
    labels_T = torch.randint(vocab_size, (num_tokens,))
    labels_T[-1] = IGNORE_INDEX
    depth_labels = [
        torch.cat((labels_T[depth:], torch.full((depth,), IGNORE_INDEX)))
        for depth in range(1, block_size + 1)
    ]
    draft_logits_TSV = torch.zeros(num_tokens, block_size, vocab_size)
    for depth in range(1, block_size + 1):
        draft_logits_TSV[: num_tokens - depth, depth - 1] = main_logits_TV[depth:]
    confidence_TS = torch.full((num_tokens, block_size), 30.0)
    _, metrics = DSparkLoss(DSparkLoss.Config())(
        (main_logits_TV, draft_logits_TSV, confidence_TS),
        (labels_T, *depth_labels),
    )
    for depth, depth_labels_T in enumerate(depth_labels, 1):
        valid_T = depth_labels_T != IGNORE_INDEX
        expected_ce = F.cross_entropy(
            main_logits_TV[depth:][valid_T[: num_tokens - depth]],
            depth_labels_T[valid_T],
        )
        torch.testing.assert_close(
            metrics[f"dspark/depth-{depth}/ce/mean"], expected_ce
        )
        assert metrics[f"dspark/depth-{depth}/l1/mean"].abs() < 1e-6
        assert metrics[f"dspark/depth-{depth}/confidence_bce/mean"] < 1e-6
