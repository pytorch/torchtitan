# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for DeepSeek V4 sparse attention and its projections."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_remat as remat

from torchtitan.config.transform import LoRATransform
from torchtitan.models.common.attention.sparse_indexer import (
    InnerIndexer,
    packed_gather_indices,
)
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.deepseek_v4.attention import (
    CompressedSparseAttention,
    DeepSeekV4CompressedSparseAttentionMetadata,
)
from torchtitan_recipes.tests.models import deepseek_v4 as config_registry


def test_wo_a_lora_matches_merged_weight():
    """Each group uses the same A and its own rows of B, including in backward."""
    torch.manual_seed(42)
    config = config_registry.deepseek_v4_debugmodel(seq_len=128)
    attention_config = config.model.layers[0].attention
    reference = attention_config.build()
    reference.init_states()
    transform = LoRATransform(target_modules=["wo_a"], rank=4, alpha=6.0)
    attention = transform.transform(attention_config).build()
    attention.init_states()
    missing, unexpected = attention.load_state_dict(
        reference.state_dict(), strict=False
    )
    assert set(missing) == {"wo_a.lora_a.weight", "wo_a.lora_b.weight"}
    assert not unexpected
    assert not attention.wo_a.weight.requires_grad

    positions = torch.arange(16)
    metadata = attention_config.inner_attention.build_attention_metadata(positions)
    x = torch.randn(16, attention_config.dim, requires_grad=True)
    args = (x, metadata, positions)
    torch.testing.assert_close(attention(*args), reference(*args), rtol=0, atol=0)

    a, b = attention.wo_a.lora_a.weight, attention.wo_a.lora_b.weight
    torch.nn.init.normal_(b, std=0.02)
    scale = transform.alpha / transform.rank
    merged = reference.wo_a.weight + scale * (b @ a)
    expected = torch.func.functional_call(reference, {"wo_a.weight": merged}, args)
    # The reshape before wo_b needs the saved projection during recompute.
    attention.configure_remat_regions(("wo_a.linear",))
    actual = remat.checkpoint()(attention)(*args)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    inputs = (x, a, b)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
    )


class TestIndexerSelect(unittest.TestCase):
    def test_indexer_select_matches_old_topk(self):
        torch.manual_seed(0)
        device = torch.device("cpu")
        seqlen, ratio, topk = 512, 4, 16
        n_cmp = seqlen // ratio
        g = torch.Generator(device).manual_seed(11)
        idx_q = torch.randn(seqlen, 8, 32, generator=g, device=device)
        idx_k = torch.randn(n_cmp, 32, generator=g, device=device)
        idx_w = torch.randn(seqlen, 8, generator=g, device=device)

        metadata = CompressedSparseAttention.Config(
            window_size=1, compress_ratio=ratio, softmax_scale=0.1
        ).build_attention_metadata(torch.arange(seqlen))
        indexer = InnerIndexer.Config(ratio=ratio, topk=topk).build()
        selected, selected_scores = indexer(
            idx_q,
            idx_k,
            idx_w,
            attention_metadata=metadata,
            return_scores=True,
        )

        # Old formulation: causal-masked scores -> topk -> map invalid to -1.
        scores = torch.einsum("shd,td->sht", idx_q, idx_k)
        scores = scores.relu_() * idx_w.unsqueeze(-1)
        scores = scores.sum(dim=1)
        causal_limit = torch.arange(1, seqlen + 1, device=device).unsqueeze(1) // ratio
        mask = torch.arange(n_cmp, device=device).repeat(seqlen, 1) >= causal_limit
        scores = scores + torch.where(mask, torch.finfo(idx_q.dtype).min, 0)
        _, topk_idxs = scores.topk(min(topk, n_cmp), dim=-1)
        old = torch.where(topk_idxs >= causal_limit, -1, topk_idxs)

        # lightning_indexer marks causally unselectable slots -1 itself and
        # leaves order unspecified, so compare each row as a sorted set.
        self.assertEqual(selected.shape, (seqlen, topk))
        self.assertEqual(selected.dtype, torch.int32)
        self.assertTrue(
            torch.equal(selected.long().sort(dim=-1).values, old.sort(dim=-1).values)
        )
        expected_scores = scores.gather(1, selected.long().clamp_min(0))
        expected_scores = expected_scores.masked_fill(selected < 0, -torch.inf)
        torch.testing.assert_close(selected_scores, expected_scores)


class TestDSVPackedDocuments(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(AuxLoss._group_counts, clear=True))
        self.enterContext(patch.dict(AuxLoss.group_acc, clear=True))

    def test_get_attention_metadata_builds_document_offsets(self):
        # Documents start where positions reset; the padding tail is its own segment.
        positions = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4, 0, 1])
        padding_mask = torch.tensor([False] * 8 + [True] * 2)
        with torch.device("meta"):
            config = config_registry.deepseek_v4_debugmodel(seq_len=128)
            model = config.model.build()
        metadata = model._get_attention_metadata(positions, padding_mask=padding_mask)
        self.assertTrue(metadata)
        for value in metadata.values():
            self.assertIsInstance(value, DeepSeekV4CompressedSparseAttentionMetadata)
            self.assertEqual(value.cu_seq_q.tolist(), [0, 3, 8, 10])

    def test_preprocess_inputs_passes_document_offsets(self):
        with torch.device("meta"):
            config = config_registry.deepseek_v4_debugmodel(seq_len=128)
            model = config.model.build()
        input_dict = {
            "input": torch.zeros(128, dtype=torch.long),
            "labels": torch.zeros(128, dtype=torch.long),
            "positions": torch.arange(64).repeat(2),
        }
        # SPMD annotation needs a device mesh; this checks only the plumbing.
        with patch(
            "torchtitan.models.common.decoder.annotate_input_spmd_types",
            side_effect=lambda _parallelism_context, batch, _input_sharding: batch,
        ):
            _, _, kwargs, _ = model.preprocess_inputs(
                input_dict,
                parallelism_context=SimpleNamespace(
                    cp_enabled=False, activate_spmd=contextlib.nullcontext
                ),
                parallelism=SimpleNamespace(),
            )
        metadata = kwargs["attention_metadata"]
        self.assertTrue(metadata)
        for value in metadata.values():
            self.assertEqual(value.cu_seq_q.tolist(), [0, 64, 128])

    def test_packed_attention_matches_each_document_alone(self):
        """Packed documents must not see each other through the sliding window,
        the compressed KV pool, or the indexer."""
        torch.manual_seed(0)
        config = config_registry.deepseek_v4_debugmodel()
        model_config = config.model
        # One layer per attention type (the debug model has two SWA layers).
        attention_configs = {
            layer.attention.compress_ratio: layer.attention
            for layer in model_config.layers
        }
        # Exactly-zero indexer scores (every head's relu at 0) tie, and top-k
        # breaks ties by layout; let CSA select every causal candidate instead
        # (the longest document below has 384 // 4 compressed entries).
        attention_configs[4].indexer.inner_indexer.topk = 96
        # Group-aligned lengths exercise exact groups; the others cover partial
        # groups and documents shorter than a group.
        for lengths in ([256, 128, 384], [300, 37, 150, 5]):
            positions = torch.cat([torch.arange(n) for n in lengths])
            for attention_config in attention_configs.values():
                with torch.device("meta"):
                    attention = attention_config.build().double()
                attention.to_empty(device="cpu")
                attention.init_states(buffer_device=torch.device("cpu"))
                metadata = attention_config.inner_attention.build_attention_metadata(
                    positions
                )
                for param in attention.parameters():
                    torch.nn.init.normal_(param, std=0.1)
                x = torch.randn(len(positions), model_config.dim, dtype=torch.float64)
                name = type(attention.inner_attention).__name__
                with self.subTest(lengths=lengths, attention=name):
                    packed = attention(
                        x,
                        attention_metadata=metadata,
                        positions=positions,
                        aux_loss_denominator=torch.tensor(len(positions)),
                    )
                    docs = []
                    for x_doc in x.split(lengths):
                        doc_positions = torch.arange(len(x_doc))
                        doc_metadata = (
                            attention_config.inner_attention.build_attention_metadata(
                                doc_positions
                            )
                        )
                        docs.append(
                            attention(
                                x_doc,
                                attention_metadata=doc_metadata,
                                positions=doc_positions,
                                aux_loss_denominator=torch.tensor(len(x_doc)),
                            )
                        )
                    torch.testing.assert_close(packed, torch.cat(docs))

    def test_packed_gather_indices_preserves_int32(self):
        # Docs of 8 (2 comp), 3 (0 comp), 12 (3 comp), and 3 trailing (0 comp).
        positions = torch.cat(
            [torch.arange(8), torch.arange(3), torch.arange(12), torch.arange(3)]
        )
        metadata = CompressedSparseAttention.Config(
            window_size=1, compress_ratio=4, softmax_scale=0.1
        ).build_attention_metadata(positions)
        topk = torch.tensor(
            [[0, -1, 1]] * 8
            + [[-1, -1, -1]] * 3
            + [[0, 2, -1]] * 12
            + [[-1, -1, -1]] * 3,
            dtype=torch.int32,
        )
        topk_before = topk.clone()

        got = packed_gather_indices(topk, metadata)

        expected = torch.tensor(
            [[0, 0, 1]] * 8 + [[0, 0, 0]] * 3 + [[2, 4, 0]] * 12 + [[0, 0, 0]] * 3,
            dtype=torch.int32,
        )
        torch.testing.assert_close(got, expected)
        torch.testing.assert_close(topk, topk_before)


if __name__ == "__main__":
    unittest.main()
