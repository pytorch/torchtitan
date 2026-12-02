# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Characterization tests for Qwen3.5 position routing.

Locks the observable contract of the ``preprocess_inputs`` -> ``forward``
pipeline: for a folded (batch-flattened) dataloader batch, the position
tensor that reaches every transformer layer is the ``(num_tokens, 3)``
``mrope_positions`` when present, else the plain 1D ``(num_tokens,)``
``positions`` -- while attention masks are always built from the 1D
``positions``.

These go through the public ``preprocess_inputs`` seam and call
``model(inputs, **batch)``, so they stay valid whether the mrope/positions
resolution lives in ``forward`` or in ``preprocess_inputs``.
"""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn


def _build_config_modules():
    try:
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.distributed.parallelism_context import ParallelismContext
        from torchtitan.models.qwen3_5 import build_model_config
    except ModuleNotFoundError as exc:
        raise unittest.SkipTest(
            f"Qwen3.5 optional dependency unavailable: {exc.name}"
        ) from exc
    return build_model_config, ParallelismContext, ParallelismConfig


class _RecordingLayer(nn.Module):
    """Layer stub that records the positions it is handed and passes x through.

    The mrope/positions resolution is independent of the layer internals, so
    stubbing the layers keeps these tests on CPU while still exercising the real
    ``preprocess_inputs`` and ``forward`` glue.
    """

    def __init__(self, sink: dict, attention: nn.Module):
        super().__init__()
        self._sink = sink
        self.attention = attention

    def forward(
        self,
        x,
        attention_metadata=None,
        positions=None,
        *,
        padding_mask=None,
        aux_loss_denominator=None,
    ):
        del aux_loss_denominator
        self._sink["positions"] = positions
        self._sink["padding_mask"] = padding_mask
        return x


class _SegmentAttentionReference(nn.Module):
    """CPU stand-in for the vision encoder's varlen attention (the flash varlen
    kernel is CUDA-only): softmax attention within each ``cu_seq_q`` segment."""

    def forward(self, q_THK, k_THK, v_THV, *, attention_metadata, scale=None):
        bounds = attention_metadata.cu_seq_q.tolist()
        out_THV = []
        for start, end in zip(bounds[:-1], bounds[1:]):
            q_HTK, k_HTK, v_HTV = (
                t[start:end].transpose(0, 1) for t in (q_THK, k_THK, v_THV)
            )
            out_HTV = F.scaled_dot_product_attention(q_HTK, k_HTK, v_HTV, scale=scale)
            out_THV.append(out_HTV.transpose(0, 1))
        return torch.cat(out_THV)


class TestQwen35MRoPEPositions(unittest.TestCase):
    def _build_stub_model(self):
        (
            build_model_config,
            ParallelismContext,
            ParallelismConfig,
        ) = _build_config_modules()
        # varlen backend keeps mask construction to pure tensor ops (no flex
        # compile) so the pipeline runs on CPU.
        model = build_model_config(
            "debugmodel_mm", attn_backend="varlen", parallelism=ParallelismConfig()
        ).build()
        # The model runs the vision encoder on every batch (dummy inputs for text).
        for block in model.vision_encoder.layers.values():
            block.attn.inner_attention = _SegmentAttentionReference()
        sink: dict = {}
        for key in list(model.layers.keys()):
            layer = model.layers[key]
            model.layers[key] = _RecordingLayer(
                sink,
                layer.attention,
            )
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=1,
            enable_sequence_parallel=False,
        )
        parallelism = ParallelismConfig()
        deltanet_backend = next(
            type(layer.attention.inner_attention)
            for layer in model.layers.values()
            if type(layer.attention.inner_attention).__name__ == "InnerGDN"
        )
        return model, sink, parallelism_context, parallelism, deltanet_backend

    def _run(self, model, parallelism_context, parallelism, input_dict):
        with patch(
            "torchtitan.models.qwen3_5.model.annotate_input_spmd_types",
            side_effect=lambda _parallelism_context, batch, _input_sharding: batch,
        ), patch(
            "torchtitan.models.common.attention."
            "VarlenAttentionMetadata.annotate_spmd_types"
        ):
            inputs, _labels, batch, _ = model.preprocess_inputs(
                input_dict,
                parallelism_context=parallelism_context,
                parallelism=parallelism,
            )
        with torch.no_grad():
            model(inputs, **batch)
        return batch

    def test_text_batch_routes_1d_positions_to_layers(self):
        (
            model,
            sink,
            parallelism_context,
            parallelism,
            deltanet_backend,
        ) = self._build_stub_model()
        # Folded 1D token stream packing docs of length 3, 2, and 5.
        positions = torch.tensor([0, 1, 2, 0, 1, 0, 1, 2, 3, 4], dtype=torch.int32)
        input_dict = {
            "input": torch.randint(0, 100, (10,)),
            "positions": positions.clone(),
            "labels": torch.zeros(10),
        }

        batch = self._run(model, parallelism_context, parallelism, input_dict)

        # No mrope: layers see the plain 1D positions.
        self.assertTrue(torch.equal(sink["positions"], positions))
        # Masks come from the 1D positions.
        torch.testing.assert_close(
            batch["attention_metadata"][deltanet_backend].varlen.cu_seq_q,
            torch.tensor([0, 3, 5, 10], dtype=torch.int32, device=positions.device),
        )

    def test_multimodal_batch_routes_mrope_to_layers(self):
        (
            model,
            sink,
            parallelism_context,
            parallelism,
            deltanet_backend,
        ) = self._build_stub_model()
        positions = torch.tensor([0, 1, 2, 0, 1, 0, 1, 2, 3, 4], dtype=torch.int32)
        # Folded (num_tokens, 3) T/H/W positions whose H/W channels differ from
        # the 1D positions, so routing the wrong tensor to the layers is
        # detectable.
        mrope_positions = torch.stack(
            [positions, positions + 7, positions + 13], dim=-1
        )
        input_dict = {
            "input": torch.randint(0, 100, (10,)),
            "positions": positions.clone(),
            "mrope_positions": mrope_positions.clone(),
            "labels": torch.zeros(10),
        }

        batch = self._run(model, parallelism_context, parallelism, input_dict)

        # mrope present: layers see the (num_tokens, 3) mrope positions, not the
        # 1D positions.
        self.assertEqual(sink["positions"].ndim, 2)
        self.assertEqual(sink["positions"].shape[-1], 3)
        self.assertTrue(torch.equal(sink["positions"], mrope_positions))
        # Masks are still built from the 1D positions, not the mrope positions.
        torch.testing.assert_close(
            batch["attention_metadata"][deltanet_backend].varlen.cu_seq_q,
            torch.tensor([0, 3, 5, 10], dtype=torch.int32, device=positions.device),
        )

    def test_padding_mask_routes_to_layers(self):
        model, sink, parallelism_context, parallelism, _ = self._build_stub_model()
        positions = torch.tensor([0, 1, 2, 0, 1, 0, 1, 0, 1, 2], dtype=torch.int32)
        padding_mask = torch.tensor([False] * 7 + [True] * 3)
        input_dict = {
            "input": torch.randint(0, 100, (10,)),
            "positions": positions,
            "labels": torch.zeros(10),
            "padding_mask": padding_mask,
        }

        batch = self._run(model, parallelism_context, parallelism, input_dict)

        torch.testing.assert_close(batch["padding_mask"], padding_mask)
        torch.testing.assert_close(sink["padding_mask"], padding_mask)


if __name__ == "__main__":
    unittest.main()
