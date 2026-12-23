# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import unittest

import torch

from torchtitan.config import apply_overrides, OverrideConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import (
    SlidingWindowVarlenInnerAttention,
    VarlenInnerAttention,
)
from torchtitan.models.deepseek_v3 import build_model_config
from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention
from torchtitan_recipes.overrides.dense_causal_sdpa import (
    dense_causal_bf16_sdpa,
    dense_causal_fused_mla,
    DenseCausalBf16SDPA,
)
from torchtitan_recipes.overrides.fused_mla import FusedMLAAttention
from torchtitan_recipes.tests.models.deepseek_v3 import deepseek_v3_debugmodel_mtp

_OVERRIDES = "torchtitan_recipes.overrides"


def _mtp_varlen_config(attn_backend: str = "varlen"):
    config = deepseek_v3_debugmodel_mtp(seq_len=8)
    config.model = build_model_config(
        "debugmodel",
        seq_len=8,
        num_mtp_layers=1,
        attn_backend=attn_backend,
        parallelism=config.parallelism,
    )
    return config


class TestDenseCausalSDPAOverride(unittest.TestCase):
    def test_fused_mla_keeps_the_projection_and_sharding_wrapper(self):
        config = (
            build_model_config(
                "debugmodel",
                seq_len=128,
                attn_backend="varlen",
                parallelism=ParallelismConfig(),
            )
            .layers[0]
            .attention
        )
        wrapper = config.inner_attention
        leaf = wrapper.inner_attention
        fused = dense_causal_fused_mla(config)
        self.assertIsNot(fused.inner_attention, wrapper)
        self.assertIs(type(fused.inner_attention), type(wrapper))
        self.assertIs(fused.inner_attention.wkv_b, wrapper.wkv_b)
        self.assertIs(fused.inner_attention.sharding_config, wrapper.sharding_config)
        self.assertIs(wrapper.inner_attention, leaf, "the input config is not mutated")
        self.assertIs(
            type(fused.inner_attention.inner_attention), DenseCausalBf16SDPA.Config
        )

    def test_override_covers_main_and_mtp_attention(self):
        config = _mtp_varlen_config()
        apply_overrides(
            OverrideConfig(
                imports=[f"{_OVERRIDES}.dense_causal_sdpa.dense_causal_fused_mla"]
            ),
            config,
        )
        attention_configs = [
            attention
            for _, attention, _, _ in config.model.traverse(DeepSeekMLAAttention.Config)
        ]
        self.assertGreater(
            len(attention_configs), len(config.model.layers), "MTP attention included"
        )
        for attention in attention_configs:
            self.assertIsInstance(attention, FusedMLAAttention.Config)
            self.assertIsInstance(
                attention.inner_attention.inner_attention, DenseCausalBf16SDPA.Config
            )

    def test_continuous_row_metadata(self):
        metadata = DenseCausalBf16SDPA.Config().build_attention_metadata(
            torch.arange(7, 11), padding_mask=torch.zeros(4, dtype=torch.bool)
        )
        torch.testing.assert_close(
            metadata.cu_seq_q, torch.tensor([0, 4], dtype=torch.int32)
        )
        self.assertIs(metadata.cu_seq_q, metadata.cu_seq_k)
        self.assertEqual(metadata.max_q, 4)

    def test_rejects_several_rows_per_microbatch(self):
        with self.assertRaisesRegex(ValueError, "one row per microbatch"):
            DenseCausalBf16SDPA.Config().build_attention_metadata(
                torch.arange(4).repeat(2), max_context_length=4
            )

    def test_rejects_packed_positions_and_padding(self):
        with self.assertRaisesRegex(RuntimeError, "continuous positions"):
            DenseCausalBf16SDPA.Config().build_attention_metadata(
                torch.tensor([0, 1, 0, 1])
            )
        with self.assertRaisesRegex(RuntimeError, "does not support padding"):
            DenseCausalBf16SDPA.Config().build_attention_metadata(
                torch.arange(4), padding_mask=torch.tensor([False, False, False, True])
            )

    def test_rejects_noncausal_metadata(self):
        """Noncausal metadata, as Flux builds, must not silently run causal."""
        metadata = dataclasses.replace(
            DenseCausalBf16SDPA.Config().build_attention_metadata(torch.arange(4)),
            window_size=(-1, -1),
        )
        q_THK = torch.zeros(4, 2, 8)
        with self.assertRaisesRegex(ValueError, "requires causal metadata"):
            DenseCausalBf16SDPA.Config().build()(
                q_THK, q_THK, q_THK, attention_metadata=metadata
            )

    def test_rejects_attention_it_cannot_replace(self):
        for window in (1, 4):
            with self.subTest(window=window), self.assertRaisesRegex(
                ValueError, "plain causal"
            ):
                dense_causal_bf16_sdpa(
                    SlidingWindowVarlenInnerAttention.Config(sliding_window_size=window)
                )
        with self.assertRaisesRegex(ValueError, "plain causal Varlen"):
            apply_overrides(
                OverrideConfig(
                    imports=[f"{_OVERRIDES}.dense_causal_sdpa.dense_causal_bf16_sdpa"]
                ),
                _mtp_varlen_config(attn_backend="flex"),
            )
        self.assertIs(
            type(dense_causal_bf16_sdpa(VarlenInnerAttention.Config())),
            DenseCausalBf16SDPA.Config,
        )

    def test_separate_dense_and_fused_mla_overrides_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nested overrides"):
            apply_overrides(
                OverrideConfig(
                    imports=[
                        f"{_OVERRIDES}.dense_causal_sdpa.dense_causal_bf16_sdpa",
                        f"{_OVERRIDES}.fused_mla.fused_mla",
                    ]
                ),
                _mtp_varlen_config(),
            )


if __name__ == "__main__":
    unittest.main()
