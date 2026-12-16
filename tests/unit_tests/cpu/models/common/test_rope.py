# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import math
import unittest
from unittest.mock import patch

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import (
    create_varlen_metadata_for_document,
    GQAttention,
    QKVLinear,
    VarlenInnerAttention,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.rope import (
    _maybe_check_max_pos,
    _yarn_inv_freq,
    ComplexRoPE,
    ComplexVisionRoPE,
    CosSinRoPE,
    CosSinVisionRoPE,
    RoPE,
    YaRNScalingConfig,
)
from torchtitan.models.qwen3_5.rope import MRoPE


def test_vision_rope_matches_prepared_cache():
    torch.manual_seed(42)
    positions = torch.tensor([[1, 2], [3, 4], [7, 1]])
    query = torch.randn(3, 2, 16, requires_grad=True)
    key = torch.randn_like(query, requires_grad=True)
    grad_outputs = (torch.randn_like(query), torch.randn_like(key))
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 8, 2).float() / 8))
    row, col = positions[:, :1] * inv_freq, positions[:, 1:] * inv_freq
    interleaved = torch.stack((col, row), dim=-1).flatten(-2)
    concatenated = torch.cat((col, row), dim=-1)
    rotate_half = torch.cat((row, col, row, col), dim=-1)
    for rope_config, cache in (
        (
            ComplexVisionRoPE.Config(
                dim=16, max_context_length=8, pair_layout="interleaved"
            ),
            torch.polar(torch.ones_like(interleaved), interleaved),
        ),
        (
            ComplexVisionRoPE.Config(
                dim=16, max_context_length=8, pair_layout="concatenated"
            ),
            torch.polar(torch.ones_like(concatenated), concatenated),
        ),
        (
            CosSinVisionRoPE.Config(dim=16, max_context_length=8),
            torch.cat((rotate_half.cos(), rotate_half.sin()), -1),
        ),
    ):
        rope = rope_config.build()
        expected = rope.apply_rotary_emb(query, key, cache.unsqueeze(1))
        actual = rope(query, key, positions)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (query, key), grad_outputs),
            torch.autograd.grad(expected, (query, key), grad_outputs),
            rtol=0,
            atol=0,
        )


class TestApplyRotaryEmbCosSin(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.num_tokens = 16
        self.n_heads = 4
        self.head_dim = 64
        self.xq = torch.randn(
            self.num_tokens, self.n_heads, self.head_dim, dtype=torch.bfloat16
        )
        self.xk = torch.randn(
            self.num_tokens, self.n_heads, self.head_dim, dtype=torch.bfloat16
        )
        self.rope_cache = torch.randn(
            self.num_tokens, 1, self.head_dim * 2, dtype=torch.float32
        )
        self.rope = CosSinRoPE(
            CosSinRoPE.Config(dim=self.head_dim, max_context_length=self.num_tokens)
        )

    def test_output_dtype_matches_input(self):
        xq_out, xk_out = self.rope.apply_rotary_emb(
            self.xq,
            self.xk,
            self.rope_cache,
        )
        self.assertEqual(xq_out.dtype, self.xq.dtype)
        self.assertEqual(xk_out.dtype, self.xk.dtype)

    def test_output_shape_matches_input(self):
        xq_out, xk_out = self.rope.apply_rotary_emb(
            self.xq,
            self.xk,
            self.rope_cache,
        )
        self.assertEqual(xq_out.shape, self.xq.shape)
        self.assertEqual(xk_out.shape, self.xk.shape)

    def test_computes_in_fp32(self):
        """Output must match a reference computed entirely in float32.

        Ensures inductor cannot fuse away the fp32 upcast when compiling
        adjacent ops (e.g. q_norm/k_norm) with the RoPE computation.
        """
        xq_out, xk_out = self.rope.apply_rotary_emb(
            self.xq,
            self.xk,
            self.rope_cache,
        )

        cos = self.rope_cache[..., : self.head_dim]
        sin = self.rope_cache[..., self.head_dim :]

        def rotate_half(x):
            half = x.shape[-1] // 2
            return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

        xq_ref = (
            (self.xq.float() * cos) + (rotate_half(self.xq.float()) * sin)
        ).bfloat16()
        xk_ref = (
            (self.xk.float() * cos) + (rotate_half(self.xk.float()) * sin)
        ).bfloat16()

        self.assertEqual((xq_out - xq_ref).abs().max().item(), 0.0)
        self.assertEqual((xk_out - xk_ref).abs().max().item(), 0.0)


class TestMaybeCheckMaxPos(unittest.TestCase):
    """Tests for the _maybe_check_max_pos bounds check."""

    def test_positions_within_bounds(self):
        positions = torch.tensor([0, 1, 2, 3])
        _maybe_check_max_pos(positions, max_valid_pos=3)

    def test_positions_at_boundary(self):
        positions = torch.tensor([0, 5, 10, 15])
        _maybe_check_max_pos(positions, max_valid_pos=15)

    def test_positions_out_of_bounds_raises(self):
        positions = torch.tensor([0, 1, 2, 16])
        with self.assertRaises(RuntimeError):
            _maybe_check_max_pos(positions, max_valid_pos=15)
            torch.cuda.synchronize() if torch.cuda.is_available() else None


class TestRoPEPositionBoundsComplex(unittest.TestCase):
    """RoPE complex-format apply must reject out-of-range positions."""

    def setUp(self):
        torch.manual_seed(42)
        self.head_dim = 64
        self.max_context_length = 32
        rope_cfg = ComplexRoPE.Config(
            dim=self.head_dim, max_context_length=self.max_context_length
        )
        self.rope = rope_cfg.build()
        self.assertIsInstance(self.rope, ComplexRoPE)

    def test_valid_positions(self):
        num_tokens = 16
        xq = torch.randn(num_tokens, 4, self.head_dim)
        xk = torch.randn(num_tokens, 4, self.head_dim)
        positions = torch.arange(num_tokens) % 8
        self.rope(xq, xk, positions)

    def test_out_of_range_positions_raises(self):
        num_tokens = 4
        xq = torch.randn(num_tokens, 4, self.head_dim)
        xk = torch.randn(num_tokens, 4, self.head_dim)
        positions = torch.tensor(
            [0, 1, self.max_context_length, self.max_context_length + 1]
        )
        with self.assertRaises(RuntimeError):
            self.rope(xq, xk, positions)


class TestRoPEPositionBoundsCosSin(unittest.TestCase):
    """RoPE cos/sin-format apply must reject out-of-range positions."""

    def setUp(self):
        torch.manual_seed(42)
        self.head_dim = 64
        self.max_context_length = 32
        rope_cfg = CosSinRoPE.Config(
            dim=self.head_dim, max_context_length=self.max_context_length
        )
        self.rope = rope_cfg.build()
        self.assertIsInstance(self.rope, CosSinRoPE)

    def test_valid_positions(self):
        num_tokens = 16
        xq = torch.randn(num_tokens, 4, self.head_dim)
        xk = torch.randn(num_tokens, 4, self.head_dim)
        positions = torch.arange(num_tokens) % 8
        self.rope(xq, xk, positions)

    def test_out_of_range_positions_raises(self):
        num_tokens = 4
        xq = torch.randn(num_tokens, 4, self.head_dim)
        xk = torch.randn(num_tokens, 4, self.head_dim)
        positions = torch.tensor(
            [0, 1, self.max_context_length, self.max_context_length + 1]
        )
        with self.assertRaises(RuntimeError):
            self.rope(xq, xk, positions)


class TestMRoPECache(unittest.TestCase):
    def test_rejects_invalid_sections(self):
        for sections, error in (
            ([2, 1], "must have 3 entries"),
            ([4, 3, -1], "must be non-negative"),
            ([1, 1, 1], "must sum to dim // 2"),
        ):
            with self.subTest(sections=sections):
                with self.assertRaisesRegex(ValueError, error):
                    MRoPE.Config(
                        dim=12,
                        max_context_length=8,
                        mrope_section=sections,
                    ).build()

    def test_rejects_invalid_position_width(self):
        num_tokens, head_dim = 2, 12
        rope = MRoPE.Config(
            dim=head_dim,
            max_context_length=8,
            mrope_section=[2, 2, 2],
        ).build()
        x = torch.randn(num_tokens, 1, head_dim)

        for width in (2, 4):
            with self.subTest(width=width):
                with self.assertRaisesRegex(ValueError, "must have shape"):
                    rope(x, x, torch.zeros(num_tokens, width, dtype=torch.long))

    def test_forward_accepts_three_axis_positions(self):
        torch.manual_seed(42)
        num_tokens, n_heads = 6, 4
        head_dim = 12
        rope = MRoPE.Config(
            dim=head_dim,
            max_context_length=8,
            mrope_section=[2, 2, 2],
        ).build()
        # (tokens, 3): per-token [temporal, height, width] positions.
        position_ids = torch.tensor(
            [
                [0, 1, 2],
                [1, 2, 3],
                [2, 3, 4],
                [3, 4, 5],
                [4, 5, 6],
                [5, 6, 7],
            ]
        )
        xq = torch.randn(num_tokens, n_heads, head_dim)
        xk = torch.randn(num_tokens, n_heads, head_dim)

        xq_out, xk_out = rope(xq, xk, position_ids)

        self.assertEqual(xq_out.shape, xq.shape)
        self.assertEqual(xk_out.shape, xk.shape)


class TestYaRNScaling(unittest.TestCase):
    """YaRN follows the explicit scaling policy, not the cache length.

    The cache is sized to the training sequence length, which can be shorter
    than ``original_seq_len`` (e.g. fine-tuning a YaRN checkpoint on short
    sequences), so it must not decide whether YaRN applies.
    """

    def test_zero_lower_correction_boundary(self):
        dim = 128
        rope_factor = 40.0
        inv_freq = _yarn_inv_freq(
            dim=dim,
            base=10000.0,
            rope_factor=rope_factor,
            beta_fast=32.0,
            beta_slow=1.0,
            original_seq_len=64,
            truncate=True,
        )
        unscaled_inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )

        self.assertEqual(inv_freq.shape, (dim // 2,))
        torch.testing.assert_close(inv_freq[0], unscaled_inv_freq[0])
        torch.testing.assert_close(inv_freq[17], unscaled_inv_freq[17] / rope_factor)

    def test_complex_rope_applies_below_original_sequence_length(self):
        yarn = ComplexRoPE.Config(
            dim=64,
            max_context_length=2048,
            scaling=YaRNScalingConfig(
                factor=40.0, original_seq_len=4096, mscale=0.0, mscale_all_dim=0.0
            ),
        ).build()
        unscaled = ComplexRoPE.Config(dim=64, max_context_length=2048).build()

        self.assertFalse(torch.equal(yarn.cache[1], unscaled.cache[1]))

    def test_deepseek_mscale_applies_below_original_sequence_length(self):
        from torchtitan.models.deepseek_v3 import build_model_config, MODEL_FLAVORS
        from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention

        _, max_context_length = MODEL_FLAVORS["debugmodel"]
        model_config = build_model_config(
            "debugmodel",
            attn_backend="flex",
            seq_len=max_context_length,
            parallelism=ParallelismConfig(),
        )
        attention_config = model_config.layers[0].attention
        assert isinstance(attention_config, DeepSeekMLAAttention.Config)
        assert isinstance(attention_config.rope.scaling, YaRNScalingConfig)
        attention_config.rope = dataclasses.replace(
            attention_config.rope,
            max_context_length=attention_config.rope.scaling.original_seq_len // 2,
        )
        attention = attention_config.build()

        expected_mscale = (
            0.1
            * attention_config.rope.scaling.mscale_all_dim
            * math.log(attention_config.rope.scaling.factor)
            + 1.0
        )
        expected_softmax_scale = (
            attention.qk_head_dim**-0.5 * expected_mscale * expected_mscale
        )
        self.assertEqual(attention.softmax_scale, expected_softmax_scale)

    def test_rope_cache_applies_cos_sin_scale(self):
        from transformers import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        expected_factor = 0.1 * math.log(4.0) + 1.0
        cases = (
            (1.0, 0.0, expected_factor, 1.0),
            (0.70, 0.70, 1.0, 0.1 * 0.70 * math.log(4.0) + 1.0),
            (0.0, 0.0, 1.0, 1.0),
        )

        for rope_cls in (ComplexRoPE, CosSinRoPE):
            for mscale, mscale_all_dim, expected_cache, expected_all_dim in cases:
                with self.subTest(
                    rope=rope_cls.__name__,
                    mscale=mscale,
                    mscale_all_dim=mscale_all_dim,
                ):
                    scaling = YaRNScalingConfig(
                        factor=4.0,
                        original_seq_len=32768,
                        mscale=mscale,
                        mscale_all_dim=mscale_all_dim,
                    )
                    rope_cfg = rope_cls.Config(
                        dim=8, max_context_length=16, scaling=scaling
                    )
                    self.assertAlmostEqual(
                        rope_cfg.cos_sin_scale(), expected_cache, places=12
                    )
                    self.assertAlmostEqual(
                        rope_cfg.all_dim_scale(), expected_all_dim, places=12
                    )

                    rope = rope_cfg.build()
                    if rope_cls is ComplexRoPE:
                        scales = rope.cache.abs()
                    else:
                        cos, sin = rope.cache.chunk(2, dim=-1)
                        scales = torch.hypot(cos, sin)

                    torch.testing.assert_close(
                        scales,
                        torch.full_like(scales, expected_cache),
                        rtol=1e-6,
                        atol=1e-6,
                    )

        for invalid_kwargs in (
            dict(factor=0.5, mscale=1.0, mscale_all_dim=0.0),
            dict(factor=float("nan"), mscale=1.0, mscale_all_dim=0.0),
            dict(factor=4.0, mscale=-0.1, mscale_all_dim=0.0),
            dict(factor=4.0, mscale=1.0, mscale_all_dim=-0.1),
            dict(factor=4.0, mscale=float("inf"), mscale_all_dim=0.0),
        ):
            with self.subTest(invalid=invalid_kwargs):
                with self.assertRaises(ValueError):
                    YaRNScalingConfig(**invalid_kwargs)

        # Verify CosSinRoPE's YaRN cos/sin cache directly matches Hugging Face.
        dim, seq_len = 64, 16
        scaling = YaRNScalingConfig(
            factor=4.0, original_seq_len=32768, mscale=1.0, mscale_all_dim=0.0
        )
        rope = CosSinRoPE.Config(
            dim=dim, max_context_length=seq_len, scaling=scaling
        ).build()
        hf_rope = Qwen3RotaryEmbedding(
            Qwen3Config(
                head_dim=dim,
                rope_parameters={
                    "rope_type": "yarn",
                    "rope_theta": rope.config.theta,
                    "factor": scaling.factor,
                    "beta_fast": scaling.beta_fast,
                    "beta_slow": scaling.beta_slow,
                    "original_max_position_embeddings": scaling.original_seq_len,
                    "truncate": scaling.truncate,
                },
            )
        )
        hf_cos, hf_sin = hf_rope(
            torch.empty(1, seq_len, dim), torch.arange(seq_len).unsqueeze(0)
        )
        expected_cache = torch.cat([hf_cos.squeeze(0), hf_sin.squeeze(0)], dim=-1)
        torch.testing.assert_close(rope.cache, expected_cache, rtol=1e-5, atol=1e-5)

    def test_attention_rejects_unsupported_rope_scaling(self):
        from torchtitan.models import deepseek_v4, qwen3, qwen3_5, qwen3_8_flash_next
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        all_dim_yarn = YaRNScalingConfig(factor=4.0, mscale=1.0, mscale_all_dim=1.0)
        rotated_yarn = YaRNScalingConfig(factor=4.0, mscale=1.0, mscale_all_dim=0.0)

        qwen3_cfg = qwen3.build_model_config(
            "debugmodel",
            attn_backend="flex",
            seq_len=512,
            parallelism=ParallelismConfig(),
        )
        qwen3_attn = qwen3_cfg.layers[0].attention
        with self.assertRaisesRegex(ValueError, "mscale_all_dim=0.0"):
            dataclasses.replace(
                qwen3_attn,
                rope=dataclasses.replace(qwen3_attn.rope, scaling=all_dim_yarn),
            )

        qwen35_cfg = qwen3_5.build_model_config(
            "debugmodel",
            attn_backend="flex",
            seq_len=512,
            parallelism=ParallelismConfig(),
        )
        qwen35_attn = next(
            layer.attention
            for layer in qwen35_cfg.layers
            if isinstance(layer.attention, Qwen35Attention.Config)
        )
        with self.assertRaisesRegex(ValueError, "mscale_all_dim=0.0"):
            dataclasses.replace(
                qwen35_attn,
                rope=dataclasses.replace(qwen35_attn.rope, scaling=all_dim_yarn),
            )

        flash_next_cfg = qwen3_8_flash_next.build_model_config(
            "debugmodel",
            seq_len=512,
            parallelism=ParallelismConfig(),
        )
        qsa_attn = next(
            layer.attention
            for layer in flash_next_cfg.layers
            if isinstance(layer.attention, Qwen35Attention.Config)
        )
        with self.assertRaisesRegex(ValueError, "mscale_all_dim=0.0"):
            dataclasses.replace(
                qsa_attn,
                rope=dataclasses.replace(qsa_attn.rope, scaling=all_dim_yarn),
            )
        with self.assertRaisesRegex(ValueError, "mscale_all_dim=0.0"):
            dataclasses.replace(
                qsa_attn.indexer,
                rope=dataclasses.replace(qsa_attn.indexer.rope, scaling=all_dim_yarn),
            )

        v4_cfg = deepseek_v4.build_model_config(
            "debugmodel", seq_len=512, parallelism=ParallelismConfig()
        )
        v4_attn = next(
            layer.attention
            for layer in v4_cfg.layers
            if isinstance(layer.attention.rope.scaling, YaRNScalingConfig)
        )
        for bad_scaling in (rotated_yarn, all_dim_yarn):
            with self.assertRaisesRegex(ValueError, "mscale=0.0, mscale_all_dim=0.0"):
                dataclasses.replace(
                    v4_attn,
                    rope=dataclasses.replace(v4_attn.rope, scaling=bad_scaling),
                )

        assert v4_attn.compressor is not None
        assert v4_attn.indexer is not None
        with self.assertRaisesRegex(ValueError, "mscale=0.0, mscale_all_dim=0.0"):
            dataclasses.replace(
                v4_attn.compressor,
                rope=dataclasses.replace(v4_attn.compressor.rope, scaling=rotated_yarn),
            )
        with self.assertRaisesRegex(ValueError, "mscale=0.0, mscale_all_dim=0.0"):
            dataclasses.replace(
                v4_attn.indexer,
                rope=dataclasses.replace(v4_attn.indexer.rope, scaling=rotated_yarn),
            )


class TestPerLayerRoPECache(unittest.TestCase):
    def test_gqa_attention_uses_layer_rope_cache(self):
        torch.manual_seed(42)
        dim = 8
        head_dim = 4
        attention = GQAttention.Config(
            n_heads=2,
            n_kv_heads=2,
            head_dim=head_dim,
            dim=dim,
            qkv_linear=QKVLinear.Config(
                head_dim=head_dim,
                n_heads=2,
                n_kv_heads=2,
                wqkv=Linear.Config(in_features=dim, out_features=3 * dim),
            ),
            wo=Linear.Config(in_features=dim, out_features=dim),
            inner_attention=VarlenInnerAttention.Config(),
            rope=ComplexRoPE.Config(dim=head_dim, max_context_length=16),
        ).build()
        attention.bfloat16()

        x = torch.randn(8, dim, dtype=torch.bfloat16)
        positions = torch.arange(8)
        attention_metadata = create_varlen_metadata_for_document(positions)

        with patch(
            "torchtitan.models.common.attention.attention._varlen_attn",
            side_effect=lambda q, k, v, *args, **kwargs: q,
        ):
            out = attention(x, attention_metadata, positions)

        self.assertIsNotNone(attention.rope)
        self.assertEqual(out.shape, x.shape)

    def test_decoder_builds_distinct_rope_modules_per_attention_layer(self):
        from torchtitan.models.llama3 import MODEL_FLAVORS

        build_config, max_context_length = MODEL_FLAVORS["debugmodel"]
        model = build_config(
            "flex", seq_len=max_context_length, parallelism=ParallelismConfig()
        ).build()
        layer_ropes = [layer.attention.rope for layer in model.layers.values()]

        self.assertTrue(all(isinstance(rope, RoPE) for rope in layer_ropes))
        self.assertEqual(len({id(rope) for rope in layer_ropes}), len(layer_ropes))

    def test_decoder_builds_distinct_rope_configs_per_attention_layer(self):
        from torchtitan.models.llama3 import MODEL_FLAVORS

        build_config, max_context_length = MODEL_FLAVORS["debugmodel"]
        cfg = build_config(
            "flex", seq_len=max_context_length, parallelism=ParallelismConfig()
        )
        layer_rope_cfgs = [layer.attention.rope for layer in cfg.layers]

        self.assertEqual(
            len({id(rope_cfg) for rope_cfg in layer_rope_cfgs}),
            len(layer_rope_cfgs),
        )


class TestRoPEBufferDtypeGuard(unittest.TestCase):
    def test_cache_values_survive_rejected_cast(self):
        for cls in (ComplexRoPE, CosSinRoPE):
            with self.subTest(rope=cls.__name__):
                rope = cls.Config(dim=8, max_context_length=16).build()
                expected = rope.cache.clone()
                with self.assertRaises(ValueError):
                    rope.to(torch.bfloat16)
                torch.testing.assert_close(rope.cache, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
