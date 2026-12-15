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
            scaling=YaRNScalingConfig(factor=40.0, original_seq_len=4096),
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
        scaling = attention_config.rope.scaling
        assert isinstance(scaling, YaRNScalingConfig)
        attention_config.rope = dataclasses.replace(
            attention_config.rope,
            max_context_length=scaling.original_seq_len // 2,
        )
        attention = attention_config.build()

        expected_mscale = 0.1 * 0.70 * math.log(scaling.factor) + 1.0
        expected_softmax_scale = (
            attention.qk_head_dim**-0.5 * expected_mscale * expected_mscale
        )
        self.assertEqual(attention.softmax_scale, expected_softmax_scale)

    def test_yarn_attention_factor(self):
        factor = 4.0
        default_scale = 0.1 * math.log(factor) + 1.0
        cases = (
            (YaRNScalingConfig(factor=factor), default_scale),
            (YaRNScalingConfig(factor=factor, attention_factor_override=1.0), 1.0),
            (YaRNScalingConfig(factor=factor, attention_factor_override=1.25), 1.25),
        )

        for rope_cls in (ComplexRoPE, CosSinRoPE):
            for scaling, expected_scale in cases:
                with self.subTest(rope=rope_cls.__name__, scaling=scaling):
                    rope = rope_cls.Config(
                        dim=8, max_context_length=16, scaling=scaling
                    ).build()

                    if rope_cls is ComplexRoPE:
                        scales = rope.cache.abs()
                    else:
                        cos, sin = rope.cache.chunk(2, dim=-1)
                        scales = torch.hypot(cos, sin)

                    torch.testing.assert_close(
                        scales,
                        torch.full_like(scales, expected_scale),
                        rtol=1e-6,
                        atol=1e-6,
                    )

        for bad_factor in (0.5, 0.0, -1.0):
            with self.subTest(bad_factor=bad_factor):
                with self.assertRaisesRegex(ValueError, "factor must be >= 1"):
                    YaRNScalingConfig(factor=bad_factor)

        for bad_override in (0.0, -1.0):
            with self.subTest(bad_override=bad_override):
                with self.assertRaisesRegex(
                    ValueError, "attention_factor_override must be positive"
                ):
                    YaRNScalingConfig(
                        factor=factor, attention_factor_override=bad_override
                    )

    def test_shipped_yarn_flavors_preserve_softmax_scale_and_unit_rope(self):
        from torchtitan.models import deepseek_v3, deepseek_v4, gpt_oss, kimi_k2_7

        def expected_scale(head_dim: int, factor: float, mscale: float = 1.0) -> float:
            attention_factor = 0.1 * mscale * math.log(factor) + 1.0
            return (head_dim**-0.5) * attention_factor * attention_factor

        folding_cases = (
            (deepseek_v3, "debugmodel", expected_scale(192, 40.0, 0.70)),
            (deepseek_v3, "16B", expected_scale(192, 40.0, 0.70)),
            (deepseek_v3, "236B", expected_scale(192, 40.0, 1.0)),
            (deepseek_v3, "671B", expected_scale(192, 40.0, 1.0)),
            (kimi_k2_7, "debugmodel", expected_scale(192, 40.0, 0.70)),
            (kimi_k2_7, "moonlight-16B-A3B", 192**-0.5),
            (kimi_k2_7, "Kimi-VL-A3B", 192**-0.5),
            (kimi_k2_7, "Kimi-K2.5", expected_scale(192, 64.0, 1.0)),
            (gpt_oss, "debugmodel", expected_scale(64, 32.0, 1.0)),
            (gpt_oss, "20b", expected_scale(64, 32.0, 1.0)),
            (gpt_oss, "120b", expected_scale(64, 32.0, 1.0)),
        )
        for mod, flavor, expected_softmax_scale in folding_cases:
            with self.subTest(model=mod.__name__, flavor=flavor):
                cfg = mod.build_model_config(
                    flavor,
                    attn_backend="flex",
                    seq_len=512,
                    parallelism=ParallelismConfig(),
                )
                layers = (
                    cfg.layers if hasattr(cfg, "layers") else cfg.language_model.layers
                )
                for layer in layers:
                    attn = layer.attention
                    self.assertEqual(attn.rope.attention_factor(), 1.0)
                    self.assertEqual(attn.softmax_scale, expected_softmax_scale)
                    if isinstance(attn.rope.scaling, YaRNScalingConfig):
                        self.assertEqual(attn.yarn_factor, attn.rope.scaling.factor)
                    else:
                        self.assertEqual(attn.yarn_factor, 1.0)

        for flavor in deepseek_v4.MODEL_FLAVORS:
            with self.subTest(model="deepseek_v4", flavor=flavor):
                cfg = deepseek_v4.build_model_config(
                    flavor, seq_len=512, parallelism=ParallelismConfig()
                )
                for layer in cfg.layers:
                    self.assertEqual(layer.attention.rope.attention_factor(), 1.0)

        # DeepSeekV4Attention un-rotates with inverse=True and must reject scaled RoPE.
        v4_cfg = deepseek_v4.build_model_config(
            "debugmodel", seq_len=512, parallelism=ParallelismConfig()
        )
        v4_attn = next(
            layer.attention
            for layer in v4_cfg.layers
            if isinstance(layer.attention.rope.scaling, YaRNScalingConfig)
        )
        scaled_rope = dataclasses.replace(
            v4_attn.rope, scaling=YaRNScalingConfig(factor=4.0)
        )
        with self.assertRaisesRegex(ValueError, "requires unit-norm RoPE"):
            dataclasses.replace(v4_attn, rope=scaled_rope)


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
