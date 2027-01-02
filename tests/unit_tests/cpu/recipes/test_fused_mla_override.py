# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest
from types import SimpleNamespace
from typing import cast

import torch
import triton

from torchtitan.config import apply_overrides, OverrideConfig
from torchtitan.config.transform import ContextParallelTransform
from torchtitan.models.common.attention import FlexInnerAttention, MLAAttention
from torchtitan.models.common.attention.cp_mla import (
    AllGatherKVMLAFlexAttention,
    UlyssesMLAAttention,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention
from torchtitan.models.deepseek_v3.model import DeepSeekV3Model
from torchtitan_recipes.overrides.fused_mla import (
    _fused_k_rope_kernel,
    _fused_kv_backward_kernel,
    _fused_q_rope_kernel,
    _restore_q_if_in_place,
    _save_q_if_in_place,
    fused_mla,
    FusedMLAAttention,
)
from torchtitan_recipes.tests.models.deepseek_v3 import deepseek_v3_debugmodel


class TestFusedMLAOverrideConfig(unittest.TestCase):
    @staticmethod
    def _attention_config():
        return DeepSeekMLAAttention.Config(
            dim=64,
            n_heads=4,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            wq=Linear.Config(in_features=64, out_features=128),
            wkv_a=Linear.Config(in_features=64, out_features=48),
            wo=Linear.Config(in_features=64, out_features=64),
            q_norm=RMSNorm.Config(normalized_shape=1),
            kv_norm=RMSNorm.Config(normalized_shape=32),
            rope=ComplexRoPE.Config(dim=16, max_context_length=128),
            inner_attention=MLAAttention.Config(
                wkv_b=Linear.Config(in_features=32, out_features=128),
                packed_kv_head_dim=32,
                inner_attention=FlexInnerAttention.Config(),
            ),
        )

    def test_supports_cp_backends_for_either_transform_order(self):
        for backend in (AllGatherKVMLAFlexAttention, UlyssesMLAAttention):
            for override_first in (False, True):
                with self.subTest(
                    backend=backend.__name__, override_first=override_first
                ):
                    config = self._attention_config()
                    if override_first:
                        config = fused_mla(config)
                    model = SimpleNamespace(layers=[config])
                    ContextParallelTransform(
                        inner_attention_map={MLAAttention: backend}
                    ).transform(model)
                    config = model.layers[0]
                    if not override_first:
                        config = fused_mla(config)

                    attention = config.build()
                    self.assertIsInstance(attention, FusedMLAAttention)
                    self.assertIsInstance(attention.inner_attention, backend)
                    self.assertEqual(
                        list(attention.state_dict()),
                        list(self._attention_config().build().state_dict()),
                    )

    def test_non_cp_backend_still_builds(self):
        config = fused_mla(self._attention_config())
        self.assertIsInstance(config.build(), FusedMLAAttention)

    def test_all_kernels_are_autotuned_over_head_geometry(self):
        """Launch configuration is tuned per shape, not hard-coded."""
        for kernel in (
            _fused_q_rope_kernel,
            _fused_k_rope_kernel,
            _fused_kv_backward_kernel,
        ):
            self.assertIsInstance(kernel, triton.runtime.Autotuner)
            self.assertEqual(kernel.keys[:3], ["N_HEADS", "Q_NOPE_DIM", "ROPE_DIM"])
            self.assertGreater(len(kernel.configs), 1)
        # COPY_NOPE must stay out of the key so both Q variants share one
        # tuning result and therefore agree bitwise.
        self.assertNotIn("COPY_NOPE", _fused_q_rope_kernel.keys)

    def test_deterministic_mode_pins_one_config_and_skips_tuning(self):
        """Determinism must not depend on which config a benchmark picked."""
        kernels = (
            _fused_q_rope_kernel,
            _fused_k_rope_kernel,
            _fused_kv_backward_kernel,
        )
        was_enabled = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, was_enabled)

        torch.use_deterministic_algorithms(True)
        for kernel in kernels:
            self.assertIsNotNone(kernel.early_config_prune)
            # Exactly one config makes Triton skip benchmarking outright.
            self.assertEqual(len(kernel.early_config_prune(kernel.configs, {})), 1)

        torch.use_deterministic_algorithms(False)
        for kernel in kernels:
            self.assertEqual(
                len(kernel.early_config_prune(kernel.configs, {})),
                len(kernel.configs),
            )
        self.assertIs(_fused_q_rope_kernel.pre_hook, _save_q_if_in_place)
        self.assertIs(_fused_q_rope_kernel.post_hook, _restore_q_if_in_place)

    def test_q_rope_autotune_restores_only_in_place_calls(self):
        # An in-place call rotates its input, so the autotuner has to restore
        # it between candidate runs or every trial past the first measures
        # (and leaves behind) doubly rotated data.
        q = torch.randn(8)
        original = q.clone()
        _save_q_if_in_place({"q": q, "q_out": q})
        q.mul_(2)
        _restore_q_if_in_place({"q": q, "q_out": q}, None)
        torch.testing.assert_close(q, original, rtol=0, atol=0)

        # A functional call leaves its input untouched, so restoring it would
        # only bump its version counter, which activation checkpointing reads
        # as an in-place modification of a saved tensor.
        q, q_out = torch.randn(8), torch.empty(8)
        version = q._version
        _save_q_if_in_place({"q": q, "q_out": q_out})
        q_out.fill_(1.0)
        _restore_q_if_in_place({"q": q, "q_out": q_out}, None)
        self.assertEqual(q._version, version)

    def test_override_replaces_all_debug_attention_configs(self):
        config = deepseek_v3_debugmodel(seq_len=2048)
        model_config = cast(DeepSeekV3Model.Config, config.model)
        stock_attention_config = copy.deepcopy(model_config.layers[0].attention)

        replacements = apply_overrides(
            OverrideConfig(
                imports=["torchtitan_recipes.overrides.fused_mla.fused_mla"],
            ),
            config,
        )

        self.assertEqual(len(replacements), len(model_config.layers))
        self.assertTrue(
            all(
                isinstance(layer.attention, FusedMLAAttention.Config)
                for layer in model_config.layers
            )
        )

        stock_attention = stock_attention_config.build()
        fused_attention = model_config.layers[0].attention.build()
        self.assertEqual(
            list(stock_attention.state_dict()),
            list(fused_attention.state_dict()),
        )


if __name__ == "__main__":
    unittest.main()
