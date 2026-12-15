# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import unittest

import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import InnerAttention
from torchtitan.models.common.rope import YaRNScalingConfig
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan.models.qwen3_5.model import Qwen35Attention
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5TextRotaryEmbedding,
)


class TestQwen35YaRNAttentionParity(unittest.TestCase):
    def test_partial_rope_attention_matches_hf(self):
        """Qwen35Attention matches HF partial-RoPE outputs with and without YaRN."""
        for use_yarn in (False, True):
            with self.subTest(use_yarn=use_yarn):
                torch.manual_seed(0)
                num_tokens = 16
                original_seq_len = 32768
                yarn_factor = 4.0

                # Build TorchTitan Qwen3.5 full-attention layer with CPU eager SDPA.
                model_config = build_model_config(
                    "debugmodel", seq_len=64, parallelism=ParallelismConfig()
                )
                attention_config = next(
                    layer.attention
                    for layer in model_config.layers
                    if isinstance(layer.attention, Qwen35Attention.Config)
                )

                rope_config = attention_config.rope
                yarn_scaling: YaRNScalingConfig | None = None
                if use_yarn:
                    yarn_scaling = YaRNScalingConfig(
                        factor=yarn_factor,
                        original_seq_len=original_seq_len,
                    )
                    rope_config = dataclasses.replace(rope_config, scaling=yarn_scaling)

                attention_config = dataclasses.replace(
                    attention_config,
                    rope=rope_config,
                    inner_attention=_EagerCPUInnerAttention.Config(),
                )
                titan_attention = attention_config.build().float()

                # Build the matching HF Qwen3.5 attention and copy weights into TorchTitan.
                partial_rotary_factor = (
                    attention_config.rotary_dim / attention_config.head_dim
                )
                hf_rope_params: dict[str, object] = {
                    "rope_type": "yarn" if use_yarn else "default",
                    "rope_theta": rope_config.theta,
                    "partial_rotary_factor": partial_rotary_factor,
                    "mrope_section": rope_config.mrope_section,
                }
                if yarn_scaling is not None:
                    hf_rope_params.update(
                        {
                            "factor": yarn_scaling.factor,
                            "beta_fast": yarn_scaling.beta_fast,
                            "beta_slow": yarn_scaling.beta_slow,
                            "original_max_position_embeddings": yarn_scaling.original_seq_len,
                            "truncate": yarn_scaling.truncate,
                        }
                    )

                hf_config = Qwen3_5TextConfig(
                    hidden_size=model_config.dim,
                    num_attention_heads=attention_config.n_heads,
                    num_key_value_heads=attention_config.n_kv_heads,
                    head_dim=attention_config.head_dim,
                    partial_rotary_factor=partial_rotary_factor,
                    rms_norm_eps=attention_config.q_norm.eps,
                    attention_bias=False,
                    rope_parameters=hf_rope_params,
                )
                hf_config._attn_implementation = "eager"
                hf_rope = Qwen3_5TextRotaryEmbedding(hf_config)
                hf_attention = Qwen3_5Attention(hf_config, layer_idx=0).float()

                with torch.no_grad():
                    titan_attention.wq.weight.copy_(hf_attention.q_proj.weight)
                    titan_attention.wk.weight.copy_(hf_attention.k_proj.weight)
                    titan_attention.wv.weight.copy_(hf_attention.v_proj.weight)
                    titan_attention.wo.weight.copy_(hf_attention.o_proj.weight)
                    titan_attention.q_norm.weight.copy_(hf_attention.q_norm.weight)
                    titan_attention.k_norm.weight.copy_(hf_attention.k_norm.weight)

                torch.testing.assert_close(
                    rope_config.inv_freq(), hf_rope.inv_freq, rtol=1e-5, atol=0
                )
                self.assertAlmostEqual(
                    rope_config.attention_scaling(),
                    hf_rope.attention_scaling,
                    places=7,
                )

                # Compare attention outputs on identical inputs.
                x_1TD = torch.randn(
                    1, num_tokens, model_config.dim, dtype=torch.float32
                )
                positions_T = torch.arange(num_tokens, dtype=torch.long)

                cos, sin = hf_rope(x_1TD, positions_T.unsqueeze(0))
                causal_mask = torch.triu(
                    torch.full((1, 1, num_tokens, num_tokens), float("-inf")),
                    diagonal=1,
                )
                hf_out_1TD, _ = hf_attention(x_1TD, (cos, sin), causal_mask)

                titan_out_TD = titan_attention(
                    x_1TD.squeeze(0), attention_metadata=None, positions=positions_T
                )

                torch.testing.assert_close(
                    titan_out_TD, hf_out_1TD.squeeze(0), atol=1e-5, rtol=1e-5
                )


class _EagerCPUInnerAttention(InnerAttention):
    """CPU eager causal attention using PyTorch SDPA."""

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__()

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata=None,
        scale: float | None = None,
        enable_gqa: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        del attention_metadata, kwargs
        q_1HTK = q_THK.transpose(0, 1).unsqueeze(0)
        k_1HTK = k_THK.transpose(0, 1).unsqueeze(0)
        v_1HTV = v_THV.transpose(0, 1).unsqueeze(0)
        out_1HTV = F.scaled_dot_product_attention(
            q_1HTK,
            k_1HTK,
            v_1HTV,
            is_causal=True,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        return out_1HTV.squeeze(0).transpose(0, 1)


if __name__ == "__main__":
    unittest.main()
