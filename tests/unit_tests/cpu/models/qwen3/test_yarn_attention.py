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
from torchtitan.models.common.attention import GQAttention, InnerAttention
from torchtitan.models.common.rope import YaRNScalingConfig
from torchtitan.models.qwen3 import build_model_config
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    apply_rotary_pos_emb,
    Qwen3Attention,
    Qwen3RotaryEmbedding,
    repeat_kv,
)


class TestQwen3YaRNAttentionParity(unittest.TestCase):
    def test_attention_scores_and_outputs_match_hf(self):
        """Qwen3 GQAttention matches HF pre-softmax scores and outputs, with and without YaRN."""
        for use_yarn in (False, True):
            with self.subTest(use_yarn=use_yarn):
                torch.manual_seed(0)
                num_tokens = 16
                original_seq_len = 32768
                yarn_factor = 4.0

                # Build TorchTitan Qwen3 layer-0 attention with a score-recording backend.
                model_config = build_model_config(
                    "debugmodel", seq_len=64, parallelism=ParallelismConfig()
                )
                attention_config = model_config.layers[0].attention
                assert isinstance(attention_config, GQAttention.Config)
                assert attention_config.rope is not None
                assert attention_config.qk_norm is not None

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
                    inner_attention=_RecordingEagerInnerAttention.Config(),
                )
                titan_attention = attention_config.build().float()

                # Build the matching HF Qwen3 attention and copy its weights into TorchTitan.
                hf_rope_params: dict[str, object] = {
                    "rope_type": "yarn" if use_yarn else "default",
                    "rope_theta": rope_config.theta,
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

                hf_config = Qwen3Config(
                    hidden_size=model_config.dim,
                    num_attention_heads=attention_config.n_heads,
                    num_key_value_heads=attention_config.n_kv_heads,
                    head_dim=titan_attention.head_dim,
                    rms_norm_eps=attention_config.qk_norm.eps,
                    attention_bias=False,
                    rope_parameters=hf_rope_params,
                )
                hf_config._attn_implementation = "eager"
                hf_rope = Qwen3RotaryEmbedding(hf_config)
                hf_attention = Qwen3Attention(hf_config, layer_idx=0).float()
                _copy_hf_qwen3_attention_weights(titan_attention, hf_attention)

                torch.testing.assert_close(
                    rope_config.inv_freq(), hf_rope.inv_freq, rtol=1e-5, atol=0
                )
                self.assertAlmostEqual(
                    rope_config.attention_scaling(),
                    hf_rope.attention_scaling,
                    places=7,
                )

                # Run HF attention and compute its exact pre-softmax scores.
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

                head_dim = titan_attention.head_dim
                q_hf = hf_attention.q_norm(
                    hf_attention.q_proj(x_1TD).view(1, num_tokens, -1, head_dim)
                ).transpose(1, 2)
                k_hf = hf_attention.k_norm(
                    hf_attention.k_proj(x_1TD).view(1, num_tokens, -1, head_dim)
                ).transpose(1, 2)
                q_hf, k_hf = apply_rotary_pos_emb(q_hf, k_hf, cos, sin)
                k_hf = repeat_kv(k_hf, hf_attention.num_key_value_groups)
                hf_scores = (
                    torch.matmul(q_hf, k_hf.transpose(2, 3)) * hf_attention.scaling
                )

                # Run TorchTitan attention and compare scores and outputs against HF.
                titan_out_TD = titan_attention(
                    x_1TD.squeeze(0), attention_metadata=None, positions=positions_T
                )

                assert isinstance(
                    titan_attention.inner_attention, _RecordingEagerInnerAttention
                )
                titan_scores = titan_attention.inner_attention.last_scores
                assert titan_scores is not None

                torch.testing.assert_close(
                    titan_scores, hf_scores, atol=1e-5, rtol=1e-5
                )
                torch.testing.assert_close(
                    titan_out_TD, hf_out_1TD.squeeze(0), atol=1e-5, rtol=1e-5
                )


class _RecordingEagerInnerAttention(InnerAttention):
    """CPU eager causal attention that records pre-softmax scores."""

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.last_scores: torch.Tensor | None = None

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
        num_tokens, num_heads, head_dim = q_THK.shape
        num_kv_heads = k_THK.shape[1]
        effective_scale = head_dim**-0.5 if scale is None else scale

        q_1HTK = q_THK.transpose(0, 1).unsqueeze(0)
        k_1HTK = k_THK.transpose(0, 1).unsqueeze(0)
        v_1HTV = v_THV.transpose(0, 1).unsqueeze(0)

        if enable_gqa and num_heads != num_kv_heads:
            num_groups = num_heads // num_kv_heads
            k_1HTK = repeat_kv(k_1HTK, num_groups)
            v_1HTV = repeat_kv(v_1HTV, num_groups)

        scores = torch.matmul(q_1HTK, k_1HTK.transpose(2, 3)) * effective_scale
        self.last_scores = scores.detach().clone()

        causal_mask = torch.triu(
            torch.full((num_tokens, num_tokens), float("-inf"), dtype=scores.dtype),
            diagonal=1,
        )
        attn_weights = F.softmax(scores + causal_mask, dim=-1, dtype=torch.float32).to(
            q_THK.dtype
        )
        out_1HTV = torch.matmul(attn_weights, v_1HTV)
        return out_1HTV.squeeze(0).transpose(0, 1)


def _copy_hf_qwen3_attention_weights(
    titan_attention: GQAttention,
    hf_attention: Qwen3Attention,
) -> None:
    """Copy HF Qwen3Attention weights into a TorchTitan GQAttention layer."""
    n_kv_heads = titan_attention.n_kv_heads
    heads_per_kv = titan_attention.n_heads // n_kv_heads
    head_dim = titan_attention.head_dim
    hidden_dim = hf_attention.q_proj.in_features

    with torch.no_grad():
        q_weight = hf_attention.q_proj.weight.view(
            n_kv_heads, heads_per_kv, head_dim, hidden_dim
        )
        k_weight = hf_attention.k_proj.weight.view(n_kv_heads, 1, head_dim, hidden_dim)
        v_weight = hf_attention.v_proj.weight.view(n_kv_heads, 1, head_dim, hidden_dim)
        wqkv_weight = torch.cat([q_weight, k_weight, v_weight], dim=1).reshape(
            -1, hidden_dim
        )
        titan_attention.qkv_linear.wqkv.weight.copy_(wqkv_weight)
        titan_attention.wo.weight.copy_(hf_attention.o_proj.weight)
        assert titan_attention.q_norm is not None and titan_attention.k_norm is not None
        titan_attention.q_norm.weight.copy_(hf_attention.q_norm.weight)
        titan_attention.k_norm.weight.copy_(hf_attention.k_norm.weight)


if __name__ == "__main__":
    unittest.main()
