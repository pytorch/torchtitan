# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kimi K3 multi-head latent attention backends."""

from dataclasses import dataclass

import torch
import torch_remat as remat

from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.common.attention import (
    Attention,
    FlexAttentionMetadata,
    local_head_split,
    MLAAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.nn_modules import RMSNorm

__all__ = [
    "KimiMLAAttention",
]

# Shape suffixes:
# T = packed token count (num_tokens)
# D = model dimension (dim)
# H = attention head count (n_heads)
# L = low-rank KV latent dimension (kv_lora_rank)
# N = per-head non-positional key dimension (qk_nope_head_dim)
# R = head-shared key dimension (qk_rope_head_dim)
# V = per-head value dimension (v_head_dim)
# C = compressed KV channels (L + R)
# K = full per-head query/key dimension (q_head_dim = N + R)
# P = packed per-head KV channels (N + V)


class KimiMLAAttention(Attention):
    """Kimi K3 multi-head latent attention.

    Unlike DeepSeek-V3 MLA, the released K3 configuration sets
    ``mla_use_nope=True``: the RoPE-sized query/key slices remain part of the
    projected head, but no rotary transform is applied, so this has no rope
    config at all. Attention delegates to the configured MLA backend.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        dim: int
        kv_lora_rank: int
        qk_nope_head_dim: int
        qk_rope_head_dim: int
        v_head_dim: int
        wq_a: Linear.Config
        q_norm: RMSNorm.Config
        wq_b: Linear.Config
        wkv_a: Linear.Config
        kv_norm: RMSNorm.Config
        gate: Linear.Config
        wo: Linear.Config
        inner_attention: MLAAttention.Config  # pyrefly: ignore[bad-override]

        def __post_init__(self) -> None:
            Attention.Config.__post_init__(self)
            if not isinstance(self.inner_attention, MLAAttention.Config):
                raise ValueError(
                    "KimiMLAAttention requires an MLAAttention.Config, "
                    f"but got {type(self.inner_attention).__qualname__}."
                )

        @property
        def softmax_scale(self) -> float:
            """Attention softmax scale."""
            return (self.qk_nope_head_dim + self.qk_rope_head_dim) ** -0.5

        def flops(self, positions: torch.Tensor) -> int:
            from torchtitan.models.common.flops import quadratic_attention_flops

            # A causal query at document position p attends to p + 1 keys.
            return quadratic_attention_flops(
                num_heads=self.n_heads,
                qk_head_dim=self.qk_nope_head_dim + self.qk_rope_head_dim,
                v_head_dim=self.v_head_dim,
                num_keys=positions + 1,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.scale = config.softmax_scale

        self.wq_a = config.wq_a.build()
        self.q_norm = config.q_norm.build()
        self.wq_b = config.wq_b.build()
        self.wkv_a = config.wkv_a.build()
        self.kv_norm = config.kv_norm.build()
        self.inner_attention = config.inner_attention.build()
        self.gate = config.gate.build()
        self.wo = config.wo.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: FlexAttentionMetadata
        | VarlenAttentionMetadata
        | None = None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions, padding_mask, aux_loss_denominator

        # The MLA and gate projections all consume x. Gather once at their
        # common attention boundary.
        x_TD = maybe_gather_tp_input(self, x_TD)

        q_TC = self.wq_a(x_TD)
        remat.recompute_needs_tensor(q_TC)
        q_THK = local_head_split(
            self.wq_b(self.q_norm(q_TC)), self.q_head_dim, cp_shard_dim=0
        )

        compressed_kv_TC = self.wkv_a(x_TD)
        remat.recompute_needs_tensor(compressed_kv_TC)
        kv_latent_TC, k_shared_TR = torch.split(
            compressed_kv_TC,
            [self.kv_lora_rank, self.qk_rope_head_dim],
            dim=-1,
        )
        kv_c_normed_TL = self.kv_norm(kv_latent_TC)
        out_THV = self.inner_attention(
            q_THK,
            kv_c_normed_TL,
            k_shared_TR,
            attention_metadata=attention_metadata,
            scale=self.scale,
        )
        gate_TD = self.gate(x_TD)
        remat.recompute_needs_tensor(out_THV, gate_TD)
        out_TD = self._apply_output_gate(out_THV, gate_TD)
        return self.wo(out_TD)

    @staticmethod
    @local_compile("attn_output_gate", batch_invariant=True)
    def _apply_output_gate(
        out_THV: torch.Tensor, gate_TD: torch.Tensor
    ) -> torch.Tensor:
        """Flatten attention heads and gate the output with ``sigmoid(gate_TD)``."""
        return out_THV.flatten(-2) * torch.sigmoid(gate_TD)
