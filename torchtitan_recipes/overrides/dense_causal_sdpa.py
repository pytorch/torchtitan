# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in dense causal BF16 SDPA for one continuous, unpadded token row.

A row that holds one causal context (e.g. already-aligned, pre-tokenized
rows with ``max_num_documents=1``) needs no document offsets: dense
``F.scaled_dot_product_attention`` with ``is_causal=True`` computes the same
attention as single-segment varlen. Activate it with ``--override``::

    torchtitan_recipes.overrides.dense_causal_sdpa.dense_causal_bf16_sdpa

For DeepSeek MLA fusion, use ``dense_causal_fused_mla`` instead of separate
fused-MLA and dense-inner overrides, so one factory owns the parent/child
change. MLA's projection/sharding wrapper is retained; only its Q/K/V
attention leaf changes.

Context parallelism and sliding-window attention are unsupported. Sequence
parallelism is supported when the attention projections gather the complete
token row before this kernel boundary.
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from torchtitan.config import derive, override
from torchtitan.models.common.attention import (
    InnerAttention,
    MLAAttention,
    VarlenAttentionMetadata,
    VarlenInnerAttention,
)
from torchtitan.models.common.attention.attention import _varlen_attn_dtype
from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention

__all__ = [
    "DenseCausalBf16SDPA",
    "dense_causal_bf16_sdpa",
    "dense_causal_fused_mla",
]

# T = tokens, H = heads, K = query/key head dimension, V = value head dimension.


@spmd.no_typecheck(out_types=spmd.PartitionSpec(("dp", "cp"), "tp", None))
def _dense_causal_sdpa(
    q_THK: torch.Tensor,
    k_THK: torch.Tensor,
    v_THV: torch.Tensor,
    *,
    scale: float | None,
    enable_gqa: bool,
    backends: list[SDPBackend],
) -> torch.Tensor:
    """Run SDPA on strided batch/head views at the opaque kernel boundary.

    Deterministic mode needs no filtering here: PyTorch already excludes
    cuDNN for dense SDPA under ``use_deterministic_algorithms``.
    """
    with sdpa_kernel(backends, set_priority=True):
        out_BHTV = F.scaled_dot_product_attention(
            q_THK.transpose(0, 1).unsqueeze(0),
            k_THK.transpose(0, 1).unsqueeze(0),
            v_THV.transpose(0, 1).unsqueeze(0),
            is_causal=True,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    return out_BHTV.squeeze(0).transpose(0, 1)


class DenseCausalBf16SDPA(VarlenInnerAttention):
    """Causal BF16 attention over one row, with the configured SDPA backends."""

    @dataclass(kw_only=True, slots=True)
    class Config(VarlenInnerAttention.Config):
        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            """Validate one continuous row once during input preprocessing."""
            del max_num_documents
            if positions.ndim != 1 or positions.numel() == 0:
                raise ValueError(
                    "Dense causal SDPA requires a nonempty 1D position row."
                )
            # Shapes are known on the host: reject several rows per microbatch
            # here rather than as a device-side assert on the positions.
            if (
                max_context_length is not None
                and positions.numel() > max_context_length
            ):
                raise ValueError(
                    "Dense causal SDPA requires one row per microbatch, but the "
                    f"microbatch has {positions.numel()} tokens for a maximum "
                    f"context length of {max_context_length}."
                )
            torch._assert_async(
                (positions[1:] == positions[:-1] + 1).all(),
                "Dense causal SDPA requires continuous positions: one context "
                "row per microbatch.",
            )
            if padding_mask is not None:
                if padding_mask.shape != positions.shape:
                    raise ValueError("padding_mask must match the position row.")
                torch._assert_async(
                    ~padding_mask.any(), "Dense causal SDPA does not support padding."
                )
            # [0, T] built on the device: a host-to-device torch.tensor copy would
            # block the host on every microbatch until queued GPU work finishes.
            num_tokens = positions.numel()
            offsets = torch.arange(
                0,
                2 * num_tokens,
                num_tokens,
                dtype=torch.int32,
                device=positions.device,
            )
            if spmd.is_type_checking():
                spmd.mutate_type(offsets, "dp", src=spmd.R, dst=spmd.V)
            return VarlenAttentionMetadata(
                cu_seq_q=offsets,
                cu_seq_k=offsets,
                max_q=num_tokens,
                max_k=num_tokens,
            )

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: VarlenAttentionMetadata,
        scale: float | None = None,
        out_transform=None,
        **kwargs,
    ) -> torch.Tensor:
        """Apply causal SDPA to BF16 projections covering the complete row."""
        if out_transform is not None:
            raise ValueError(
                "Dense causal SDPA does not expose an LSE output transform."
            )
        # The override matches any plain varlen leaf; noncausal metadata (e.g.
        # Flux's window_size=(-1, -1)) must not silently become causal.
        if attention_metadata.window_size != (-1, 0):
            raise ValueError(
                "Dense causal SDPA requires causal metadata, got window_size="
                f"{attention_metadata.window_size}."
            )
        # CP or a partial SP layout would hand this kernel part of the row.
        if q_THK.shape[0] != attention_metadata.max_q:
            raise ValueError(
                "Dense causal SDPA projections must cover one complete token row; "
                "CP and incomplete SP layouts are unsupported."
            )
        # Run in the dtype the replaced varlen leaf runs in.
        attn_dtype = _varlen_attn_dtype(v_THV.dtype)
        return _dense_causal_sdpa(
            q_THK.to(attn_dtype),
            k_THK.to(attn_dtype),
            v_THV.to(attn_dtype),
            scale=scale,
            enable_gqa=kwargs.get("enable_gqa", False),
            backends=self.sdpa_backends,
        ).to(q_THK.dtype)


@override(
    target=InnerAttention.Config,
    description="Use dense causal BF16 SDPA for continuous unpadded token rows.",
)
def dense_causal_bf16_sdpa(
    cfg: InnerAttention.Config,
) -> InnerAttention.Config:
    """Replace the causal leaf while preserving MLA projection/sharding wrappers."""
    if isinstance(cfg, MLAAttention.Config):
        return derive(
            cfg, type(cfg), inner_attention=dense_causal_bf16_sdpa(cfg.inner_attention)
        )
    if type(cfg) is not VarlenInnerAttention.Config or not cfg.is_full_attention:
        raise ValueError(
            "Dense causal SDPA requires plain causal Varlen attention; CP and sliding windows are unsupported."
        )
    return derive(cfg, DenseCausalBf16SDPA.Config)


@override(
    target=DeepSeekMLAAttention.Config,
    exact=True,
    description="Compose existing fused DeepSeek MLA with dense causal BF16 attention.",
)
def dense_causal_fused_mla(
    cfg: DeepSeekMLAAttention.Config,
) -> DeepSeekMLAAttention.Config:
    """Replace MLA assembly and its inner attention as one coherent override."""
    from torchtitan_recipes.overrides.fused_mla import fused_mla

    fused_config = fused_mla(cfg)
    fused_config.inner_attention = dense_causal_bf16_sdpa(cfg.inner_attention)
    return fused_config
