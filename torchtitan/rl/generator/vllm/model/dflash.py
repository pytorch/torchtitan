# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan's DFlash 2 draft as the model behind vLLM's DFlash 2 speculator.

vLLM owns the speculation loop: it schedules the [anchor, mask...] query blocks,
allocates and pages the draft's KV cache, verifies the drafted tokens and runs the
candidate walk. The draft forward is TorchTitan's ``DFlash2Draft``, and its attention
runs TorchTitan's paged varlen backend (PyTorch FlashAttention, non-causal over the
block), not vLLM's kernels.

vLLM selects its DFlash 2 speculator by the architecture name ``DFlash2DraftModel``,
so ``register_to_vllm`` registers ``VLLMDFlash2Draft`` under that name, in place of
vLLM's own ``qwen3_dflash2`` model, when the engine drafts with a checkpoint
(``DFlash2Drafter``).

Shape suffixes:
  T  context tokens (the target's new tokens)
  Q  draft query tokens
  D  hidden dim
  V  vocab
  P  top-k candidates per query token
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from torchtitan.models.muse_glimmer1_5.dflash import (
    dflash2_draft_config_from_hf,
    dflash2_state_dict_from_hf,
)
from torchtitan.rl.generator.vllm.attention.attention import VLLMInnerAttention


# TODO: drop once vLLM's ``load_dflash_model`` gets the target's embedding and LM head
# through a model interface instead of by attribute name.
class TorchTitanDFlash2Speculator(DFlash2Speculator):
    """vLLM's DFlash 2 speculator; after loading, the TorchTitan draft takes the
    target's token embedding and LM head (``VLLMDFlash2Draft.share_target_modules``):
    vLLM looks them up by its own module names, which TorchTitan's wrapper doesn't
    have."""

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        model.share_target_modules(target_model)
        return model


class TorchTitanDFlash2SpeculatorConfig(DFlash2SpeculatorConfig):
    speculator_class = (
        "torchtitan.rl.generator.vllm.model.dflash.TorchTitanDFlash2Speculator"
    )


class VLLMDFlash2Draft(nn.Module):
    """The interface vLLM's ``DFlash2Speculator`` drives, over ``DFlash2Draft``.

    ``self.model`` is the TorchTitan draft; the speculator reads
    ``self.model.candidate_selector``. ``share_target_modules`` attaches the
    TorchTitan target's token embedding as ``embed_tokens`` and its LM head as
    ``lm_head``; the draft serves only TorchTitan Muse Glimmer targets
    (``DFlash2Drafter`` checks the target and the checkpoint).
    """

    speculator_config_class = TorchTitanDFlash2SpeculatorConfig

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__()
        del prefix
        hf_config = vllm_config.speculative_config.draft_model_config.hf_config

        def inner_attention(window: int | None) -> VLLMInnerAttention.Config:
            return VLLMInnerAttention.Config(
                hidden_size=hf_config.hidden_size,
                num_heads=hf_config.num_attention_heads,
                num_kv_heads=hf_config.num_key_value_heads,
                head_dim=hf_config.head_dim,
                sliding_window_size=window,
            )

        self.model = dflash2_draft_config_from_hf(
            hf_config,
            inner_attention=inner_attention,
            max_context_length=vllm_config.model_config.max_model_len,
        ).build()
        self.vocab_size = hf_config.vocab_size

    def share_target_modules(self, target: nn.Module) -> None:
        """Use a TorchTitan Muse Glimmer target's token embedding, before its norm, and
        its LM head, as vLLM does for its own Muse Glimmer model."""
        self.embed_tokens = target.model.tok_embeddings.embedding
        self.lm_head = target.model.lm_head

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The target's token embeddings; mask slots embed ``mask_token_id``."""
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.model(inputs_embeds, positions)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``fc`` over the concatenated target hidden states."""
        return self.model.fc(hidden_states.to(self.model.fc.weight.dtype))

    def precompute_and_store_context_kv(
        self,
        context_TD: torch.Tensor,
        context_positions_T: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Write each layer's context K/V for the target's new tokens into its cache.

        ``context_slot_mapping`` is ``None`` in vLLM's dummy runs: compute, write
        nothing. A list holds one slot mapping per layer.
        """
        kv_per_layer = self.model.context_kv(context_TD, context_positions_T)
        if context_slot_mapping is None:
            return
        for i, (layer, (key, value)) in enumerate(
            zip(self.model.layers, kv_per_layer, strict=True)
        ):
            slot_mapping = (
                context_slot_mapping[i]
                if isinstance(context_slot_mapping, list)
                else context_slot_mapping
            )
            if slot_mapping is None:
                continue
            attn = layer.attention.inner_attention.vllm_attn
            attn.impl.do_kv_cache_update(attn, key, value, attn.kv_cache, slot_mapping)

    def compute_candidates(
        self, hidden_QD: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-k candidate ids from the target's head and their fp32 logits."""
        # vLLM pads the head's vocab; the padding rows are not tokens.
        logits_QV = F.linear(hidden_QD, self.lm_head.weight[: self.vocab_size])
        values_QP, ids_QP = logits_QV.topk(self.model.candidate_selector.top_k, dim=-1)
        return ids_QP, values_QP.float()

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [
            layer.attention.inner_attention.vllm_attn.layer_name
            for layer in self.model.layers
        ]

    def get_draft_attn_causal(self) -> list[bool]:
        return [False] * len(self.model.layers)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with torch.no_grad():
            self.model.load_state_dict(
                dflash2_state_dict_from_hf(dict(weights)), strict=True
            )
        return {name for name, _ in self.named_parameters()}
