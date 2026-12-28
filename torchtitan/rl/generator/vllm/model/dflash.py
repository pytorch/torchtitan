# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""vLLM's DFlash 2 draft model for a TorchTitan target.

vLLM owns the draft model and the speculation loop. A DFlash draft has no token
embedding or LM head of its own; it uses the target's, which vLLM finds by module names
a TorchTitan target doesn't have. ``register_to_vllm`` registers the draft below in
place of vLLM's, under the same architecture name.
"""

import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator


# TODO: drop this module once vLLM's ``load_dflash_model`` gets the target's embedding
# and LM head through a model interface instead of by attribute name.
class TorchTitanDFlash2Speculator(DFlash2Speculator):
    """vLLM's DFlash 2 speculator; after loading, the draft takes the target's modules."""

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        draft = super().load_draft_model(target_model, target_attn_layer_names)
        draft.share_target_modules(target_model)
        return draft


class TorchTitanDFlash2SpeculatorConfig(DFlash2SpeculatorConfig):
    speculator_class = (
        "torchtitan.rl.generator.vllm.model.dflash.TorchTitanDFlash2Speculator"
    )


class TorchTitanDFlash2Draft(DFlash2Qwen3ForCausalLM):
    """vLLM's DFlash 2 draft on a TorchTitan Muse Glimmer target's token embedding and LM
    head, so it follows their weight updates."""

    speculator_config_class = TorchTitanDFlash2SpeculatorConfig
    # Keeps vLLM from looking for the target's modules; share_target_modules sets them.
    has_own_embed_tokens = True
    has_own_lm_head = True

    def share_target_modules(self, target: nn.Module) -> None:
        """Use the target's token embedding, before its norm, and its LM head, as vLLM
        does for its own Muse Glimmer model."""
        self.model.embed_tokens = target.model.tok_embeddings.embedding
        self.lm_head = target.model.lm_head

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-k candidate ids from the target's head and their fp32 logits.

        Uses the head's weight only: the target's output multiplier and soft cap don't
        apply to the draft's logits (vLLM scales them by the draft config's own, which
        the released draft doesn't set)."""
        logits = F.linear(hidden_states, self.lm_head.weight)
        values, ids = logits.topk(self.model.candidate_selector.top_k, dim=-1)
        return ids, values.float()
