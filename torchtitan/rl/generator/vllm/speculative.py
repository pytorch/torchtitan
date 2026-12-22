# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Speculative decoding drafters for the vLLM generator.

A drafter proposes a few tokens per decode step, and the target verifies them in one
forward with rejection sampling, so the output follows the target's distribution and
the logprobs are the target's. ``VLLMEngine.Config.drafter`` selects the drafter by its
config type.
"""

import json
import os
from dataclasses import dataclass
from typing import Any

from torchtitan.config import Configurable
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.mtp import MTPDecoder
from torchtitan.models.muse_glimmer.model import EmbeddingWithNorm
from torchtitan.models.qwen3_5.model import Qwen35MTPBlock
from torchtitan.rl.generator.vllm.registry import (
    DFLASH2_DRAFT_ARCHITECTURE,
    TORCHTITAN_MTP_METHOD,
)


class Drafter(Configurable):
    """Drafts tokens that the target verifies. Subclasses name the draft model."""

    def validate_model(self, model: Decoder.Config) -> None:
        """Raise ``ValueError`` if ``model`` can't be this drafter's target."""
        raise NotImplementedError

    def vllm_speculative_config(self) -> dict[str, Any]:
        """vLLM's ``speculative_config`` engine argument."""
        raise NotImplementedError


class MTPDrafter(Drafter):
    """Drafts with the generator model's own MTP layers, which it must have (Qwen3.5:
    ``build_rl_model_configs(..., num_generator_mtp_layers=1)``).

    The drafter runs the target's embedding and ``lm_head``, so it sees their weight
    updates. The MTP layers are frozen at the checkpoint's weights (the generator's
    checkpointer loads them), so acceptance can fall as the policy drifts.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        num_speculative_tokens: int
        """Tokens drafted per decode step. Example: 3 emits 1 to 4 tokens per step."""

        def __post_init__(self) -> None:
            if self.num_speculative_tokens < 1:
                raise ValueError(
                    "num_speculative_tokens must be >= 1, got "
                    f"{self.num_speculative_tokens}"
                )

    def __init__(self, config: Config) -> None:
        self.config = config

    def validate_model(self, model: Decoder.Config) -> None:
        mtp_layers = model.mtp_layers if isinstance(model, MTPDecoder.Config) else []
        if not mtp_layers:
            raise ValueError(
                "MTPDrafter drafts with the generator model's MTP layers, and the model "
                "has none"
            )
        if not all(isinstance(layer, Qwen35MTPBlock.Config) for layer in mtp_layers):
            raise ValueError(
                "MTPDrafter drafts with Qwen3.5 MTP layers (VLLMMTPDraftModel); got "
                f"{sorted({type(layer).__qualname__ for layer in mtp_layers})}"
            )

    def vllm_speculative_config(self) -> dict[str, Any]:
        return {
            "method": TORCHTITAN_MTP_METHOD,
            "num_speculative_tokens": self.config.num_speculative_tokens,
        }


class DFlash2Drafter(Drafter):
    """Drafts with a DFlash 2 checkpoint (``DFlash2DraftModel``, e.g.
    ``meta-models/Muse-Glimmer-1.5-30B-assistant``) for a Muse Glimmer target.

    vLLM's DFlash 2 speculator runs TorchTitan's ``DFlash2Draft``
    (``torchtitan/models/muse_glimmer1_5/dflash.py``) on the target's token embedding,
    LM head and hidden states, so the draft sees their weight updates. Its own layers
    are frozen at the checkpoint's weights, so acceptance can fall as the policy
    drifts. Each step fills one block of the checkpoint's ``dflash_config.block_size``
    slots: the last accepted token, then ``block_size - 1`` drafted tokens.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        hf_assets_path: str
        """Local directory of the HF draft checkpoint."""

    def __init__(self, config: Config) -> None:
        self.config = config
        with open(os.path.join(config.hf_assets_path, "config.json")) as f:
            self._hf_config = json.load(f)

    def validate_model(self, model: Decoder.Config) -> None:
        if not isinstance(model.tok_embeddings, EmbeddingWithNorm.Config):
            raise ValueError(
                "DFlash2Drafter drafts for Muse Glimmer targets, got token embedding "
                f"{type(model.tok_embeddings).__qualname__}"
            )
        path = self.config.hf_assets_path
        hf_config = self._hf_config
        if hf_config.get("architectures") != [DFLASH2_DRAFT_ARCHITECTURE]:
            raise ValueError(
                f"{path} is not a {DFLASH2_DRAFT_ARCHITECTURE} checkpoint, got "
                f"architectures {hf_config.get('architectures')}"
            )
        # TODO: support drafts that ship a trained mask embedding, as vLLM's
        # qwen3_dflash does.
        if os.path.exists(os.path.join(path, "mask_embedding.pt")):
            raise ValueError(f"{path}: drafts with a mask_embedding.pt are unsupported")
        num_target_layers = hf_config.get("num_target_layers")
        if num_target_layers != len(model.layers):
            raise ValueError(
                f"{path} reads a target with num_target_layers={num_target_layers}, "
                f"got {len(model.layers)} layers"
            )
        if "block_size" not in hf_config.get("dflash_config", {}):
            raise ValueError(f"{path} has no dflash_config.block_size")

    def vllm_speculative_config(self) -> dict[str, Any]:
        return {
            "method": "dflash",
            "model": self.config.hf_assets_path,
            "num_speculative_tokens": self._hf_config["dflash_config"]["block_size"]
            - 1,
            "attention_backend": "CUSTOM",
        }
