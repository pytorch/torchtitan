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
from torchtitan.models.muse_glimmer.model import MuseGlimmerModel
from torchtitan.models.qwen3_5.model import Qwen35MTPBlock
from torchtitan.rl.generator.vllm.registry import (
    DFLASH2_DRAFT_ARCHITECTURE,
    TORCHTITAN_MTP_METHOD,
)


class Drafter(Configurable):
    """Drafts tokens that the target verifies. Subclasses name the draft model."""

    @property
    def draft_hf_assets_path(self) -> str | None:
        """The HF checkpoint vLLM loads the draft model from; ``None`` if the draft is
        part of the target."""
        return None

    def validate(
        self, model: Decoder.Config, *, max_num_seqs: int, max_num_batched_tokens: int
    ) -> None:
        """Raise ``ValueError`` if this drafter can't draft for ``model`` in an engine
        with these limits."""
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

    def validate(
        self, model: Decoder.Config, *, max_num_seqs: int, max_num_batched_tokens: int
    ) -> None:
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

    vLLM runs its own draft model on the target's token embedding, LM head and hidden
    states (``model/dflash.py``), so the draft sees their weight updates. Its own layers
    are frozen at the checkpoint's weights, so acceptance can fall as the policy
    drifts. Each step fills one block of ``block_size`` slots: the last accepted token,
    then ``block_size - 1`` drafted tokens. The target verifies the whole block.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        hf_assets_path: str
        """Local directory of the HF draft checkpoint."""

        block_size: int | None = None
        """Slots per draft block, from 2 to the checkpoint's ``dflash_config.block_size``
        (``None`` uses that value). Shorten it for generators that decode many sequences
        at once, where verifying drafts that get rejected slows every step. Example: 8
        emits 1 to 8 tokens per step."""

        def __post_init__(self) -> None:
            if self.block_size is not None and self.block_size < 2:
                raise ValueError(f"block_size must be >= 2, got {self.block_size}")

    def __init__(self, config: Config) -> None:
        self.config = config
        with open(os.path.join(config.hf_assets_path, "config.json")) as f:
            hf_config = json.load(f)
        dflash_config = hf_config.get("dflash_config", {})
        if hf_config.get("architectures") != [DFLASH2_DRAFT_ARCHITECTURE]:
            raise ValueError(
                f"{config.hf_assets_path} is not a {DFLASH2_DRAFT_ARCHITECTURE} "
                f"checkpoint, got architectures {hf_config.get('architectures')}"
            )
        if scaled := {"output_multiplier", "final_logit_softcapping"} & set(
            dflash_config
        ):
            raise ValueError(
                f"{config.hf_assets_path}: drafts that scale their logits are "
                f"unsupported, got {sorted(scaled)}"
            )
        self._num_target_layers = hf_config["num_target_layers"]
        self._vocab_size = hf_config["vocab_size"]
        trained_block_size = dflash_config["block_size"]
        self._block_size = config.block_size or trained_block_size
        if self._block_size > trained_block_size:
            raise ValueError(
                f"block_size must be at most {trained_block_size}, the block size of "
                f"{config.hf_assets_path}, got {config.block_size}"
            )

    @property
    def draft_hf_assets_path(self) -> str | None:
        return self.config.hf_assets_path

    def validate(
        self, model: Decoder.Config, *, max_num_seqs: int, max_num_batched_tokens: int
    ) -> None:
        """The target must be the Muse Glimmer the draft reads, and one step must hold a
        block for every sequence.

        vLLM means to run a smaller budget with fewer active sequences
        (``max_num_active_seqs``), but crashes at startup with FULL CUDA graphs: its last
        warmup batch replays the mixed graph captured for ``max_num_seqs`` requests and
        passes all of them to the draft, whose buffers hold ``max_num_batched_tokens``.
        TODO: drop the budget check once vLLM's warmup batch respects
        ``max_num_active_seqs``.
        """
        if not isinstance(model, MuseGlimmerModel.Config):
            raise ValueError(
                "DFlash2Drafter drafts for Muse Glimmer targets, got "
                f"{type(model).__qualname__}"
            )
        if len(model.layers) != self._num_target_layers:
            raise ValueError(
                f"{self.config.hf_assets_path} reads a target with "
                f"{self._num_target_layers} layers, got {len(model.layers)}"
            )
        if model.vocab_size != self._vocab_size:
            raise ValueError(
                f"{self.config.hf_assets_path} drafts from a vocabulary of "
                f"{self._vocab_size} tokens, got a target with {model.vocab_size}"
            )
        num_tokens = max_num_seqs * self._block_size
        if num_tokens > max_num_batched_tokens:
            raise ValueError(
                f"Drafting blocks of {self._block_size} for max_num_seqs={max_num_seqs} "
                f"needs generator.max_num_batched_tokens >= {num_tokens}, got "
                f"{max_num_batched_tokens}. Raise it, or lower generator.max_num_seqs or "
                "the drafter's block_size"
            )

    def vllm_speculative_config(self) -> dict[str, Any]:
        """The draft would otherwise take the target's attention backend
        (``TorchTitanVarlenInnerAttentionImpl``), which is causal only; the draft attends
        to its whole block. ``FLASH_ATTN`` is vLLM's own and works in FULL CUDA graphs."""
        return {
            "method": "dflash",
            "model": self.config.hf_assets_path,
            "num_speculative_tokens": self._block_size - 1,
            "attention_backend": "FLASH_ATTN",
        }
