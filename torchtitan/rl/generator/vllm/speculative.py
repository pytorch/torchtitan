# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Speculative decoding drafters for the vLLM generator.

A drafter proposes ``num_speculative_tokens`` tokens per decode step, and the target
verifies them in one forward with rejection sampling, so the output follows the
target's distribution and the logprobs are the target's. ``VLLMEngine.Config.drafter``
selects the drafter by its config type.
"""

from dataclasses import dataclass
from typing import Any

from torchtitan.config import Configurable
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.mtp import MTPDecoder
from torchtitan.models.qwen3_5.model import Qwen35MTPBlock
from torchtitan.rl.generator.vllm.registry import TORCHTITAN_MTP_METHOD


class Drafter(Configurable):
    """Drafts tokens that the target verifies. Subclasses name the draft model."""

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
    class Config(Drafter.Config):
        pass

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
