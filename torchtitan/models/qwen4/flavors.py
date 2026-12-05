# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen4-MoE flavors.

Qwen4-MoE (Hugging Face ``model_type`` ``qwen4_moe``) keeps the
Qwen3.8-Flash-Next decoder and changes only its geometry, so this package
holds flavors and documentation while the modules stay in
``torchtitan/models/qwen3_8_flash_next/``.
"""

from functools import partial

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.qwen3_8 import (
    QWEN3_8_SPECIAL_TOKENS,
    QWEN3_8_VISION_PROCESSOR_KWARGS,
)
from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexerLoss
from torchtitan.models.qwen3_8_flash_next.flavors import _config, validate_parallelism
from torchtitan.models.qwen3_8_flash_next.model import Qwen38FlashNextModel

__all__ = [
    "MODEL_FLAVORS",
    "QWEN4_SPECIAL_TOKENS",
    "QWEN4_VISION_PROCESSOR_KWARGS",
    "build_model_config",
]

# Qwen4-MoE reuses the Qwen3.8 tokenizer and vision preprocessing.
QWEN4_SPECIAL_TOKENS = dict(QWEN3_8_SPECIAL_TOKENS)
QWEN4_VISION_PROCESSOR_KWARGS = dict(QWEN3_8_VISION_PROCESSOR_KWARGS)

_MAX_CONTEXT = 1_048_576


def _35b_a3b(*, multimodal, seq_len, parallelism, indexer_loss):
    return _config(
        dim=2048,
        num_layers=40,
        num_experts=256,
        top_k=8,
        moe_hidden_dim=512,
        hc_rank=256,
        num_qsa_heads=16,
        n_key_heads=16,
        n_value_heads=32,
        head_dim=256,
        rotary_dim=64,
        index_head_dim=128,
        vocab_size=248320,
        eos_token_id=248044,
        mrope_section=[11, 11, 10],
        heads_per_ngram=8,
        split_parts=128,
        ple_vocab_base=10_000_000,
        ple_table_divisible_by=512,
        qsa_token_budget=2048,
        vision_dim=1152,
        vision_ffn_dim=4304,
        vision_layers=27,
        vision_heads=16,
        vision_position_embeddings=2304,
        multimodal=multimodal,
        seq_len=seq_len,
        parallelism=parallelism,
        indexer_loss=indexer_loss,
    )


MODEL_FLAVORS = {
    "35B-A3B": (partial(_35b_a3b, multimodal=False), _MAX_CONTEXT),
    "35B-A3B_mm": (partial(_35b_a3b, multimodal=True), _MAX_CONTEXT),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    indexer_loss: QSAIndexerLoss.Config | None = None,
) -> Qwen38FlashNextModel.Config:
    """Build a Qwen4-MoE config; flavors select the geometry and vision tower."""
    factory, max_context = MODEL_FLAVORS[flavor]
    context = max_context if seq_len is None else seq_len
    if not 0 < context <= max_context:
        raise ValueError(f"seq_len must be between 1 and {max_context} for {flavor}")
    config = factory(
        seq_len=context, parallelism=parallelism, indexer_loss=indexer_loss
    )
    validate_parallelism(config, parallelism)
    return config
