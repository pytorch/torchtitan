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
from torchtitan.models.qwen3_8_flash_next.flavors import (
    Scale,
    build_model_config as _build_flash_next_model_config,
    build_scaled_model_config,
)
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

# Qwen4-35B-A3B: 40 layers, 256 experts top-8, width 2048, a 10M-base PLE
# table padded to 512 rows and a 1,048,576-token positional limit.
QWEN4_35B_A3B = Scale(
    dim=2048,
    num_layers=40,
    num_experts=256,
    top_k=8,
    moe_hidden=512,
    ple_vocab_base=10_000_000,
    ple_table_divisible_by=512,
    qsa_heads=16,
    n_key_heads=16,
    n_value_heads=32,
    hc_rank=256,
)

_MAX_CONTEXT = 1_048_576


def _config(*, flavor, multimodal, seq_len, parallelism, indexer_loss=None):
    if flavor == "debug":
        return _build_flash_next_model_config(
            "debugmodel_mm" if multimodal else "debugmodel",
            seq_len=seq_len,
            parallelism=parallelism,
            indexer_loss=indexer_loss,
        )
    return build_scaled_model_config(
        scale=QWEN4_35B_A3B,
        multimodal=multimodal,
        seq_len=seq_len,
        parallelism=parallelism,
        indexer_loss=indexer_loss,
    )


MODEL_FLAVORS = {
    "debugmodel": (partial(_config, flavor="debug", multimodal=False), 4096),
    "debugmodel_mm": (partial(_config, flavor="debug", multimodal=True), 4096),
    "35B-A3B": (partial(_config, flavor="qwen4", multimodal=True), _MAX_CONTEXT),
    "35B-A3B-text": (partial(_config, flavor="qwen4", multimodal=False), _MAX_CONTEXT),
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
    return factory(
        seq_len=context, parallelism=parallelism, indexer_loss=indexer_loss
    )
