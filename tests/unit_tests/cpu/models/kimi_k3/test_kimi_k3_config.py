# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys
from typing import cast

from torchtitan.config import apply_overrides, OverrideConfig
from torchtitan.models.kimi_k3.model import KimiK3Model
from torchtitan_recipes.overrides.kimi_attention_residual import TritonAttentionResidual
from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel


_TRITON_ATTENTION_RESIDUAL = (
    "torchtitan_recipes.overrides.kimi_attention_residual.triton_attention_residual"
)


def test_kimi_k3_enables_attention_residual_local_compile() -> None:
    config = kimi_k3_debugmodel()
    model_config = cast(KimiK3Model.Config, config.model)

    assert model_config.local_compile.regions == [
        "loss",
        "gated_rmsnorm",
        "fused_binary_activation",
        "fp32_to_bf16_split",
        "moe_router_topk",
        "attention_residual",
        "attn_output_gate",
        "mla_kv",
        "score_scale",
        "indexer_teacher",
        "sparse_indexer_scores",
        "indexer_loss",
    ]


def test_kimi_k3_registers_its_default_local_compile_regions() -> None:
    """Importing Kimi K3 registers every region its default config enables."""
    # A fresh interpreter catches a region that only happens to be registered by another test.
    script = (
        "from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel\n"
        "kimi_k3_debugmodel().model.local_compile.apply()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_triton_attention_residual_override_replaces_all_configs() -> None:
    config = kimi_k3_debugmodel()
    model_config = cast(KimiK3Model.Config, config.model)

    replacements = apply_overrides(
        OverrideConfig(imports=[_TRITON_ATTENTION_RESIDUAL]),
        config,
    )

    assert len(replacements) == len(model_config.layers) + 1
    assert isinstance(
        model_config.attention_residual,
        TritonAttentionResidual.Config,
    )
    assert all(
        isinstance(
            layer_config.attention_residual,
            TritonAttentionResidual.Config,
        )
        for layer_config in model_config.layers
    )
