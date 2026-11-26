# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast

from torchtitan.models.kimi_k3.attention_residual import TritonAttentionResidual
from torchtitan.models.kimi_k3.model import KimiK3Model
from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel


def test_kimi_k3_attention_residual_defaults() -> None:
    """The fused kernel is the default everywhere; the reference stays compiled."""
    config = kimi_k3_debugmodel()
    model_config = cast(KimiK3Model.Config, config.model)

    assert model_config.local_compile.regions == [
        "loss",
        "gated_rmsnorm",
        "fused_binary_activation",
        "fp32_to_bf16_split",
        "attention_residual",
        "mla_kv",
    ]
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
