# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.models.kimi_k3 import build_model_config


def test_lora_allows_training_residual_weights_directly():
    config = build_model_config(
        "debugmodel", seq_len=128, parallelism=ParallelismConfig()
    )
    config = LoRATransform(trainable_modules=["output_res_proj"]).transform(config)
    layer = config.layers[1]
    for projection in (layer.attention_res_proj, layer.ffn_res_proj):
        assert not any(p.requires_grad for p in projection.build().parameters())
    assert config.output_res_proj.build().weight.requires_grad
