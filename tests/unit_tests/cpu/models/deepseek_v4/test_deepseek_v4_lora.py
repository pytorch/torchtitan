# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.models.deepseek_v4 import build_model_config


def test_lora_freezes_attention_sink():
    config = build_model_config(
        "debugmodel", seq_len=128, parallelism=ParallelismConfig()
    )
    attention = LoRATransform().transform(config.layers[0].attention).build()
    assert not any(p.requires_grad for p in attention.attn_sink.parameters())


def test_lora_can_train_only_attention_sink():
    config = build_model_config(
        "debugmodel", seq_len=128, parallelism=ParallelismConfig()
    )
    transform = LoRATransform(target_modules=[], trainable_modules=["attn_sink"])
    attention = transform.transform(config.layers[0].attention).build()
    assert [k for k, p in attention.named_parameters() if p.requires_grad] == [
        "attn_sink.weight"
    ]
