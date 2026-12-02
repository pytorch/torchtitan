# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest


def hf_config():
    """Independent Transformers configurations for the native Small debug oracle."""
    pytest.importorskip("transformers.models.inkling2")
    from transformers import AutoConfig

    return AutoConfig.for_model(
        "inkling2_text",
        hidden_size=64,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=4,
        rel_extent=8,
        d_rel=4,
        n_layers_per_attn_res_block=1,
        num_hidden_layers=2,
        layer_types=["hybrid_sliding", "hybrid"],
        vocab_size=2020,
        unpadded_vocab_size=2020,
        eos_token_id=2003,
    )
