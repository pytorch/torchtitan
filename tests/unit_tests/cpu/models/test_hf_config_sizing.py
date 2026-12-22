# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models import deepseek_v3, qwen3_5


def _wrap(text: dict):
    ns = SimpleNamespace(**text)
    return SimpleNamespace(get_text_config=lambda: ns)


def _qwen3_5_397b_hf(**overrides):
    cfg = dict(
        hidden_size=4096,
        vocab_size=248320,
        num_hidden_layers=4,
        head_dim=256,
        num_attention_heads=32,
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        full_attention_interval=4,
        max_position_embeddings=262144,
        moe_intermediate_size=1024,
        num_experts=128,
        num_experts_per_tok=10,
        shared_expert_intermediate_size=1024,
        rope_parameters={
            "mrope_section": [11, 11, 10],
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
        },
    )
    cfg.update(overrides)
    return _wrap(cfg)


def _deepseek_v3_kwargs(**overrides):
    cfg = dict(
        hidden_size=7168,
        vocab_size=129280,
        num_hidden_layers=4,
        first_k_dense_replace=3,
        num_attention_heads=128,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        intermediate_size=18432,
        moe_intermediate_size=2048,
        n_routed_experts=256,
        n_shared_experts=1,
        num_experts_per_tok=8,
        scoring_func="sigmoid",
        n_group=8,
        topk_group=4,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        rms_norm_eps=1e-6,
        max_position_embeddings=163840,
        rope_theta=10000,
        rope_scaling={"type": "yarn", "factor": 40.0, "mscale": 1.0},
    )
    cfg.update(overrides)
    return cfg


def test_qwen3_5_builds_from_hf_config_without_flavor_match() -> None:
    parallelism = ParallelismConfig(expert_parallel_degree=4)
    model = qwen3_5.build_model_config(
        "from-hf",
        parallelism=parallelism,
        seq_len=8192,
        attn_backend="flex",
        hf_config=_qwen3_5_397b_hf(),
    )
    assert len(model.layers) == 4
    assert model.vision_encoder is None
    assert len({type(layer.attention) for layer in model.layers[:3]}) == 1
    assert type(model.layers[3].attention) is not type(model.layers[0].attention)
    moe = model.layers[3].feed_forward
    assert (
        moe.num_experts
        == moe.router.num_experts
        == moe.router.aux_loss.num_experts
        == moe.router.gate.out_features
        == moe.routed_experts.w13.group_size
        == moe.routed_experts.w2.group_size
        == moe.routed_experts.token_dispatcher.num_experts
        == 128
    )


def test_qwen3_5_preserves_vision_encoder_from_hf_config() -> None:
    text = _qwen3_5_397b_hf().get_text_config()
    vision = SimpleNamespace(
        hidden_size=1152,
        intermediate_size=4304,
        depth=27,
        num_heads=16,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=text.hidden_size,
        num_position_embeddings=2304,
    )
    hf = SimpleNamespace(vision_config=vision, get_text_config=lambda: text)
    model = qwen3_5.build_model_config(
        "from-hf",
        parallelism=ParallelismConfig(expert_parallel_degree=4),
        seq_len=8192,
        attn_backend="flex",
        hf_config=hf,
    )
    assert model.vision_encoder is not None
    assert model.vision_encoder.dim == 1152
    assert model.vision_encoder.num_layers == 27
    assert model.vision_encoder.num_heads == 16
    assert model.vision_encoder.num_position_embeddings == 2304


def test_deepseek_v3_builds_from_hf_config_without_flavor_match() -> None:
    parallelism = ParallelismConfig(expert_parallel_degree=4)
    model = deepseek_v3.build_model_config(
        "from-hf",
        parallelism=parallelism,
        seq_len=8192,
        attn_backend="flex",
        hf_config=_wrap(_deepseek_v3_kwargs()),
    )
    assert len(model.layers) == 4
    assert len({type(layer.feed_forward) for layer in model.layers[:3]}) == 1
    assert type(model.layers[3].feed_forward) is not type(model.layers[0].feed_forward)
    assert model.layers[3].feed_forward.num_experts == 256
    assert model.layers[0].attention.rope.theta == 10000.0
    assert model.layers[0].attention.rope.scaling.factor == 40.0


def test_deepseek_v3_reads_normalized_rope_parameters() -> None:
    transformers = pytest.importorskip("transformers")
    DeepseekV3Config = transformers.models.deepseek_v3.configuration_deepseek_v3.DeepseekV3Config

    hf = DeepseekV3Config(**_deepseek_v3_kwargs())
    assert not hasattr(hf, "rope_theta")
    model = deepseek_v3.build_model_config(
        "from-hf",
        parallelism=ParallelismConfig(expert_parallel_degree=4),
        seq_len=8192,
        attn_backend="flex",
        hf_config=hf,
    )
    assert len(model.layers) == 4
    assert model.layers[0].attention.rope.theta == 10000.0
    assert model.layers[0].attention.rope.scaling.factor == 40.0


def test_deepseek_v3_matches_671b_flavor() -> None:
    parallelism = ParallelismConfig(expert_parallel_degree=4)
    flavor = deepseek_v3.build_model_config(
        "671B", parallelism=parallelism, seq_len=8192, attn_backend="flex"
    )
    from_hf = deepseek_v3.build_model_config(
        "from-hf",
        parallelism=parallelism,
        seq_len=8192,
        attn_backend="flex",
        hf_config=_wrap(_deepseek_v3_kwargs(num_hidden_layers=61)),
    )
    assert len(from_hf.layers) == len(flavor.layers) == 61
    assert from_hf.layers[-1].feed_forward.num_experts == 256
    assert from_hf.dim == flavor.dim
    assert from_hf.vocab_size == flavor.vocab_size


@pytest.mark.parametrize("n_layers", [0, -1, True])
def test_reject_invalid_num_hidden_layers(n_layers) -> None:
    with pytest.raises(ValueError, match="Invalid num_hidden_layers"):
        deepseek_v3.build_model_config(
            "from-hf",
            parallelism=ParallelismConfig(expert_parallel_degree=4),
            seq_len=8192,
            attn_backend="flex",
            hf_config=_wrap(_deepseek_v3_kwargs(num_hidden_layers=n_layers)),
        )


@pytest.mark.parametrize("num_experts", [0, 8, 10, True])
def test_reject_invalid_qwen_num_experts(num_experts) -> None:
    with pytest.raises(ValueError, match="Invalid num_experts"):
        qwen3_5.build_model_config(
            "from-hf",
            parallelism=ParallelismConfig(expert_parallel_degree=4),
            seq_len=8192,
            attn_backend="flex",
            hf_config=_qwen3_5_397b_hf(num_experts=num_experts),
        )


def test_reject_ep_indivisible_experts() -> None:
    with pytest.raises(ValueError, match="expert_parallel_degree"):
        qwen3_5.build_model_config(
            "from-hf",
            parallelism=ParallelismConfig(expert_parallel_degree=4),
            seq_len=8192,
            attn_backend="flex",
            hf_config=_qwen3_5_397b_hf(num_experts=130),
        )


def test_reject_deepseek_group_incompatible_experts() -> None:
    with pytest.raises(ValueError, match="num_expert_groups"):
        deepseek_v3.build_model_config(
            "from-hf",
            parallelism=ParallelismConfig(expert_parallel_degree=4),
            seq_len=8192,
            attn_backend="flex",
            hf_config=_wrap(_deepseek_v3_kwargs(n_routed_experts=12)),
        )


def test_reject_deepseek_insufficient_limited_groups() -> None:
    with pytest.raises(ValueError, match="top_k"):
        deepseek_v3.build_model_config(
            "from-hf",
            parallelism=ParallelismConfig(expert_parallel_degree=4),
            seq_len=8192,
            attn_backend="flex",
            hf_config=_wrap(_deepseek_v3_kwargs(n_routed_experts=16, n_group=8, topk_group=2)),
        )
