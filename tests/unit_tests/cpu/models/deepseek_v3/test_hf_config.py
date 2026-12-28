# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models import deepseek_v3


def _wrap(text: dict):
    ns = SimpleNamespace(**text)
    return SimpleNamespace(get_text_config=lambda: ns)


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
        rope_scaling={
            "type": "yarn",
            "factor": 40.0,
            "mscale": 1.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
    )
    cfg.update(overrides)
    return cfg


def test_deepseek_v3_builds_from_hf_config_without_flavor_match() -> None:
    parallelism = ParallelismConfig(expert_parallel_degree=4)
    model = deepseek_v3.build_model_config(
        "from-hf",
        parallelism=parallelism,
        seq_len=8192,
        attn_backend="flex",
        hf_config=_wrap(
            _deepseek_v3_kwargs(
                rms_norm_eps=1e-5,
                rope_scaling={
                    "rope_type": "yarn",
                    "factor": 40.0,
                    "mscale": 1.0,
                    "original_max_position_embeddings": 8192,
                    "beta_fast": 64.0,
                    "beta_slow": 2.0,
                },
            )
        ),
    )
    assert len(model.layers) == 4
    assert len({type(layer.feed_forward) for layer in model.layers[:3]}) == 1
    assert type(model.layers[3].feed_forward) is not type(model.layers[0].feed_forward)
    assert model.layers[3].feed_forward.num_experts == 256
    assert model.norm.eps == 1e-5
    assert model.layers[0].attention_norm.eps == 1e-5
    assert model.layers[0].ffn_norm.eps == 1e-5
    scaling = model.layers[0].attention.rope.scaling
    assert scaling.factor == 40.0
    assert scaling.original_seq_len == 8192
    assert scaling.beta_fast == 64.0
    assert scaling.beta_slow == 2.0


def test_deepseek_v3_reads_normalized_rope_parameters() -> None:
    transformers = pytest.importorskip("transformers")
    ds_cfg_cls = (
        transformers.models.deepseek_v3.configuration_deepseek_v3.DeepseekV3Config
    )

    hf = ds_cfg_cls(**_deepseek_v3_kwargs())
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
    assert from_hf.dim == flavor.dim
    assert from_hf.vocab_size == flavor.vocab_size
    assert from_hf.norm.eps == flavor.norm.eps
    assert from_hf.layers[0].attention_norm.eps == flavor.layers[0].attention_norm.eps
    assert from_hf.layers[0].ffn_norm.eps == flavor.layers[0].ffn_norm.eps
    assert (
        from_hf.layers[0].attention.rope.theta == flavor.layers[0].attention.rope.theta
    )
    assert (
        from_hf.layers[0].attention.rope.scaling
        == flavor.layers[0].attention.rope.scaling
    )
    hf_moe = from_hf.layers[-1].feed_forward
    fl_moe = flavor.layers[-1].feed_forward
    assert hf_moe.num_experts == fl_moe.num_experts == 256
    assert type(hf_moe.router.score_func) is type(fl_moe.router.score_func)
    assert hf_moe.router.route_scale == fl_moe.router.route_scale
    assert hf_moe.router.route_norm == fl_moe.router.route_norm
    assert hf_moe.router.num_expert_groups == fl_moe.router.num_expert_groups
    assert hf_moe.router.num_limited_groups == fl_moe.router.num_limited_groups
    assert hf_moe.router.top_k == fl_moe.router.top_k


def test_reject_unsupported_deepseek_rope_type() -> None:
    with pytest.raises(ValueError, match="Unsupported rope_type"):
        deepseek_v3.build_model_config(
            "from-hf",
            parallelism=ParallelismConfig(expert_parallel_degree=4),
            seq_len=8192,
            attn_backend="flex",
            hf_config=_wrap(
                _deepseek_v3_kwargs(rope_scaling={"type": "linear", "factor": 2.0})
            ),
        )


def test_reject_missing_deepseek_router_key() -> None:
    cfg = _deepseek_v3_kwargs()
    del cfg["scoring_func"]
    with pytest.raises(AttributeError, match="scoring_func"):
        deepseek_v3.build_model_config(
            "from-hf",
            parallelism=ParallelismConfig(expert_parallel_degree=4),
            seq_len=8192,
            attn_backend="flex",
            hf_config=_wrap(cfg),
        )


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
            hf_config=_wrap(
                _deepseek_v3_kwargs(n_routed_experts=16, n_group=8, topk_group=2)
            ),
        )
