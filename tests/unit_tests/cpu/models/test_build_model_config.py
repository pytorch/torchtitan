# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contracts shared by every model's ``build_model_config``."""

import importlib
from unittest import mock

import pytest
import spmd_types as spmd
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import (
    Attention,
    InnerAttention,
    LinearAttention,
    MLAAttention,
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
    VarlenInnerAttention,
)
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.attention.kda import KDA
from torchtitan.models.common.decoder import Decoder, TransformerBlock

_MODELS = [
    "llama3",
    "qwen3",
    "qwen3_5",
    "qwen3_6",
    "qwen3_8",
    "qwen3_8_flash_next",
    "deepseek_v3",
    "deepseek_v4",
    "gpt_oss",
    "kimi_k2_7",
    "kimi_k3",
    "kimi_k3_1",
    "muse_glimmer",
    "flux",
]


@pytest.mark.parametrize(
    "model",
    [
        name
        for name in _MODELS
        # Their sparse attention layers build their own document metadata.
        if name not in ("deepseek_v4", "kimi_k2_7", "qwen3_8_flash_next", "kimi_k3_1")
    ],
)
def test_model_defaults_to_varlen(model):
    module = importlib.import_module(f"torchtitan.models.{model}")
    config = module.build_model_config(
        next(iter(module.MODEL_FLAVORS)), parallelism=ParallelismConfig()
    )
    layers = (
        [
            layer.attention
            for layer in config.layers
            if isinstance(layer.attention, Attention.Config)
            and not isinstance(layer.attention, LinearAttention.Config)
        ]
        if isinstance(config, Decoder.Config)
        else [config]
    )
    attention_configs = [
        attention
        for layer in layers
        for _, attention, _, _ in layer.traverse(InnerAttention.Config, recurse=True)
        if not isinstance(attention, MLAAttention.Config)
    ]
    assert attention_configs
    assert all(
        isinstance(attention, VarlenInnerAttention.Config)
        for attention in attention_configs
    )


@pytest.mark.parametrize(
    "model", ["qwen3_5", "qwen3_6", "qwen3_8", "qwen3_8_flash_next", "kimi_k3"]
)
def test_hybrid_layers_have_one_attention_config(model):
    module = importlib.import_module(f"torchtitan.models.{model}")
    config = module.build_model_config("debugmodel", parallelism=ParallelismConfig())
    for layer in config.layers:
        assert isinstance(layer, TransformerBlock.Config)
        assert isinstance(layer.attention, Attention.Config)
        assert layer.attention.n_heads > 0
        if isinstance(layer.attention, GDN.Config):
            assert isinstance(layer.attention, LinearAttention.Config)
        elif isinstance(layer.attention, KDA.Config):
            assert isinstance(layer.attention, LinearAttention.Config)
            assert layer.attention.n_heads * layer.attention.head_dim == (
                layer.attention.v_proj.out_features
            )
        assert not hasattr(layer, "delta_net")
        assert not hasattr(layer, "delta_attention")
    assert isinstance(config.first_full_attention, Attention.Config)
    config.layers = [
        layer
        for layer in config.layers
        if isinstance(layer.attention, LinearAttention.Config)
    ]
    assert config.layers
    assert config.first_full_attention is None


@pytest.mark.parametrize("backend", ["flex", "varlen"])
def test_first_full_attention_skips_sliding_window(backend):
    from torchtitan.models.llama3 import build_model_config

    config = build_model_config(
        "debugmodel", attn_backend=backend, parallelism=ParallelismConfig()
    )
    first_attention = config.layers[0].attention
    first_attention.inner_attention = (
        SlidingWindowFlexInnerAttention.Config(sliding_window_size=128)
        if backend == "flex"
        else SlidingWindowVarlenInnerAttention.Config(sliding_window_size=128)
    )
    assert config.first_full_attention is config.layers[1].attention

    config.layers = config.layers[:1]
    assert config.first_full_attention is None

    config.layers = []
    assert config.first_full_attention is None


@pytest.fixture
def tp2_without_sp():
    """CPU meshes on a four-rank fake process group: dp_shard=2, TP=2, SP off.
    With TP smaller than the world, type errors name the ``tp`` axis.
    """
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    try:
        context = ParallelismContext(
            dp_replicate=1,
            dp_shard=2,
            cp=1,
            tp=2,
            pp=1,
            ep=1,
            world_size=4,
            enable_sequence_parallel=False,
        )
        with mock.patch(
            "torchtitan.distributed.parallelism_context.device_type", "cpu"
        ):
            context.build_mesh()
        yield context
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "model, flavor, get_module_config",
    [
        ("qwen3_5", "debugmodel", lambda config: config.layers[0].attention_norm),
        ("qwen3_5", "debugmodel_moe", lambda config: config.layers[0].attention_norm),
        ("deepseek_v3", "debugmodel", lambda config: config.mtp_layers[0].eh_proj),
    ],
    ids=[
        "qwen3_5_attention_norm",
        "qwen3_5_moe_attention_norm",
        "deepseek_v3_mtp_eh_proj",
    ],
)
def test_residual_stream_weight_typechecks_without_sp(
    model, flavor, get_module_config, tp2_without_sp
):
    """Run a module on the TP-I residual stream under spmd_types type checking
    at TP=2 with SP off. A TP-R weight there is a type error (R mixed with I):
    its gradient would be all-reduced over TP on top of the full per-rank one.
    """
    kwargs = {"num_mtp_layers": 1} if model == "deepseek_v3" else {}
    config = importlib.import_module(f"torchtitan.models.{model}").build_model_config(
        flavor,
        parallelism=ParallelismConfig(
            tensor_parallel_degree=2, enable_sequence_parallel=False
        ),
        **kwargs,
    )
    module_config = get_module_config(config)
    module = module_config.build()
    module._parallelize(tp2_without_sp)
    # The residual stream requires grad in training. spmd_types lets an input
    # that gets no gradient stand in for R or I, which would hide the mix.
    x = torch.randn(8, module.weight.shape[-1], requires_grad=True)
    with tp2_without_sp.activate_spmd(typechecking=True):
        spmd.assert_type(x, module_config.sharding_config.input_shardings["input"])
        module(x)
