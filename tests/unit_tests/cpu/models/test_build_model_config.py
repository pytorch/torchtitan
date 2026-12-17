# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contracts shared by every model's ``build_model_config``."""

import importlib

import pytest
import spmd_types as spmd

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.base.module import Module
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


@pytest.mark.parametrize(
    "model",
    [
        name
        for name in _MODELS
        # TODO: DeepSeek V4's hyper-connection weights are still declared R over
        # TP-I inputs; https://github.com/pytorch/torchtitan/pull/6327 fixes them.
        if name != "deepseek_v4"
    ],
)
def test_no_tp_replicate_state_over_tp_invariant_inputs(model):
    """With TP and SP off, a module whose inputs are all TP-I already computes
    the full gradient of its states on every rank. A TP-R state there gets its
    gradient summed over TP again, so it must be I (see norm_sharding_config).
    """
    module = importlib.import_module(f"torchtitan.models.{model}")
    parallelism = ParallelismConfig(
        tensor_parallel_degree=2, enable_sequence_parallel=False
    )
    # The MTP layers' eh_proj has its own sharding config.
    kwargs = {"num_mtp_layers": 1} if model == "deepseek_v3" else {}
    flavors = [flavor for flavor in module.MODEL_FLAVORS if "debugmodel" in flavor]
    over_counted = []
    for flavor in flavors or [next(iter(module.MODEL_FLAVORS))]:
        config = module.build_model_config(flavor, parallelism=parallelism, **kwargs)
        for fqn, sub_config, _, _ in config.traverse(Module.Config, recurse=True):
            sharding = sub_config.sharding_config
            if sharding is None or not sharding.input_shardings:
                continue
            if all(
                isinstance(layout, spmd.SpmdType)
                and layout.local_type.get(MeshAxisName.TP) == spmd.I
                for layout in sharding.input_shardings.values()
            ):
                over_counted += [
                    f"{flavor}: {fqn}.{state}"
                    for state, layout in sharding.state_shardings.items()
                    if layout.local_type.get(MeshAxisName.TP) == spmd.R
                ]
    assert not over_counted, over_counted
