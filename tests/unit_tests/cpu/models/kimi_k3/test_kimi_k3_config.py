# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace
from typing import cast

from torchtitan.components.optim import DistMuon

from torchtitan.config import apply_overrides, OverrideConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.kimi_k3.model import KimiK3Model
from torchtitan_recipes.overrides.kimi_attention_residual import TritonAttentionResidual
from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel


_TRITON_ATTENTION_RESIDUAL = (
    "torchtitan_recipes.overrides.kimi_attention_residual.triton_attention_residual"
)


def test_ep_override_rebinds_only_default_muon_buckets() -> None:
    config = kimi_k3_debugmodel()
    ep = ParallelismConfig(expert_parallel_degree=2)
    target = kimi_k3_debugmodel(parallelism=ep)
    expected = cast(DistMuon.Config, target.optim.optimizer.optimizers[0])
    switched = replace(
        config, model=target.model, parallelism=ep, optim=replace(config.optim)
    )
    muon = cast(DistMuon.Config, switched.optim.optimizer.optimizers[0])
    assert muon.bucket_configs == expected.bucket_configs
    assert muon.compute_sharding_by_fqn == expected.compute_sharding_by_fqn

    custom = tuple(
        replace(bucket, name="custom." + bucket.name) for bucket in muon.bucket_configs
    )
    muon.bucket_configs = custom
    restored = replace(
        switched,
        model=config.model,
        parallelism=config.parallelism,
        optim=replace(switched.optim),
    )
    assert (
        cast(DistMuon.Config, restored.optim.optimizer.optimizers[0]).bucket_configs
        == custom
    )


def test_kimi_k3_enables_attention_residual_local_compile() -> None:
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
