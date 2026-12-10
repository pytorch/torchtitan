# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kimi K3 GraphTrainer throughput benchmarks.

Each recipe converts the eager recipe of the same name in
``torchtitan_recipes.perf_benchmark.kimi_k3`` to GraphTrainer. The conversion
keeps the layout, data, optimizer and precision, with two changes:

- The eager recipe's per-layer save / offload / recompute policy becomes
  GraphTrainer's default graph SAC policy (``to_graph_trainer_config``).
- Under CP, KDA runs Ulysses (``UlyssesInnerKDA``) instead of passing its
  state across CP ranks (``ContextParallelInnerKDA``), which GraphTrainer
  cannot trace.

TODO: the recipes with pipeline parallelism (4K and 64K on both GPU counts, 16K
on 256 GPUs) fail at model build until GraphTrainer supports PP for Kimi K3
(``GraphTrainerKimiK3Model.pipeline``).
"""

from typing import cast

from torchtitan.config import derive
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    to_graph_trainer_config,
)
from torchtitan.experiments.graph_trainer.kimi_k3.model import GraphTrainerKimiK3Model
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.models.common.attention.cp_kda import (
    ContextParallelInnerKDA,
    UlyssesInnerKDA,
)
from torchtitan.models.kimi_k3 import KimiK3Model
from torchtitan.trainer import Trainer

from torchtitan_recipes.perf_benchmark import kimi_k3


def _graph_trainer_config(base_config: Trainer.Config) -> GraphTrainer.Config:
    """Convert a Dist-MoE recipe to functional-WGrad GraphTrainer execution."""
    from torchtitan.models.common.dist_moe import DistMoeRoutedExperts

    for _, experts, _, _ in base_config.model.traverse(DistMoeRoutedExperts.Config):
        experts.inplace_wgrad_accum = False
    for layer in cast(KimiK3Model.Config, base_config.model).layers:
        attention = layer.attention
        if isinstance(attention.inner_attention, ContextParallelInnerKDA.Config):
            attention.inner_attention = derive(
                attention.inner_attention, UlyssesInnerKDA.Config
            )
    config = to_graph_trainer_config(base_config, GraphTrainerKimiK3Model.Config)
    config.compile = GraphTrainerCompileConfig()
    return config


def graph_trainer_kimi_k3_mxfp8_4k_512gpu() -> GraphTrainer.Config:
    """GraphTrainer ``kimi_k3_mxfp8_4k_512gpu`` (PP4; not supported yet)."""
    return _graph_trainer_config(kimi_k3.kimi_k3_mxfp8_4k_512gpu())


def graph_trainer_kimi_k3_mxfp8_16k_512gpu() -> GraphTrainer.Config:
    """GraphTrainer ``kimi_k3_mxfp8_16k_512gpu``."""
    return _graph_trainer_config(kimi_k3.kimi_k3_mxfp8_16k_512gpu())


def graph_trainer_kimi_k3_mxfp8_64k_512gpu() -> GraphTrainer.Config:
    """GraphTrainer ``kimi_k3_mxfp8_64k_512gpu`` (PP8; not supported yet)."""
    return _graph_trainer_config(kimi_k3.kimi_k3_mxfp8_64k_512gpu())


def graph_trainer_kimi_k3_mxfp8_256k_512gpu() -> GraphTrainer.Config:
    """GraphTrainer ``kimi_k3_mxfp8_256k_512gpu``."""
    return _graph_trainer_config(kimi_k3.kimi_k3_mxfp8_256k_512gpu())


def graph_trainer_kimi_k3_mxfp8_1m_512gpu() -> GraphTrainer.Config:
    """GraphTrainer ``kimi_k3_mxfp8_1m_512gpu`` (eager step, no CUDA graphs)."""
    return _graph_trainer_config(kimi_k3.kimi_k3_mxfp8_1m_512gpu())


def graph_trainer_kimi_k3_mxfp8_4k_256gpu() -> GraphTrainer.Config:
    """GraphTrainer ``kimi_k3_mxfp8_4k_256gpu`` (PP4; not supported yet)."""
    return _graph_trainer_config(kimi_k3.kimi_k3_mxfp8_4k_256gpu())


def graph_trainer_kimi_k3_mxfp8_16k_256gpu() -> GraphTrainer.Config:
    """GraphTrainer ``kimi_k3_mxfp8_16k_256gpu`` (PP8; not supported yet)."""
    return _graph_trainer_config(kimi_k3.kimi_k3_mxfp8_16k_256gpu())


def graph_trainer_kimi_k3_mxfp8_64k_256gpu() -> GraphTrainer.Config:
    """GraphTrainer ``kimi_k3_mxfp8_64k_256gpu`` (PP4; not supported yet)."""
    return _graph_trainer_config(kimi_k3.kimi_k3_mxfp8_64k_256gpu())


def graph_trainer_kimi_k3_mxfp8_256k_256gpu() -> GraphTrainer.Config:
    """GraphTrainer ``kimi_k3_mxfp8_256k_256gpu``."""
    return _graph_trainer_config(kimi_k3.kimi_k3_mxfp8_256k_256gpu())
