# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark GraphTrainer configurations used by tests."""

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    to_graph_trainer_config,
)
from torchtitan.experiments.graph_trainer.muse_spark.model import (
    GraphTrainerMuseSparkModel,
)
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer

from torchtitan_recipes.tests.models.muse_spark import muse_spark_debugmodel


def graph_trainer_muse_spark_debugmodel(
    parallelism: ParallelismConfig | None = None,
) -> GraphTrainer.Config:
    config = to_graph_trainer_config(
        muse_spark_debugmodel(parallelism=parallelism),
        GraphTrainerMuseSparkModel.Config,
    )
    config.compile = GraphTrainerCompileConfig()
    return config
