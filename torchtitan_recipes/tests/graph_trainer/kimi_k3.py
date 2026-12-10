# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kimi K3 GraphTrainer configurations used by tests."""

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    to_graph_trainer_config,
)
from torchtitan.experiments.graph_trainer.kimi_k3.model import (
    GraphTrainerKimiK3Model,
    GraphTrainerKimiK3MultimodalModel,
)
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.models.kimi_k3 import build_model_config
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel


def _use_adamw_with_fp32_parameters(config: Trainer.Config) -> None:
    """Train every parameter with AdamW, keeping parameters in FP32.

    SimpleFSDP parameters do not carry the FlexShard layouts DistMuon reads, so
    AdamW trains every parameter.

    Parameters stay in FP32 with BF16 compute. With BF16 parameters,
    SimpleFSDP rounds each loss chunk's lm_head gradient to BF16 before
    accumulating it, while FSDP2 accumulates the chunks in the FP32 reduce
    dtype, so the two would not match bitwise.
    """
    config.optim.optimizer = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
    )
    config.precision.dtype = "float32"


def kimi_k3_debugmodel_text(
    parallelism: ParallelismConfig | None = None,
) -> Trainer.Config:
    """Text-only Kimi K3 debugmodel trained on packed C4 with AdamW."""
    config = kimi_k3_debugmodel(parallelism=parallelism)
    config.model = build_model_config(
        "debugmodel",
        seq_len=config.model.max_context_length,
        parallelism=config.parallelism,
    )
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.dataloader = GrainDataLoader.Config(
        max_num_documents=c4_document_capacity(
            config.training.num_tokens_per_microbatch_per_dp_rank
        ),
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        shuffle=False,
    )
    _use_adamw_with_fp32_parameters(config)
    return config


def graph_trainer_kimi_k3_debugmodel(
    parallelism: ParallelismConfig | None = None,
) -> GraphTrainer.Config:
    config = to_graph_trainer_config(
        kimi_k3_debugmodel_text(parallelism=parallelism),
        GraphTrainerKimiK3Model.Config,
    )
    config.compile = GraphTrainerCompileConfig()
    return config


def kimi_k3_debugmodel_mm(
    parallelism: ParallelismConfig | None = None,
) -> Trainer.Config:
    """Multimodal Kimi K3 debugmodel on CC12M test images, with AdamW.

    Images vary in size, so microbatches differ in image layout.
    """
    config = kimi_k3_debugmodel(parallelism=parallelism)
    # GraphTrainer needs fixed-shape varlen metadata. A CC12M test document is
    # one image of at most 64 vision tokens plus a short caption, so 32 slots
    # rarely cut packing short.
    config.dataloader.max_num_documents = 32
    _use_adamw_with_fp32_parameters(config)
    return config


def graph_trainer_kimi_k3_debugmodel_mm(
    parallelism: ParallelismConfig | None = None,
) -> GraphTrainer.Config:
    config = to_graph_trainer_config(
        kimi_k3_debugmodel_mm(parallelism=parallelism),
        GraphTrainerKimiK3MultimodalModel.Config,
    )
    config.compile = GraphTrainerCompileConfig()
    return config
