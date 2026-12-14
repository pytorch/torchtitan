# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GraphTrainer Dist-MoE configurations for the B200 test lane."""

from dataclasses import replace

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.trainer import Trainer

from torchtitan_recipes.tests.models.deepseek_v3 import (
    configure_dist_moe_fsdp2_ep2,
    dist_moe_fsdp2_ep2_parallelism,
)


def graph_trainer_deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2() -> Trainer.Config:
    """Exercise BF16 Dist-MoE with non-pipeline GraphTrainer."""
    from torchtitan_recipes.tests.graph_trainer.deepseek_v3 import (
        graph_trainer_deepseek_v3_debugmodel_dist_moe_bf16,
    )

    return configure_dist_moe_fsdp2_ep2(
        graph_trainer_deepseek_v3_debugmodel_dist_moe_bf16(
            seq_len=128, parallelism=dist_moe_fsdp2_ep2_parallelism()
        )
    )


def graph_trainer_deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2_flex_shard() -> (
    Trainer.Config
):
    """Build the BF16 Dist-MoE FSDP2/EP2 recipe with FlexShard selected."""
    from torchtitan.experiments.graph_trainer.flex_shard import (
        GraphTrainerFlexShardConfig,
    )

    config = graph_trainer_deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2()
    parallelism = replace(
        config.parallelism, storage_sharding=GraphTrainerFlexShardConfig()
    )
    return replace(config, parallelism=parallelism)


def graph_trainer_deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp2_ep2_pp2() -> (
    Trainer.Config
):
    """Exercise MXFP8 GraphPP schedule-derived activation slots."""
    from torchtitan_recipes.tests.graph_trainer.deepseek_v3 import (
        graph_trainer_deepseek_v3_debugmodel_dist_moe_mxfp8,
    )

    config = configure_dist_moe_fsdp2_ep2(
        graph_trainer_deepseek_v3_debugmodel_dist_moe_mxfp8(
            seq_len=128, parallelism=dist_moe_fsdp2_ep2_parallelism()
        )
    )
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.parallelism.num_pp_microbatches = 4
    return config


def graph_trainer_deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp4_ep2_flex_shard_block() -> (
    Trainer.Config
):
    from torchtitan.experiments.graph_trainer.flex_shard_mxfp8 import (
        configure_flex_shard_mxfp8_blocks,
    )
    from torchtitan.quantization.mxfp8 import MXFP8Linear

    from torchtitan_recipes.tests.graph_trainer.deepseek_v3 import (
        graph_trainer_deepseek_v3_debugmodel_dist_moe_mxfp8,
    )

    config = configure_dist_moe_fsdp2_ep2(
        graph_trainer_deepseek_v3_debugmodel_dist_moe_mxfp8(
            seq_len=128,
            parallelism=ParallelismConfig(
                data_parallel_shard_degree=4, expert_parallel_degree=2
            ),
        )
    )
    config.training.steps = 10
    config.debug.seed = 42
    config.debug.deterministic = True
    # Block storage saves the input for backward in bf16.
    for _, linear, _, _ in config.model.traverse(MXFP8Linear.Config):
        linear.input_activation_format_for_backward = "bf16"
    return configure_flex_shard_mxfp8_blocks(config)
