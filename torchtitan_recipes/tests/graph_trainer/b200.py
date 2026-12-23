# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GraphTrainer Dist-MoE configurations for the B200 test lane."""

from dataclasses import replace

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
