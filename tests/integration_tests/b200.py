# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""b200 integration-test suite: run configurations and their test definitions.

Each configuration function is selected by module and name in the launched
training process, so it must stay importable from this module.
"""

from dataclasses import replace

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.trainer import Trainer
from torchtitan_recipes.tests import _set_spmd_typechecking
from torchtitan_recipes.tests.models.deepseek_v3 import (
    deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2,
    deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp2_ep2,
)
from torchtitan_recipes.tests.models.deepseek_v4_1 import (
    deepseek_v4_1_debugmodel_dspark_fsdp2_ep2,
    deepseek_v4_1_debugmodel_fsdp2,
    deepseek_v4_1_debugmodel_fsdp2_ep2,
    deepseek_v4_1_debugmodel_fsdp2_tp2_pp2_ep2,
)
from torchtitan_recipes.tests.models.gpt_oss import gpt_oss_debugmodel
from torchtitan_recipes.tests.models.multimodal import (
    set_rank_conditional_image_presence,
)
from torchtitan_recipes.tests.models.qwen3_8_flash_next import (
    qwen38_flash_next_debugmodel,
    qwen38_flash_next_debugmodel_mm,
)

from tests.integration_tests import IntegrationTestDefinition


def kimi_k3_debugmodel_mm() -> Trainer.Config:
    from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel

    config = kimi_k3_debugmodel(
        attn_backend="flex", parallelism=ParallelismConfig(expert_parallel_degree=2)
    )
    _set_spmd_typechecking(config, typechecking=True)
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.enable_sequence_parallel = True
    set_rank_conditional_image_presence(config)
    return config


def kimi_k3_debugmodel_fsdp2_tp2_ep2_pp2_vpp4() -> Trainer.Config:
    from torchtitan.distributed.pipeline_parallel import (
        _generate_llm_fqn_per_model_part,
    )
    from torchtitan.models.kimi_k3.model import KimiK3MultimodalModel

    from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel

    config = kimi_k3_debugmodel(parallelism=ParallelismConfig(expert_parallel_degree=2))
    # Type checking stays off under pipeline parallelism, as the other pipeline
    # recipes have it.
    _set_spmd_typechecking(config, typechecking=False)
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.enable_sequence_parallel = True
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.parallelism.num_pp_microbatches = 4
    # Four stages per rank (the default is two), the shape where a hop can carry
    # no new block and a block has three later readers on its rank: core's split
    # for that many stages, with the model's end modules pinned.
    parallelism = config.parallelism
    split = _generate_llm_fqn_per_model_part(
        4 * parallelism.pipeline_parallel_degree,
        len(config.model.layers),
        parallelism.pipeline_parallel_first_stage_less_layers,
        parallelism.pipeline_parallel_last_stage_less_layers,
    )
    split[0][:0] = KimiK3MultimodalModel.pipeline_first_stage_module_fqns
    split[-1].extend(KimiK3MultimodalModel.pipeline_last_stage_module_fqns)
    parallelism.pipeline_parallel_module_fqns_per_model_part = split
    # Keeps the recipe's DistMuon with its CTA cap: covers the TP compute
    # layouts, QK-Clip on TP-local heads, and transport group creation across
    # interleaved stages.
    return config


def kimi_k3_1_debugmodel_fsdp2_tp2_ep2_pp2_vpp4() -> Trainer.Config:
    from torchtitan.distributed.pipeline_parallel import (
        _generate_llm_fqn_per_model_part,
    )
    from torchtitan.models.kimi_k3.model import KimiK3MultimodalModel

    from torchtitan_recipes.tests.models.kimi_k3_1 import kimi_k3_1_debugmodel

    config = kimi_k3_1_debugmodel(
        parallelism=ParallelismConfig(expert_parallel_degree=2)
    )
    _set_spmd_typechecking(config, typechecking=False)
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.enable_sequence_parallel = True
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.parallelism.num_pp_microbatches = 4
    parallelism = config.parallelism
    split = _generate_llm_fqn_per_model_part(
        4 * parallelism.pipeline_parallel_degree,
        len(config.model.layers),
        parallelism.pipeline_parallel_first_stage_less_layers,
        parallelism.pipeline_parallel_last_stage_less_layers,
    )
    split[0][:0] = KimiK3MultimodalModel.pipeline_first_stage_module_fqns
    split[-1].extend(KimiK3MultimodalModel.pipeline_last_stage_module_fqns)
    parallelism.pipeline_parallel_module_fqns_per_model_part = split
    config.optim.optimizer = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
    )
    return config


def kimi_k3_debugmodel_dist_moe_mxfp8_fsdp2_ep2_cp2_pp2() -> Trainer.Config:
    """Exercise Kimi MXFP8 Dist-MoE through interleaved PP stages with FSDP, EP, CP."""
    from torchtitan.config.transform import apply_transforms, ContextParallelTransform
    from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
    from torchtitan.models.common.attention.cp_mla import UlyssesMLAAttention
    from torchtitan.models.common.attention.kda import InnerKDA
    from torchtitan.models.common.attention.mla import MLAAttention
    from torchtitan_recipes.tests.models.kimi_k3 import (
        kimi_k3_debugmodel_dist_moe_mxfp8,
    )

    config = kimi_k3_debugmodel_dist_moe_mxfp8(
        seq_len=128,
        scratch_capacity_factor=2.0,
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2, expert_parallel_degree=2
        ),
    )
    # Type checking stays off: the MXFP8 Dist-MoE kernel's autograd function is
    # not registered with spmd_types, as for the DeepSeek Dist-MoE entries.
    _set_spmd_typechecking(config, typechecking=False)
    config.parallelism.context_parallel_degree = 2
    # Ulysses moves MLA's CP shard onto heads, so tokens stay contiguous.
    config.parallelism.context_parallel_load_balancer = None
    config.training.num_tokens_per_microbatch_per_dp_rank = 128
    config.training.steps = 4
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.parallelism.num_pp_microbatches = 4
    return apply_transforms(
        config,
        [
            ContextParallelTransform(
                inner_attention_map={
                    InnerKDA: ContextParallelInnerKDA,
                    MLAAttention: UlyssesMLAAttention,
                }
            )
        ],
    )


def llama3_debugmodel_mxfp8_fsdp2() -> Trainer.Config:
    from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel_mxfp8

    config = llama3_debugmodel_mxfp8()
    config.parallelism.data_parallel_shard_degree = 2
    return config


def llama3_debugmodel_nvfp4_fsdp2() -> Trainer.Config:
    from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel_nvfp4

    config = llama3_debugmodel_nvfp4(seq_len=2048)
    config.parallelism.data_parallel_shard_degree = 2
    config.training.num_tokens_per_microbatch_per_dp_rank = 2048
    return config


def deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp2_ep2_pp2() -> Trainer.Config:
    """Exercise eager PP schedule-derived Dist-MoE activation slots."""
    config = deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp2_ep2()
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.parallelism.num_pp_microbatches = 4
    return config


def deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp2_ep2_vmm() -> Trainer.Config:
    """Exercise host-backed VMM scratch with MXFP8 Dist-MoE."""
    from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime

    config = deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp2_ep2()
    runtime_config = config.dist_moe_runtime
    assert isinstance(runtime_config, DistMoeRuntime.Config)
    runtime_config.scratch_capacity_factor = 1.0
    runtime_config.vmm_capacity_factor = 4.0
    return config


def qwen38_flash_next_debugmodel_dist_moe_fsdp2_ep2() -> Trainer.Config:
    """Replay Flash-Next as one accelerator graph with row-sharded PLE and Dist-MoE.

    Each run captures forward/backward at its third step and replays it after,
    so capture fails on any host synchronization and replay on any
    batch-dependent shape. Metadata that is not a registered pytree fails graph
    input validation.
    """
    from torchtitan.config.transform import apply_transforms
    from torchtitan.config.transform.dist_moe import DistMoeTransform
    from torchtitan.distributed.activation_remat import FullActivationRematConfig
    from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime

    config = qwen38_flash_next_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2, expert_parallel_degree=2
        )
    )
    config.training.disable_accelerator_graphs = False
    config.activation_remat = FullActivationRematConfig()
    config.dist_moe_runtime = DistMoeRuntime.Config(
        activation_slot_capacity_factor=1.0, scratch_capacity_factor=4.0
    )
    # TODO: enable SPMD typechecking once Dist-MoE's autograd functions are
    # registered with it; qwen3_8_flash_next_fsdp typechecks the model with
    # the default dispatcher.
    return apply_transforms(config, [DistMoeTransform()])


def qwen38_flash_next_debugmodel_dist_moe_fsdp2_ep2_checkpoint_save() -> Trainer.Config:
    config = qwen38_flash_next_debugmodel_dist_moe_fsdp2_ep2()
    return replace(
        config,
        training=replace(config.training, steps=5),
        optim=replace(
            config.optim,
            # Keep the ten-step LR schedule across the save/load split.
            lr_scheduler=replace(config.optim.lr_scheduler, total_steps=10),
        ),
        checkpointer=CheckpointManager.Config(interval=5, last_save_model_only=False),
    )


def qwen38_flash_next_debugmodel_dist_moe_fsdp2_ep2_checkpoint_load() -> Trainer.Config:
    config = qwen38_flash_next_debugmodel_dist_moe_fsdp2_ep2_checkpoint_save()
    assert config.checkpointer is not None
    return replace(
        config,
        training=replace(config.training, steps=10),
        checkpointer=replace(config.checkpointer, load_step=5),
    )


def gpt_oss_debugmodel_fsdp4_pp2_ep4_sac() -> Trainer.Config:
    # Varlen backpropagates through the lse the sinks consume only with FA4.
    config = gpt_oss_debugmodel(
        seq_len=2048, parallelism=ParallelismConfig(expert_parallel_degree=4)
    )
    _set_spmd_typechecking(config, typechecking=False)
    config.training.num_tokens_per_microbatch_per_dp_rank = 1024
    config.training.num_tokens_per_train_step = 131072
    config.parallelism.data_parallel_shard_degree = 4
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.num_pp_microbatches = 8
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.activation_remat = DefaultActivationRematConfig()
    config.training.disable_accelerator_graphs = True
    return config


def build_b200_tests_list() -> list[IntegrationTestDefinition]:
    """Build integration tests that require B200-class hardware."""
    return [
        IntegrationTestDefinition(
            configs=[kimi_k3_debugmodel_mm],
            test_descr="Kimi K3 multimodal SPMD-typed FSDP, TP and EP numerics",
            test_name="kimi_k3_mm",
            ngpu=4,
            golden_numerics_path="tests/assets/losses/real_pg/kimi_k3_b200.txt",
        ),
        IntegrationTestDefinition(
            configs=[kimi_k3_debugmodel_fsdp2_tp2_ep2_pp2_vpp4],
            test_descr="Kimi K3 FSDP, TP, EP and PP with 4 VPP stages",
            test_name="kimi_k3_fsdp2_tp2_ep2_pp2_vpp4",
            ngpu=8,
        ),
        # TODO: add a golden loss once Attention Gym gather_attn has a
        # deterministic backward for (latent, rope) pairs:
        # https://github.com/meta-pytorch/attention-gym/issues/795
        IntegrationTestDefinition(
            configs=[kimi_k3_1_debugmodel_fsdp2_tp2_ep2_pp2_vpp4],
            test_descr="Kimi K3.1 FSDP, TP, EP and PP with 4 VPP stages",
            test_name="kimi_k3_1_fsdp2_tp2_ep2_pp2_vpp4",
            ngpu=8,
        ),
        IntegrationTestDefinition(
            configs=[kimi_k3_debugmodel_dist_moe_mxfp8_fsdp2_ep2_cp2_pp2],
            test_descr="Kimi K3 MXFP8 Dist-MoE with FSDP, EP, CP, and interleaved PP",
            test_name="kimi_k3_dist_moe_fsdp_ep_cp_pp",
            ngpu=8,
            use_real_pg=True,
        ),
        IntegrationTestDefinition(
            configs=[gpt_oss_debugmodel_fsdp4_pp2_ep4_sac],
            test_descr="GPT-OSS PP+FSDP+EP+selective AC with VarlenInnerAttention",
            test_name="gpt_oss_pp+fsdp+ep+sacop",
            ngpu=8,
            use_real_pg=True,
        ),
        IntegrationTestDefinition(
            configs=[llama3_debugmodel_mxfp8_fsdp2],
            test_descr="MXFP8 linear with an FSDP-managed weight cache",
            test_name="mxfp8_linear_fsdp",
            ngpu=2,
        ),
        IntegrationTestDefinition(
            configs=[llama3_debugmodel_nvfp4_fsdp2],
            test_descr="NVFP4 linear with an FSDP-managed weight cache",
            test_name="nvfp4_linear_fsdp",
            ngpu=2,
        ),
        IntegrationTestDefinition(
            configs=[
                deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2,
                deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp2_ep2,
                deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp2_ep2_vmm,
            ],
            test_descr="Eager BF16, MXFP8, and VMM Dist-MoE with FSDP and EP",
            test_name="dist_moe_eager_fsdp_ep_accelerator_graph",
            ngpu=2,
            use_real_pg=True,
        ),
        IntegrationTestDefinition(
            configs=[
                qwen38_flash_next_debugmodel_dist_moe_fsdp2_ep2_checkpoint_save,
                qwen38_flash_next_debugmodel_dist_moe_fsdp2_ep2_checkpoint_load,
            ],
            test_descr=(
                "Qwen3.8-Flash-Next accelerator graph with FSDP, row-sharded PLE, "
                "sparse attention, Dist-MoE and checkpoint resume"
            ),
            test_name="qwen3_8_flash_next_dist_moe_fsdp_ep_accelerator_graph",
            ngpu=2,
            use_real_pg=True,
        ),
        IntegrationTestDefinition(
            configs=[deepseek_v3_debugmodel_dist_moe_mxfp8_fsdp2_ep2_pp2],
            test_descr="Eager MXFP8 Dist-MoE PP with BF16 reduction",
            test_name="dist_moe_eager_fsdp_ep_pp_accelerator_graph",
            ngpu=4,
            use_real_pg=True,
        ),
        IntegrationTestDefinition(
            configs=[qwen38_flash_next_debugmodel_mm],
            test_descr=(
                "Qwen3.8-Flash-Next FSDP, EP, image fusion, PLE and sparse attention "
                "numerics"
            ),
            test_name="qwen3_8_flash_next_fsdp",
            ngpu=2,
            use_real_pg=True,
            golden_numerics_path=(
                "tests/assets/losses/real_pg/qwen3_8_flash_next_b200.txt"
            ),
        ),
        IntegrationTestDefinition(
            configs=[deepseek_v4_1_debugmodel_fsdp2_ep2],
            test_descr="DeepSeek V4.1 Flash FSDP+EP numerics",
            test_name="deepseek_v4_1_fsdp+ep",
            ngpu=2,
            # Fake collectives would route Engram lookups to garbage rows.
            use_real_pg=True,
            golden_numerics_path="tests/assets/losses/real_pg/deepseek_v4_1_b200.txt",
        ),
        IntegrationTestDefinition(
            configs=[deepseek_v4_1_debugmodel_fsdp2_tp2_pp2_ep2],
            test_descr="DeepSeek V4.1 Flash FSDP+TP+SP+PP+EP",
            test_name="deepseek_v4_1_fsdp+tp+sp+pp+ep",
            ngpu=8,
            use_real_pg=True,
        ),
        IntegrationTestDefinition(
            configs=[deepseek_v4_1_debugmodel_dspark_fsdp2_ep2],
            test_descr="DeepSeek V4.1 Flash DSpark drafter on a frozen backbone, FSDP+EP",
            test_name="deepseek_v4_1_dspark_fsdp+ep",
            ngpu=2,
            use_real_pg=True,
        ),
        IntegrationTestDefinition(
            configs=[deepseek_v4_1_debugmodel_fsdp2],
            test_descr=(
                "DeepSeek V4.1 Flash FSDP with forward and backward in one "
                "accelerator graph"
            ),
            test_name="deepseek_v4_1_fsdp_accelerator_graph",
            ngpu=2,
            use_real_pg=True,
        ),
    ]
