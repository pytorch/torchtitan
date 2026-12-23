# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
from unittest import mock

import pytest

from torchtitan.components.checkpointer.dcp import CheckpointManager
from torchtitan.components.optim import GradientClipper
from torchtitan.components.validator import Validator
from torchtitan.config import CommConfig, DebugConfig, PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.validation import validate_model_training_config
from torchtitan.distributed.process_group_options import ProcessGroupOptions
from torchtitan.distributed.storage_sharding import FlexShardConfig, FullyShardConfig
from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe.token_dispatcher import HybridEPTokenDispatcher
from torchtitan.observability.sdc_replayer import SDCReplayer
from torchtitan.training_engine import TrainingEngine
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.tests.models.deepseek_v3 import (
    deepseek_v3_debugmodel,
    deepseek_v3_debugmodel_hybridep,
    deepseek_v3_debugmodel_mtp,
)
from torchtitan_recipes.tests.models.deepseek_v4 import deepseek_v4_debugmodel
from torchtitan_recipes.tests.models.flux import flux_debugmodel
from torchtitan_recipes.tests.models.llama3 import (
    llama3_debugmodel,
    llama3_debugmodel_varlen_attn,
)


@contextlib.contextmanager
def _accelerator_graphs_supported(value: bool):
    with mock.patch(
        "torchtitan.distributed.accelerator_graph.accelerator_graphs_supported",
        return_value=value,
    ), mock.patch(
        "torchtitan.training_engine.accelerator_graphs_supported", return_value=value
    ):
        yield


def test_training_token_counts_are_positive() -> None:
    with pytest.raises(ValueError, match="must be greater than 0"):
        TrainingConfig(num_tokens_per_microbatch_per_dp_rank=0)
    with pytest.raises(ValueError, match="must be -1 or greater than 0"):
        TrainingConfig(num_tokens_per_train_step=0)


def test_precision_rejects_bf16_storage_with_fp32_compute() -> None:
    with pytest.raises(ValueError, match="fp32 compute needs fp32 parameters"):
        PrecisionConfig(dtype="bfloat16", param_dtype="float32")


def test_per_group_accelerator_graph_config_restrictions() -> None:
    with pytest.raises(ValueError, match="require accelerator graphs to be enabled"):
        TrainingEngine.Config(
            training=TrainingConfig(
                accelerator_graph_per_microbatch_group=True,
                disable_accelerator_graphs=True,
            )
        )
    with pytest.raises(
        ValueError, match="storage_sharding.defer_gradient_reduction=False"
    ):
        TrainingEngine.Config(
            training=TrainingConfig(accelerator_graph_per_microbatch_group=True),
            parallelism=ParallelismConfig(
                storage_sharding=FullyShardConfig(defer_gradient_reduction=True)
            ),
        )
    with pytest.raises(ValueError, match="do not support SDC replay"):
        TrainingEngine.Config(
            training=TrainingConfig(
                accelerator_graph_per_microbatch_group=True,
                num_tokens_per_microbatch_per_dp_rank=1,
                num_tokens_per_train_step=3,
            ),
            sdc_replayer=SDCReplayer.Config(),
        )

    TrainingEngine.Config(
        training=TrainingConfig(accelerator_graph_per_microbatch_group=True),
        parallelism=ParallelismConfig(pipeline_parallel_degree=2),
    )


def test_comm_config_restrictions() -> None:
    # Under the fake backends, the options would make DeviceMesh create real
    # NCCL groups in a fake world, which fails during mesh building.
    with pytest.raises(ValueError, match="comm.backend='default'"):
        CommConfig(
            process_group_options={"dp_shard": ProcessGroupOptions()}, backend="fake"
        )
    model = llama3_debugmodel(attn_backend="flex").model
    comm = CommConfig(process_group_options={"dp_shard": ProcessGroupOptions()})
    # An axis override would drop the world group's CPU gloo backend.
    with pytest.raises(ValueError, match="not supported with parallelism.storage"):
        TrainingEngine.Config(
            comm=comm,
            parallelism=ParallelismConfig(
                storage_sharding=FullyShardConfig(enable_cpu_offloading=True)
            ),
            debug=DebugConfig(distinct_seed_mesh_axes=("dp_shard",)),
        )
    # The pass moves FSDP all-gathers onto a new group with default options.
    with pytest.raises(ValueError, match="compile.enable_fsdp_ag_rs_overlap"):
        GraphTrainer.Config(
            model=model,
            comm=comm,
            compile=GraphTrainerCompileConfig(enable_fsdp_ag_rs_overlap=True),
        )


def test_lazy_preprocessing_config_restrictions() -> None:
    with pytest.raises(
        ValueError, match="requires training.disable_accelerator_graphs=True"
    ):
        TrainingEngine.Config(
            training=TrainingConfig(preprocess_microbatch_groups_lazily=True)
        )
    with pytest.raises(ValueError, match="does not support SDC replay"):
        TrainingEngine.Config(
            training=TrainingConfig(
                preprocess_microbatch_groups_lazily=True,
                disable_accelerator_graphs=True,
            ),
            sdc_replayer=SDCReplayer.Config(),
        )

    TrainingEngine.Config(
        training=TrainingConfig(
            preprocess_microbatch_groups_lazily=True, disable_accelerator_graphs=True
        )
    )


def test_graph_trainer_rejects_per_group_accelerator_graphs() -> None:
    config = llama3_debugmodel(attn_backend="flex")
    with pytest.raises(ValueError, match="not supported with GraphTrainer"):
        GraphTrainer.Config(
            model=config.model,
            training=TrainingConfig(accelerator_graph_per_microbatch_group=True),
        )
    with pytest.raises(ValueError, match="lazily is not supported with GraphTrainer"):
        GraphTrainer.Config(
            model=config.model,
            training=TrainingConfig(
                preprocess_microbatch_groups_lazily=True,
                disable_accelerator_graphs=True,
            ),
        )


def test_seed_checkpoint_requires_a_saving_checkpointer() -> None:
    config = llama3_debugmodel()
    config.create_seed_checkpoint = True
    config.checkpointer = None
    with pytest.raises(
        ValueError, match="create_seed_checkpoint requires a checkpointer"
    ):
        config.__post_init__()

    config.checkpointer = CheckpointManager.Config(load_only=True)
    with pytest.raises(
        ValueError, match="create_seed_checkpoint requires a checkpointer"
    ):
        config.__post_init__()

    config.checkpointer = CheckpointManager.Config()
    config.__post_init__()


def test_accelerator_graphs_allow_pipeline_validation() -> None:
    config = llama3_debugmodel()
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = "1F1B"
    config.validator = Validator.Config()

    with _accelerator_graphs_supported(True):
        config.__post_init__()


def test_accelerator_graphs_reject_synchronizing_ep_dispatcher() -> None:
    # Build with the parallelism being validated: the MoE sharding (in
    # particular the routed-expert EP placements) is derived at build time
    # and must not be patched afterwards.
    config = deepseek_v3_debugmodel(
        parallelism=ParallelismConfig(expert_parallel_degree=2)
    )
    # The builder disables accelerator graphs for EP > 1; this test needs
    # them on to exercise the dispatcher check.
    config.training.disable_accelerator_graphs = False
    config.dataloader.max_num_documents = c4_document_capacity(
        config.training.num_tokens_per_microbatch_per_dp_rank
    )

    with _accelerator_graphs_supported(True), pytest.raises(
        ValueError, match="without CPU synchronization"
    ):
        config.__post_init__()


def test_accelerator_graphs_allow_nonblocking_hybrid_ep() -> None:
    config = deepseek_v3_debugmodel_hybridep()

    with _accelerator_graphs_supported(True):
        config.__post_init__()


def test_accelerator_graphs_reject_blocking_hybrid_ep() -> None:
    config = deepseek_v3_debugmodel_hybridep()
    for _, dispatcher, _, _ in config.model.traverse(HybridEPTokenDispatcher.Config):
        dispatcher.non_blocking_capacity_factor = None

    with _accelerator_graphs_supported(True), pytest.raises(
        ValueError, match="non_blocking_capacity_factor"
    ):
        config.__post_init__()


def test_ep_off_built_moe_rejects_ep_gt1() -> None:
    # A MoE config built with expert_parallel_degree == 1 gets dense
    # routed-expert weight placements; validating it at EP > 1 must raise
    # instead of silently ignoring the EP degree.
    config = deepseek_v3_debugmodel()
    with pytest.raises(ValueError, match="declares no 'ep' sharding"):
        validate_model_training_config(
            config.model,
            parallelism=ParallelismConfig(expert_parallel_degree=2),
            training=config.training,
            debug=config.debug,
            activation_remat=config.activation_remat,
            max_num_documents=config.dataloader.max_num_documents,
            gradient_clipper=config.optim.gradient_clipper,
        )


def test_hf_moe_config_accepts_ep_gt1(tmp_path) -> None:
    """HFTransformerModel builds its MoE and layouts at parallelize time, so its
    config declares no layouts at validation time."""
    from torchtitan.experiments.transformers_modeling_backend.flavors import (
        build_model_config as build_hf_model_config,
    )
    from transformers import Qwen3MoeConfig

    Qwen3MoeConfig(architectures=["Qwen3MoeForCausalLM"]).save_pretrained(tmp_path)
    model_config = build_hf_model_config(
        "debugmodel_moe", seq_len=2048, hf_model=str(tmp_path)
    )
    validate_model_training_config(
        model_config,
        parallelism=ParallelismConfig(expert_parallel_degree=2),
        training=TrainingConfig(),
        debug=DebugConfig(),
        activation_remat=None,
        max_num_documents=None,
        gradient_clipper=GradientClipper.Config(),
    )


def test_ep_dense_postprocess_under_routed_experts_passes() -> None:
    # A Dist-MoE postprocess has a dense layout under routed_experts, and FSDP
    # puts it on the dense mesh, so it is checked against the dense axes.
    from torchtitan.models.common.decoder_sharding import (
        replicated_state_sharding_config,
    )
    from torchtitan.models.common.moe import MoE
    from torchtitan.models.common.nn_modules import RMSNorm

    parallelism = ParallelismConfig(expert_parallel_degree=2)
    config = deepseek_v3_debugmodel(parallelism=parallelism)
    for _, moe_cfg, _, _ in config.model.traverse(MoE.Config):
        moe_cfg.routed_experts.output_postprocess = RMSNorm.Config(
            normalized_shape=8,
            sharding_config=replicated_state_sharding_config("weight"),
        )
    validate_model_training_config(
        config.model,
        parallelism=parallelism,
        training=config.training,
        debug=config.debug,
        activation_remat=config.activation_remat,
        max_num_documents=config.dataloader.max_num_documents,
        gradient_clipper=config.optim.gradient_clipper,
    )


def test_ep_off_routed_experts_checked_as_dense() -> None:
    # When EP is off, routed-expert weights live on the dense mesh, so a
    # layout under <moe>.routed_experts. that omits an active dense axis
    # must raise (the same silently-replicated gap this check closes
    # everywhere else).
    import spmd_types as spmd

    from torchtitan.distributed.parallelism_context import MeshAxisName
    from torchtitan.models.common.moe import MoE

    config = deepseek_v3_debugmodel()
    _, moe_cfg, _, _ = next(iter(config.model.traverse(MoE.Config)))
    sharding = moe_cfg.routed_experts.w13.sharding_config
    assert sharding is not None
    # w13.weight is 3-D; the validator only reads the named axes.
    sharding.state_shardings["weight"] = spmd.SpmdType(
        {MeshAxisName.DP: spmd.R, MeshAxisName.CP: spmd.R},
        partition_spec=spmd.PartitionSpec(None, None, None),
    )
    with pytest.raises(ValueError, match="declares no 'tp' sharding"):
        validate_model_training_config(
            config.model,
            parallelism=ParallelismConfig(tensor_parallel_degree=2),
            training=config.training,
            debug=config.debug,
            activation_remat=config.activation_remat,
            max_num_documents=config.dataloader.max_num_documents,
            gradient_clipper=config.optim.gradient_clipper,
        )


def test_flux_pipeline_parallel_degree_gt1_raises() -> None:
    config = flux_debugmodel()
    config.parallelism.pipeline_parallel_degree = 2

    with pytest.raises(ValueError, match="does not support pipeline parallelism"):
        config.__post_init__()


def test_sdc_replay_requires_strict_determinism() -> None:
    config = llama3_debugmodel()
    config.training.disable_accelerator_graphs = True
    config.sdc_replayer = SDCReplayer.Config()

    with pytest.raises(ValueError, match="debug.deterministic=True"):
        TrainingEngine.Config.__post_init__(config)

    config.debug.deterministic = True
    config.debug.deterministic_warn_only = True
    with pytest.raises(ValueError, match="deterministic_warn_only=False"):
        TrainingEngine.Config.__post_init__(config)


def test_sdc_replay_count_respects_accelerator_graph_support() -> None:
    config = llama3_debugmodel()
    config.debug.deterministic = True
    config.sdc_replayer = SDCReplayer.Config(num_replays=2)

    with _accelerator_graphs_supported(True), pytest.raises(
        ValueError, match="at most one replay"
    ):
        TrainingEngine.Config.__post_init__(config)
    with _accelerator_graphs_supported(False):
        TrainingEngine.Config.__post_init__(config)


def test_microbatch_tokens_match_activation_sharding() -> None:
    config = TrainingEngine.Config()
    config.training = TrainingConfig(num_tokens_per_microbatch_per_dp_rank=10)
    config.parallelism = ParallelismConfig(
        tensor_parallel_degree=4,
        enable_sequence_parallel=True,
    )

    with pytest.raises(ValueError, match="pipeline microbatch"):
        config.__post_init__()

    config.training.num_tokens_per_microbatch_per_dp_rank = 16
    config.__post_init__()


# CPU CI doesn't install flex_shard, which FlexShardConfig.validate_model requires
# last.
@mock.patch("torchtitan.distributed.storage_sharding.flex_shard.find_spec", mock.Mock())
def test_flex_shard_rejects_models_it_cannot_shard_or_initialize() -> None:
    # Overriding _apply_fsdp bypasses the FlexShard path, so it must raise rather
    # than silently shard with FSDP2.
    def validate(config):
        config.parallelism.storage_sharding = FlexShardConfig()
        config.training.disable_accelerator_graphs = True
        validate_model_training_config(
            config.model,
            parallelism=config.parallelism,
            training=config.training,
            debug=config.debug,
            activation_remat=config.activation_remat,
            max_num_documents=config.dataloader.max_num_documents,
            gradient_clipper=config.optim.gradient_clipper,
        )

    validate(llama3_debugmodel())
    with pytest.raises(
        ValueError,
        match=r"models that override Decoder._apply_fsdp \(DeepSeekV4Model\)",
    ):
        validate(deepseek_v4_debugmodel())

    # Without param_init, a module falls back to reset_parameters(), which would
    # give every rank the same shard.
    config = llama3_debugmodel()
    _, linear_config, _, _ = next(config.model.traverse(Linear.Config, recurse=True))
    linear_config.param_init = None
    with pytest.raises(
        ValueError, match=r"modules initialized by reset_parameters\(\)"
    ):
        validate(config)


def test_spmd_typechecking_rejects_pipeline_parallelism() -> None:
    with pytest.raises(ValueError, match="SPMD typechecking"):
        TrainingEngine.Config(
            debug=DebugConfig(spmd_typechecking=True),
            training=TrainingConfig(disable_accelerator_graphs=True),
            parallelism=ParallelismConfig(pipeline_parallel_degree=2),
        )


def test_varlen_accelerator_graphs_require_document_bound() -> None:
    config = llama3_debugmodel_varlen_attn()
    config.dataloader.max_num_documents = None

    with _accelerator_graphs_supported(True), pytest.raises(
        ValueError, match="max_num_documents is unset"
    ):
        config.__post_init__()
    with _accelerator_graphs_supported(False):
        config.__post_init__()


def test_cpu_offload_requires_distinct_dp_shard_seeds() -> None:
    with pytest.raises(ValueError, match="distinct_seed_mesh_axes"):
        TrainingEngine.Config(
            parallelism=ParallelismConfig(
                storage_sharding=FullyShardConfig(enable_cpu_offloading=True)
            ),
        )

    TrainingEngine.Config(
        parallelism=ParallelismConfig(
            storage_sharding=FullyShardConfig(enable_cpu_offloading=True)
        ),
        debug=DebugConfig(distinct_seed_mesh_axes=["pp", "dp_shard"]),
    )


@pytest.mark.parametrize(
    "degrees", [{"tensor_parallel_degree": 2}, {"context_parallel_degree": 2}]
)
def test_cpu_offload_rejects_tp_and_cp(degrees: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="identical parameter shards"):
        TrainingEngine.Config(
            parallelism=ParallelismConfig(
                storage_sharding=FullyShardConfig(enable_cpu_offloading=True), **degrees
            ),
            debug=DebugConfig(distinct_seed_mesh_axes=["pp", "dp_shard"]),
        )


def test_mtp_pipeline_parallel_requirements() -> None:
    """MTP with PP replicates tok_embeddings on the final stage. Without
    MTPGradientClipper the replica would silently drift from the canonical
    copy, and the combinations that eager MTP PP does not support are rejected."""
    from torchtitan.components.optim import GradientClipper
    from torchtitan.models.common.mtp import MTPGradientClipper
    from torchtitan.models.deepseek_v3 import build_model_config

    def validate(
        *,
        num_mtp_layers: int = 1,
        gradient_clipper: GradientClipper.Config = MTPGradientClipper.Config(),
        **parallelism_kwargs,
    ) -> None:
        parallelism = ParallelismConfig(
            pipeline_parallel_degree=2, **parallelism_kwargs
        )
        validate_model_training_config(
            build_model_config(
                "debugmodel", parallelism=parallelism, num_mtp_layers=num_mtp_layers
            ),
            parallelism=parallelism,
            training=TrainingConfig(disable_accelerator_graphs=True),
            debug=DebugConfig(),
            activation_remat=None,
            max_num_documents=None,
            gradient_clipper=gradient_clipper,
        )

    validate()
    with pytest.raises(ValueError, match="MTPGradientClipper"):
        validate(gradient_clipper=GradientClipper.Config())
    with pytest.raises(NotImplementedError, match="one MTP layer"):
        validate(num_mtp_layers=2)
    with pytest.raises(NotImplementedError, match="context parallelism"):
        validate(context_parallel_degree=2)
    with pytest.raises(NotImplementedError, match="CPU offloading"):
        validate(storage_sharding=FullyShardConfig(enable_cpu_offloading=True))

    from torchtitan.experiments.graph_trainer.configs import to_graph_trainer_config
    from torchtitan.experiments.graph_trainer.deepseek_v3.model import (
        GraphTrainerDeepSeekV3Model,
    )

    # GraphPP has its own stage split, without the final-stage replica.
    with pytest.raises(ValueError, match="GraphPP does not support MTP"):
        to_graph_trainer_config(
            deepseek_v3_debugmodel_mtp(
                parallelism=ParallelismConfig(pipeline_parallel_degree=2)
            ),
            GraphTrainerDeepSeekV3Model.Config,
        )
