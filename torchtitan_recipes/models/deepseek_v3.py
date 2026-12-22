# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verified DeepSeek V3 model recipes."""

from typing import cast

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    apply_transforms,
    ModelConfigTransform,
    MXFP8LinearTransform,
    NVFP4GroupedLinearTransform,
    NVFP4LinearTransform,
    TokenDispatcherTransform,
)
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.moe.token_dispatcher import HybridEPTokenDispatcher
from torchtitan.models.common.mtp import MTPGradientClipper, MTPLossWrapper
from torchtitan.models.deepseek_v3 import build_model_config, DeepSeekV3Model
from torchtitan.quantization.nvfp4 import nvfp4_bf16_tail_fqns, nvfp4_ffn_submodules
from torchtitan.trainer import Trainer

from torchtitan_recipes.dist_moe import dist_moe_runtime_config, require_dist_moe


def deepseek_v3_mxfp8_linear_transform(
    *,
    include_lm_head: bool = False,
) -> MXFP8LinearTransform:
    """Build the dense MXFP8 policy shared by eager and GraphTrainer recipes.

    KV up and FFN down projections have single-consumer inputs that no other
    operation retains for backward, so their columnwise MXFP8 representations
    replace duplicate BF16 storage. Shared-input and attention-output
    projections retain BF16 inputs. The language-model head is opt-in because
    some recipes intentionally keep logits on the high-precision path.
    """
    fqns = ["attention", "shared_experts", "feed_forward.w13", "feed_forward.w2"]
    if include_lm_head:
        fqns.append("lm_head")
    return MXFP8LinearTransform(
        fqns=fqns,
        linears_saving_inputs_for_backward_in_mxfp8=[
            "attention.inner_attention.wkv_b",
            "feed_forward.w2",
            "shared_experts.w2",
        ],
    )


def deepseek_v3_671b(seq_len: int | None = None) -> Trainer.Config:
    parallelism = ParallelismConfig(
        pipeline_parallel_schedule="Interleaved1F1B",
        expert_parallel_degree=2,
    )
    model_config = build_model_config(
        "671B",
        seq_len=seq_len,
        parallelism=parallelism,
    )
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        hf_assets_path="./assets/hf/DeepSeek-V3.1-Base",
        model=model_config,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=2.2e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2000,
                decay_ratio=0.8,
                decay_type="cosine",
                min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=4 * model_config.max_context_length,
            steps=10000,
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=DefaultActivationRematConfig(),
    )


def deepseek_v3_671b_dist_moe_bf16(seq_len: int = 4096) -> Trainer.Config:
    """Build the verified 671B BF16 Dist-MoE training recipe."""
    require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform

    config = deepseek_v3_671b(seq_len=seq_len)
    config.parallelism.data_parallel_shard_degree = 128
    config.parallelism.pipeline_parallel_degree = 4
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.parallelism.pipeline_parallel_layers_per_stage = 4
    config.parallelism.num_pp_microbatches = 120
    config.parallelism.expert_parallel_degree = 64
    config.parallelism.storage_sharding.defer_gradient_reduction = True
    config.model = build_model_config(
        "671B",
        seq_len=seq_len,
        parallelism=config.parallelism,
    )
    config.loss = CrossEntropyLoss.Config(
        global_vocab_size=decoder_vocab_size(config.model)
    )
    config.dataloader.max_num_documents = 32
    config.optim.optimizer = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*", lr=2.2e-4, moment_dtype="bfloat16")]
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = (
        config.model.max_context_length
    )
    config.training.num_tokens_per_train_step = 15360 * config.model.max_context_length
    config.training.disable_accelerator_graphs = False
    config.precision.dtype = "float32"
    config.precision.param_dtype = "bfloat16"
    config.precision.reduce_dtype = "bfloat16"
    config.activation_remat = None
    config.override.imports = [
        "torchtitan_recipes.overrides.fused_mla.fused_mla",
        "torchtitan_recipes.overrides.fused_swiglu.fused_swiglu",
    ]
    config.dist_moe_runtime = dist_moe_runtime_config(scratch_capacity_factor=4.0)
    return apply_transforms(config, [DistMoeTransform()])


def deepseek_v3_671b_dist_moe_mxfp8_config(
    seq_len: int,
    *,
    num_gpus: int,
    pp_degree: int,
    expert_parallel_degree: int,
    num_mtp_layers: int,
) -> Trainer.Config:
    """Build the untransformed 671B MXFP8 Dist-MoE system on ``num_gpus`` GPUs.

    ``deepseek_v3_671b_dist_moe_mxfp8`` and the MLPerf benchmark recipes share
    it: model, parallelism (callers choose the pipeline and expert-parallel
    degrees), precision, accelerator graphs, Dist-MoE capacity and the router
    compile region. Callers then set their data, objective and
    attention override and apply ``deepseek_v3_671b_dist_moe_mxfp8_transforms``,
    which re-validates the whole config.

    Args:
        seq_len: Tokens per row; a microbatch is one row and a step 15360 rows.
        num_gpus: Total GPUs. Each data-parallel rank runs its whole share of
            the 15360 rows as one pipeline pass, so the microbatch count is
            15360 divided by the data-parallel degree.
        pp_degree: Pipeline degree, 1 for none; the remaining GPUs form the
            data-parallel degree. With PP the model has 16 stages of four
            decoder layers: the first also holds the embedding, and the last
            keeps one decoder layer beside the head and, with MTP, the MTP
            layers and the embedding replica they read.
        expert_parallel_degree: Expert-parallel degree of the routed experts,
            within the data-parallel degree.
        num_mtp_layers: MTP depth. With MTP, the loss adds the MTP objective and
            the clipper counts the embedding replica once.
    """
    global_batch_size = 15360
    dp_degree = num_gpus // pp_degree
    if dp_degree * pp_degree != num_gpus or global_batch_size % dp_degree:
        raise ValueError(
            f"num_gpus={num_gpus} must split into pp_degree={pp_degree} times a "
            f"data-parallel degree that divides {global_batch_size} rows"
        )
    config = deepseek_v3_671b(seq_len=seq_len)
    # The pipeline fields have no effect when pp_degree is 1.
    config.parallelism = ParallelismConfig(
        data_parallel_shard_degree=dp_degree,
        expert_parallel_degree=expert_parallel_degree,
        storage_sharding=FullyShardConfig(defer_gradient_reduction=True),
        pipeline_parallel_degree=pp_degree,
        pipeline_parallel_schedule="Interleaved1F1B",
        num_pp_microbatches=global_batch_size // dp_degree,
        pipeline_parallel_max_outstanding_sends=16,
        pipeline_parallel_layers_per_stage=4,
        pipeline_parallel_first_stage_less_layers=0,
        pipeline_parallel_last_stage_less_layers=3,
    )
    model = build_model_config(
        "671B",
        seq_len=seq_len,
        parallelism=config.parallelism,
        num_mtp_layers=num_mtp_layers,
    )
    model.local_compile.regions.append("router")
    config.model = model
    loss = CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model))
    config.loss = loss
    if num_mtp_layers:
        config.loss = MTPLossWrapper.Config(loss_fn=loss)
        config.optim.gradient_clipper = MTPGradientClipper.Config()
    config.dataloader.num_mtp_layers = num_mtp_layers
    config.optim.optimizer = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*", lr=2.2e-4, moment_dtype="bfloat16")]
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = seq_len
    config.training.num_tokens_per_train_step = global_batch_size * seq_len
    config.training.disable_accelerator_graphs = False
    config.optim.enable_accelerator_graph = True
    config.precision = PrecisionConfig(
        dtype="float32", param_dtype="bfloat16", reduce_dtype="bfloat16"
    )
    config.activation_remat = None
    config.override.imports = ["torchtitan_recipes.overrides.fused_swiglu.fused_swiglu"]
    # Dist-MoE never drops tokens. Saved activations fit 1.5x balanced routing
    # per slot, and routing beyond that is recomputed within 8x scratch: learned
    # routing from the MLPerf checkpoint exceeds 4x within the first steps.
    config.dist_moe_runtime = dist_moe_runtime_config(
        scratch_capacity_factor=8.0, activation_slot_capacity_factor=1.5
    )
    return config


def deepseek_v3_671b_dist_moe_mxfp8_transforms(
    *, num_mtp_layers: int
) -> list[ModelConfigTransform]:
    """Build the MXFP8 and Dist-MoE transforms of the 671B MXFP8 Dist-MoE system.

    Routed experts run the fused Mega pipeline, which is faster than the staged
    kernels at this shape on GB300.

    Dense MXFP8 covers the head and, with MTP, ``eh_proj``, whose
    enorm/hnorm concat input has no other consumer and is saved in MXFP8.
    MXFP8 rejects selectors that match no linear, so ``eh_proj`` is listed only
    with MTP layers.
    """
    dist_moe = require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform

    mxfp8 = deepseek_v3_mxfp8_linear_transform(include_lm_head=True)
    if num_mtp_layers:
        mxfp8.fqns.append("eh_proj")
        mxfp8.linears_saving_inputs_for_backward_in_mxfp8.append("eh_proj")
    return [
        mxfp8,
        DistMoeTransform(
            expert_precision="mxfp8",
            block_scaled_config=dist_moe.BlockScaledConfig(
                pipeline="mega", fast_math=True
            ),
        ),
    ]


def deepseek_v3_671b_dist_moe_mxfp8(
    seq_len: int = 4096, *, num_mtp_layers: int = 1
) -> Trainer.Config:
    """Build the 671B MXFP8 Dist-MoE training recipe.

    PP4/VPP4/DP64/EP64 on 256 GPUs, on packed C4 with up to 32 documents of
    attention metadata per row.

    Args:
        seq_len: Tokens per row.
        num_mtp_layers: MTP depth; 0 for GraphTrainer, which has no MTP support.
    """
    config = deepseek_v3_671b_dist_moe_mxfp8_config(
        seq_len,
        num_gpus=256,
        pp_degree=4,
        expert_parallel_degree=64,
        num_mtp_layers=num_mtp_layers,
    )
    config.dataloader.max_num_documents = 32
    config.override.imports.insert(
        0, "torchtitan_recipes.overrides.fused_mla.fused_mla"
    )
    return apply_transforms(
        config,
        deepseek_v3_671b_dist_moe_mxfp8_transforms(num_mtp_layers=num_mtp_layers),
    )


def deepseek_v3_671b_nvfp4_ffn_mxfp8_attn(
    bf16_tail_fraction: float = 0.0, *, seq_len: int | None = None
) -> Trainer.Config:
    config = deepseek_v3_671b(seq_len=seq_len)
    model_config = cast(DeepSeekV3Model.Config, config.model)
    layer_fqns = nvfp4_bf16_tail_fqns(len(model_config.layers), bf16_tail_fraction)
    config = apply_transforms(
        config,
        [
            NVFP4LinearTransform(
                fqns=[
                    f"{layer}{submodule}"
                    for layer in layer_fqns
                    for submodule in nvfp4_ffn_submodules(model_config.layers)
                ],
            ),
            NVFP4GroupedLinearTransform(fqns=layer_fqns),
            MXFP8LinearTransform(fqns=["attention.wq", "attention.wo"]),
            TokenDispatcherTransform(
                dispatcher=HybridEPTokenDispatcher,
                # Each EP rank dispatches one CP x TP shard of a microbatch.
                num_max_tokens_per_rank=(
                    config.training.num_tokens_per_microbatch_per_dp_rank
                    // (
                        config.parallelism.context_parallel_degree
                        * config.parallelism.tensor_parallel_degree
                    )
                ),
                kwargs={"non_blocking_capacity_factor": 0.03125, "pad_multiple": 128},
            ),
        ],
    )
    config.model.local_compile.regions = ["loss"]
    return config
