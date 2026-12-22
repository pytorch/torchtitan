# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4.1 Flash configurations for training and distributed tests."""

import re
from dataclasses import replace
from typing import Literal

import torch
from torch.distributed.tensor import Shard

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    DistMuon,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
    SinkhornMomentum,
)
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms, LoRATransform
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.deepseek_v4_1 import build_model_config, DeepSeekV41Model
from torchtitan.models.deepseek_v4_1.dspark import DSparkLoss
from torchtitan.models.deepseek_v4_1.model import DeepSeekV41MultimodalModel
from torchtitan.observability.metrics import MetricsProcessor, TensorBoardLogger
from torchtitan.trainer import Trainer

from torchtitan_recipes.tests.models.deepseek_v4 import DEEPSEEK_V4_NS_COEFFICIENTS


# DistMuon's ``match_rms_adamw`` scales updates to RMS 0.2
# (``_adjust_muon_learning_rate`` in torchtitan/distributed/flex_shard/
# dist_muon.py); the V4.1 report uses 0.18 (Section 4.2.2). Muon applies weight
# decay with the unscaled lr, so dividing it by the same factor keeps the
# report's decoupled decay of 0.1.
_MUON_LR_FACTOR = 0.18 / 0.2


def deepseek_v4_1_optimizer(
    model_config: DeepSeekV41Model.Config,
    *,
    parallelism: ParallelismConfig,
    lr: float,
) -> OptimizersContainer.Config:
    """The V4.1 report's optimizers (Sections 2.5 and 4.2.2).

    Muon updates the linear weights, including the ViT and its vision-language
    projector, with momentum 0.95 and Nesterov. It splits query projections, and
    the ViT's key projections, by head (head-wise Muon). AdamW updates the norm
    weights with decay, including Engram's ``q_weight``/``k_weight`` (the gains
    of its query and key RMSNorms), and the biases and scaling factors without.
    Sinkhorn-balanced momentum updates the token and image marker embeddings,
    the Engram tables (at 5x the learning rate) and the LM head.

    Requires ``tensor_parallel_degree=1`` and ``pipeline_parallel_degree=1``
    (see the error below).
    """
    if (
        parallelism.tensor_parallel_degree > 1
        or parallelism.pipeline_parallel_degree > 1
    ):
        raise ValueError(
            "deepseek_v4_1_optimizer requires tensor_parallel_degree=1 and "
            "pipeline_parallel_degree=1: its DistMuon layouts do not declare the "
            "tp axis, and on pipeline stages without the embeddings or LM head "
            "its Sinkhorn groups would match no parameters."
        )
    owned = ComputeLayout(
        shardings_by_mesh_axis={"dp_shard": Owned()}, compute_dtype=torch.bfloat16
    )

    def blocks(*sizes: int) -> ComputeLayout:
        return ComputeLayout(
            shardings_by_mesh_axis={"dp_shard": BlockShard(dim=0, block_sizes=sizes)},
            compute_dtype=torch.bfloat16,
        )

    # One Newton-Schulz problem per stacked matrix or expert.
    per_matrix = ComputeLayout(
        shardings_by_mesh_axis={"dp_shard": Shard(0)}, compute_dtype=torch.bfloat16
    )
    per_expert = ComputeLayout(
        shardings_by_mesh_axis={
            "dp_shard": Shard(0),
            "dp_shard_cp": Shard(0),
            "ep": Shard(0),
            "edp_shard": Shard(0),
        },
        shard_order_by_tensor_dim={0: ("ep", "edp_shard")},
        compute_dtype=torch.bfloat16,
    )

    def layer_layouts(layer_id: int) -> dict[str, ComputeLayout]:
        layer = model_config.layers[layer_id]
        attention, hc = layer.attention, model_config.hc_mult
        layouts = {
            "attention.wq_a": owned,
            "attention.wq_b": blocks(attention.head_dim),
            "attention.wkv": owned,
            "attention.wo_a": blocks(attention.o_lora_rank),
            "attention.wo_b": owned,
            "feed_forward.router.gate": owned,
            "feed_forward.shared_experts.w13": per_matrix,
            "feed_forward.shared_experts.w2": owned,
            "feed_forward.routed_experts.w13": per_expert,
            "feed_forward.routed_experts.w2": per_expert,
        }
        if attention.compressor is not None:
            layouts["attention.compressor.wkv"] = owned
            if attention.compressor.wgate is not None:
                layouts["attention.compressor.wgate"] = owned
        if (indexer := attention.indexer) is not None:
            layouts["attention.indexer.wq_b"] = blocks(indexer.head_dim)
            layouts["attention.indexer.weights_proj"] = owned
            if indexer.wk is not None:
                layouts["attention.indexer.wk"] = owned
        if layer.engram is not None:
            # hc_mult key projections, then the value projection.
            layouts["engram.wkv"] = blocks(layer.engram.dim)
        fqns = {f"layers.{layer_id}.{name}.weight": l for name, l in layouts.items()}
        for module in ("hc_attn", "hc_ffn"):
            fqns[f"layers.{layer_id}.{module}.hc_fn"] = blocks(hc, hc, hc * hc)
        return fqns

    layer_layouts_list = [layer_layouts(i) for i in range(len(model_config.layers))]
    # Keep layer 0 separate and pair later layers, as for DeepSeek V4.
    bucket_layer_ids = [(0,)] + [
        tuple(range(first, min(first + 2, len(layer_layouts_list))))
        for first in range(1, len(layer_layouts_list), 2)
    ]
    bucket_configs = []
    for layer_ids in bucket_layer_ids:
        name = "layers." + "-".join(map(str, layer_ids))
        layouts = {
            fqn: layout
            for i in layer_ids
            for fqn, layout in layer_layouts_list[i].items()
        }
        bucket_configs.append(
            BucketConfig(
                name=name,
                patterns=tuple(f for f, l in layouts.items() if l is not per_expert),
            )
        )
        bucket_configs.append(
            BucketConfig(
                name=f"{name}.routed-experts",
                patterns=tuple(f for f, l in layouts.items() if l is per_expert),
            )
        )
    compute_sharding_by_fqn = {
        fqn: layout for layouts in layer_layouts_list for fqn, layout in layouts.items()
    }
    if isinstance(model_config, DeepSeekV41MultimodalModel.Config):
        # The ViT, whose patch embedding is a linear layer for Muon, and the
        # vision-language projector (aligner).
        vision_layouts = {
            "vision.patch_embed.weight": owned,
            "vision.aligner.w1.weight": owned,
            "vision.aligner.w2.weight": owned,
        }
        for i, layer in enumerate(model_config.vision.layers):
            head_dim = layer.attn.dim // layer.attn.num_heads
            prefix = f"vision.layers.{i}"
            vision_layouts |= {
                f"{prefix}.attn.wq.weight": blocks(head_dim),
                f"{prefix}.attn.wk.weight": blocks(head_dim),
                f"{prefix}.attn.wv.weight": owned,
                f"{prefix}.attn.proj.weight": owned,
                f"{prefix}.mlp.w13.weight": per_matrix,
                f"{prefix}.mlp.w2.weight": owned,
            }
        bucket_configs.append(
            BucketConfig(name="vision", patterns=tuple(vision_layouts))
        )
        compute_sharding_by_fqn |= vision_layouts
    muon_pattern = "^(?:" + "|".join(map(re.escape, compute_sharding_by_fqn)) + ")$"
    adamw = dict(eps=1e-20)
    return OptimizersContainer.Config(
        optimizers=[
            DistMuon.Config(
                pattern=muon_pattern,
                bucket_configs=tuple(bucket_configs),
                compute_sharding_by_fqn=compute_sharding_by_fqn,
                lr=lr * _MUON_LR_FACTOR,
                weight_decay=0.1 / _MUON_LR_FACTOR,
                adjust_lr_fn="match_rms_adamw",
                ns_steps=len(DEEPSEEK_V4_NS_COEFFICIENTS),
                # The V4.1 report (Section 2.5) builds on V4's hybrid schedule.
                ns_coefficients=DEEPSEEK_V4_NS_COEFFICIENTS,
            ),
            # Biases and scaling factors take no weight decay.
            AdamW.Config(
                pattern=r"\.(?:bias|hc_base|hc_scale|attn_sink\.weight)$",
                lr=lr,
                weight_decay=0.0,
                **adamw,
            ),
            SinkhornMomentum.Config(pattern=r"\.engram\.embed\.weight$", lr=5 * lr),
            SinkhornMomentum.Config(
                pattern=r"^(?:tok_embeddings|image_embeddings|lm_head)\.weight$", lr=lr
            ),
            # Norm weights.
            AdamW.Config(pattern=r".*", lr=lr, weight_decay=0.1, **adamw),
        ],
    )


def deepseek_v4_1_debugmodel(
    seq_len: int = 128,
    *,
    parallelism: ParallelismConfig | None = None,
    attention_backend: Literal["fused", "reference"] = "fused",
) -> Trainer.Config:
    if parallelism is None:
        parallelism = ParallelismConfig()
    model_config = replace(
        build_model_config(
            "debugmodel",
            seq_len=seq_len,
            parallelism=parallelism,
            attention_backend=attention_backend,
        ),
        local_compile=LocalCompileConfig(regions=[]),
    )
    return Trainer.Config(
        model=model_config,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            )
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            max_num_documents=16,
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            steps=10,
            # The stock all-to-all EP dispatcher and the reference attention
            # backend sync with the CPU, so they cannot run under accelerator
            # graphs.
            disable_accelerator_graphs=(
                parallelism.expert_parallel_degree > 1
                or attention_backend == "reference"
            ),
        ),
        debug=DebugConfig(
            seed=42,
            deterministic=True,
            # TODO: Enable once the SPMD checker accepts torch_remat's identity
            # view of the empty shared-state tensors that sliding-window-only
            # blocks pass on (e.g. ``[T, 0]`` selections).
            spmd_typechecking=False,
        ),
        parallelism=parallelism,
        metrics=MetricsProcessor.Config(
            loggers=[TensorBoardLogger.Config()],
            log_freq=1,
        ),
        checkpointer=None,
    )


def deepseek_v4_1_debugmodel_fsdp2() -> Trainer.Config:
    """FSDP2 with the report's optimizers, forward and backward in one accelerator graph."""
    config = deepseek_v4_1_debugmodel(
        parallelism=ParallelismConfig(data_parallel_shard_degree=2)
    )
    config.optim.optimizer = deepseek_v4_1_optimizer(
        config.model, parallelism=config.parallelism, lr=8e-4
    )
    return config


def deepseek_v4_1_debugmodel_fsdp2_ep2() -> Trainer.Config:
    """FSDP2 + EP2 with the report's Muon and AdamW split."""
    config = deepseek_v4_1_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
        )
    )
    config.optim.optimizer = deepseek_v4_1_optimizer(
        config.model, parallelism=config.parallelism, lr=8e-4
    )
    return config


def deepseek_v4_1_debugmodel_fsdp2_tp2_pp2_ep2() -> Trainer.Config:
    """FSDP2, TP2 with SP, EP2, and interleaved 1F1B over four virtual stages."""
    return deepseek_v4_1_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            tensor_parallel_degree=2,
            pipeline_parallel_degree=2,
            pipeline_parallel_layers_per_stage=3,
            pipeline_parallel_first_stage_less_layers=0,
            pipeline_parallel_last_stage_less_layers=0,
            pipeline_parallel_schedule="Interleaved1F1B",
            num_pp_microbatches=4,
            expert_parallel_degree=2,
        )
    )


def deepseek_v4_1_debugmodel_dspark_fsdp2_ep2() -> Trainer.Config:
    """Train the DSpark drafter on the frozen backbone with FSDP2 and EP2.

    Only ``mtp_layers`` train; the main cross entropy is logged as a metric.
    """
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=2,
        expert_parallel_degree=2,
    )
    config = deepseek_v4_1_debugmodel(parallelism=parallelism)
    config.model = replace(
        build_model_config("debugmodel_dspark", seq_len=128, parallelism=parallelism),
        local_compile=LocalCompileConfig(regions=[]),
    )
    config.loss = DSparkLoss.Config()
    # One label depth per draft position.
    config.dataloader.num_mtp_layers = config.model.dspark_block_size
    return apply_transforms(
        config, [LoRATransform(target_modules=[], trainable_modules=["mtp_layers"])]
    )
