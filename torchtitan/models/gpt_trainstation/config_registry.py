# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast

from torch.distributed.tensor import Shard

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    MegatronDataLoader,
)
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import (
    LRSchedulersContainer,
    OptimizersContainer,
    ParamGroupConfig,
    PowerLRSchedulersContainer,
)
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torchtitan.distributed.parallel_dims import MeshAxisName
from torchtitan.hf_datasets.text_datasets import DATASETS
from torchtitan.models.common.attention import GQAttention
from torchtitan.models.common.config_utils import (
    decoder_vocab_size,
    DEFAULT_DEBUG_MODEL_SEQ_LEN,
)
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from . import _DEBUG_MUP, model_registry
from .model import GptTrainstationModel
from .mup import build_mup_dense, mup_adamw_optimizer, MuPTrainingConfig
from .trainer import GptTrainstationTrainer


def gpt_trainstation_debugmodel(
    seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN,
) -> Trainer.Config:
    model_spec = model_registry("debugmodel", seq_len=seq_len)
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        metrics=MetricsProcessor.Config(log_freq=1),
        model_spec=model_spec,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            shuffle=False,
        ),
        optimizer=mup_adamw_optimizer(model_spec, lr=8e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=8 * model_spec.max_context_length,
            max_context_length=model_spec.max_context_length,
            steps=10,
        ),
        parallelism=ParallelismConfig(
            expert_parallel_degree=1,
        ),
        checkpoint=CheckpointManager.Config(
            interval=10,
            last_save_model_only=False,
        ),
        activation_checkpoint=SelectiveAC.Config(),
    )


def gpt_trainstation_debugmodel_varlen(
    seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN,
) -> Trainer.Config:
    config = gpt_trainstation_debugmodel(seq_len=seq_len)
    config.model_spec = model_registry(
        "debugmodel", seq_len=seq_len, attn_backend="varlen"
    )
    assert isinstance(config.dataloader, GrainDataLoader.Config)
    config.dataloader.max_num_documents = 64
    return config


def gpt_trainstation_debugmodel_megatron(
    seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN,
) -> Trainer.Config:
    """The debug model on Megatron ``.bin``/``.idx`` data, as lm-engine pretrains.

    Mirrors lm-engine's ``MegatronDataset`` config (``data_path``, ``split``,
    ``data_cache_path``, ``sequence_length``). The default data is 500 C4
    documents tokenized with the test tokenizer by
    ``scripts/data/megatron_preprocess.py``; see
    ``tests/assets/c4_test_megatron/README.md``.
    """
    config = gpt_trainstation_debugmodel(seq_len=seq_len)
    config.dataloader = MegatronDataLoader.Config(
        data_paths=["./tests/assets/c4_test_megatron/c4_test_text"],
        sequence_length=config.training.max_context_length,
        # num_samples is derived from training.steps * global batch at build.
        split="98,1,1",
        data_cache_path="./outputs/megatron-data-cache",
    )
    return config


# 128 sequences per step (512K tokens at 4096), as lm-engine's 130m recipe.
_GLOBAL_BATCH_SIZE = 1024


def _dense_pretrain(
    model_spec: ModelSpec,
    *,
    optimizer: OptimizersContainer.Config,
    lr_scheduler: LRSchedulersContainer.Config,
    microbatch_size: int,
    steps: int,
    mup: MuPTrainingConfig | None = None,
) -> Trainer.Config:
    """Pretrain a dense flavor on Megatron data.

    Launch with ``scripts/gpt_trainstation/pretrain.sh``, which passes the data
    on the command line (``--dataloader.data_paths a,b`` and optionally
    ``--dataloader.data_weights 0.7 0.3``) and downloads the tokenizer.

    With ``mup``, returns a ``GptTrainstationTrainer.Config`` so the muP settings
    and vocab size can be overridden with ``--mup.<field>`` and
    ``--vocab_size``; ``model_spec`` and ``optimizer`` must then come from
    ``build_mup_dense`` with the same ``mup``.
    """
    context_len = model_spec.max_context_length
    if mup is None:
        config_cls, extra = Trainer.Config, {}
    else:
        config_cls = GptTrainstationTrainer.Config
        extra = {"mup": mup, "vocab_size": decoder_vocab_size(model_spec)}
    return config_cls(
        **extra,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./assets/hf/deepseek-v4-d1-tokenizer-digit-split",
        metrics=MetricsProcessor.Config(log_freq=10),
        model_spec=model_spec,
        dataloader=MegatronDataLoader.Config(
            # Placeholder: set with --dataloader.data_paths (comma-separated
            # Megatron prefixes, tokenized with the tokenizer above).
            data_paths=["SET_--dataloader.data_paths"],
            sequence_length=context_len,
            split="99,1,0",
            data_cache_path="./outputs/megatron-data-cache",
        ),
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=microbatch_size * context_len,
            num_tokens_per_train_step=_GLOBAL_BATCH_SIZE * context_len,
            max_context_length=context_len,
            max_norm=1.0,
            steps=steps,
        ),
        checkpoint=CheckpointManager.Config(
            interval=500,
            last_save_model_only=True,
        ),
    )


def gpt_trainstation_130m(seq_len: int | None = None) -> Trainer.Config:
    """Dense 24-layer, ~130M non-embedding params, lm-engine's muP recipe.

    5000 steps of 512K tokens is about 2.6B tokens (~Chinchilla for 130M).
    Override the muP settings on the CLI with ``--mup.m_width``,
    ``--mup.m_emb``, ``--mup.m_residual``, ``--mup.attention_multiplier`` and
    ``--mup.lr``.
    """
    # Placeholder multipliers, meant to be overridden with --mup.*.
    mup = MuPTrainingConfig(
        m_width=_DEBUG_MUP.m_width,
        m_emb=_DEBUG_MUP.m_emb,
        m_residual=_DEBUG_MUP.m_residual,
        attention_multiplier=None,
        lr=1e-2,
    )
    model_spec, optimizer = build_mup_dense("130m", seq_len=seq_len, mup=mup)
    return _dense_pretrain(
        model_spec,
        mup=mup,
        optimizer=optimizer,
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=250,
            decay_ratio=0.1,
            decay_type="linear",
            min_lr_factor=0,
        ),
        microbatch_size=128,
        steps=2500,
    )


def gpt_trainstation_2b(seq_len: int | None = None) -> Trainer.Config:
    """Dense 32-layer, ~2.2B non-embedding params, standard parametrization.

    No muP: normal init with std 0.02 and plain AdamW at 3e-4, with linear
    warmup and a WSD-style linear decay over the last 20% of steps. 85000 steps
    of 512K tokens is about 44.6B tokens (~Chinchilla for 2.2B).

    Attention runs FlashAttention 4 through FlexAttention's FLASH backend
    (Hopper or Blackwell; needs the ``flash-attn-4`` package).
    """
    model_spec = model_registry(
        "2b", seq_len=seq_len, initializer_range=0.02, attn_backend="flex_flash"
    )
    return _dense_pretrain(
        model_spec,
        optimizer=adamw_optimizer(lr=3e-4, eps=1e-10),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2000,
            decay_ratio=0.2,
            decay_type="linear",
            min_lr_factor=0.1,
        ),
        microbatch_size=32,
        steps=85000,
    )


def gpt_trainstation_7b(seq_len: int | None = None) -> Trainer.Config:
    """Dense 32-layer, ~2.2B non-embedding params, standard parametrization.

    No muP: normal init with std 0.02 and plain AdamW at 3e-4, with linear
    warmup and a WSD-style linear decay over the last 20% of steps. 85000 steps
    of 512K tokens is about 44.6B tokens (~Chinchilla for 2.2B).

    Attention runs FlashAttention 4 through FlexAttention's FLASH backend
    (Hopper or Blackwell; needs the ``flash-attn-4`` package).
    """
    model_spec = model_registry(
        "7b", seq_len=seq_len, initializer_range=0.02, attn_backend="flex_flash"
    )
    return _dense_pretrain(
        model_spec,
        optimizer=adamw_optimizer(lr=3e-4, eps=1e-10),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2000,
            decay_ratio=0.2,
            decay_type="linear",
            min_lr_factor=0.1,
        ),
        microbatch_size=16,
        steps=85000,
    )


def adamw_optimizer(
    *, lr: float, weight_decay: float = 0.1, eps: float = 1e-8
) -> OptimizersContainer.Config:
    """AdamW without muP: one ``lr``, no weight decay on norms and biases."""
    kwargs = {"lr": lr, "betas": (0.9, 0.95), "eps": eps}
    return OptimizersContainer.Config(
        param_groups=[
            ParamGroupConfig(
                pattern=r"(?:norm\.weight|\.bias)$",
                optimizer_name="AdamW",
                optimizer_kwargs={**kwargs, "weight_decay": 0.0},
            ),
            ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs={**kwargs, "weight_decay": weight_decay},
            ),
        ],
    )


def _routed_expert_compute_layout(parallelism: ParallelismConfig) -> ComputeLayout:
    """Compute layout for stacked routed-expert weights.

    Without EP, experts are FSDP-sharded on ``dp_shard`` along the expert
    dimension. With EP, EP splits the expert dimension first and EFSDP
    repartitions each EP-local expert domain.
    """
    if parallelism.expert_parallel_degree == 1:
        return ComputeLayout(
            shardings_by_mesh_axis={MeshAxisName.DP_SHARD.value: Shard(0)},
        )
    return ComputeLayout(
        shardings_by_mesh_axis={
            MeshAxisName.EFSDP.value: Shard(0),
            MeshAxisName.EP.value: Shard(0),
        },
        shard_order_by_tensor_dim={
            0: (MeshAxisName.EP.value, MeshAxisName.EFSDP.value),
        },
    )


def dist_muon_optimizer(
    model_spec: ModelSpec,
    *,
    lr: float,
    parallelism: ParallelismConfig,
) -> OptimizersContainer.Config:
    """DistMuon on every matrix weight, AdamW on everything else.

    Dense matrices use ``Owned`` (one rank runs Newton-Schulz on the full
    matrix); routed experts use the expert-dimension layout. One bucket per
    layer, with routed experts in their own bucket since their layout differs.

    DistMuon does not support tensor parallel (TP produces ``_StridedShard``
    storage), and every PP stage must own at least one layer.
    """
    if parallelism.tensor_parallel_degree > 1:
        raise ValueError("DistMuon requires tensor_parallel_degree=1.")

    model_config = cast(GptTrainstationModel.Config, model_spec.model)
    owned = ComputeLayout(
        shardings_by_mesh_axis={MeshAxisName.DP_SHARD.value: Owned()},
    )
    per_expert = _routed_expert_compute_layout(parallelism)

    bucket_configs = []
    compute_sharding_by_fqn: dict[str, ComputeLayout] = {}
    for layer_id, layer in enumerate(model_config.layers):
        prefix = f"layers.{layer_id}"
        assert isinstance(layer.attention, GQAttention.Config)
        projections = ["qkv_linear.wqkv", "wo"]
        dense_fqns = [f"{prefix}.attention.{p}.weight" for p in projections]

        if layer.feed_forward is not None:
            dense_fqns += [f"{prefix}.feed_forward.{p}.weight" for p in ("w13", "w2")]
        routed_fqns = []
        if layer.moe is not None:
            dense_fqns.append(f"{prefix}.moe.router.gate.weight")
            if layer.moe.shared_experts is not None:
                dense_fqns += [
                    f"{prefix}.moe.shared_experts.{p}.weight" for p in ("w13", "w2")
                ]
            routed_fqns = [
                f"{prefix}.moe.routed_experts.inner_experts.{p}"
                for p in ("w1_EFD", "w2_EDF", "w3_EFD")
            ]

        compute_sharding_by_fqn.update({fqn: owned for fqn in dense_fqns})
        compute_sharding_by_fqn.update({fqn: per_expert for fqn in routed_fqns})
        bucket_configs.append(BucketConfig(name=prefix, patterns=tuple(dense_fqns)))
        if routed_fqns:
            bucket_configs.append(
                BucketConfig(
                    name=f"{prefix}.routed-experts", patterns=tuple(routed_fqns)
                )
            )

    # Muon is designed for matrix parameters; norms, embeddings and the LM head
    # stay on AdamW (Moonlight, Sec. 2.2: https://arxiv.org/abs/2502.16982).
    muon_pattern = (
        "(?:" + "|".join(fqn.replace(".", r"\.") for fqn in compute_sharding_by_fqn)
    ) + ")$"
    return OptimizersContainer.Config(
        implementation="foreach",
        param_groups=[
            ParamGroupConfig(
                pattern=muon_pattern,
                optimizer_name="DistMuon",
                optimizer_kwargs={
                    "lr": lr,
                    "weight_decay": 0.1,
                    "foreach": False,
                    "adjust_lr_fn": "match_rms_adamw",
                },
            ),
            ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs={
                    "lr": lr,
                    "betas": (0.9, 0.95),
                    "eps": 1e-8,
                    "weight_decay": 0.1,
                },
            ),
        ],
        optimizer_factory_kwargs_by_name={
            "DistMuon": {
                "bucket_configs": tuple(bucket_configs),
                "compute_sharding_by_fqn": compute_sharding_by_fqn,
            }
        },
    )
