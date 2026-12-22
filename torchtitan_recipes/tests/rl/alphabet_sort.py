# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Debug-model, CI and unverified recipes for the alphabet-sort example.

These configurations exercise RL code paths in CI with small debug models or
test-only overrides, or wait for convergence runs before they move to the verified
recipes. They are not recommendations for production training; verified recipes live
in ``torchtitan_recipes.rl.alphabet_sort``.
"""

import dataclasses
import os

from renderers import Qwen3RendererConfig

from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.renderer import from_renderers
from torchtitan.config import DebugConfig, OverrideConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    apply_transforms,
    ContextParallelTransform,
    TokenDispatcherTransform,
)
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.attention.cp_attention import UlyssesVarlenInnerAttention
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher
from torchtitan.models.deepseek_v3 import (
    build_model_config as build_deepseek_v3_model_config,
)
from torchtitan.models.gpt_oss import build_model_config as build_gpt_oss_model_config
from torchtitan.models.inkling2 import build_model_config as build_inkling2_model_config
from torchtitan.models.kimi_k3 import build_model_config as build_kimi_k3_model_config
from torchtitan.models.qwen3 import build_model_config

from torchtitan.observability.metrics import WandBLogger
from torchtitan.rl.controller.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.generator.vllm.config import VLLMCudaGraphConfig
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.trainer.losses import (
    CISPOLoss,
    DPPOLoss,
    GRPOLoss,
    IcePopLoss,
    ScoreCentering,
)
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder

from torchtitan_recipes.rl.alphabet_sort import (
    _alphabet_sort_rollouter_config,
    _BATCH_INVARIANT_DEBUG,
    _qwen3_5_rl_model_configs,
    rl_grpo_qwen3_0_6b_varlen,
    rl_grpo_qwen3_0_6b_varlen_batch_invariant,
    rl_grpo_qwen3_0_6b_varlen_no_compile,
)

from torchtitan_recipes.rl.model_configs import build_rl_model_configs


def rl_grpo_qwen3_0_6b_varlen_checkpoint_test(
    *, seq_len: int = 2048
) -> Controller.Config:
    config = rl_grpo_qwen3_0_6b_varlen(seq_len=seq_len)
    assert config.trainer.checkpointer is not None
    config.trainer.checkpointer.interval = 2
    config.trainer.optim.lr_scheduler.total_steps = 4
    return config


def rl_dppo_qwen3_0_6b_varlen(*, seq_len: int = 2048) -> Controller.Config:
    """``rl_grpo_qwen3_0_6b_varlen`` with ``DPPOLoss`` (6 GPUs: 4 gen + 2 train)."""
    config = rl_grpo_qwen3_0_6b_varlen(seq_len=seq_len)
    config.trainer.loss.loss_fn = DPPOLoss.Config(
        global_vocab_size=config.trainer.loss.loss_fn.global_vocab_size
    )
    return config


def rl_cispo_qwen3_0_6b_varlen(*, seq_len: int = 2048) -> Controller.Config:
    """``rl_grpo_qwen3_0_6b_varlen`` with truncated-IS REINFORCE (``CISPOLoss``) (6 GPUs:
    4 gen + 2 train)."""
    config = rl_grpo_qwen3_0_6b_varlen(seq_len=seq_len)
    config.trainer.loss.loss_fn = CISPOLoss.Config(
        global_vocab_size=config.trainer.loss.loss_fn.global_vocab_size
    )
    return config


def rl_icepop_qwen3_0_6b_varlen(*, seq_len: int = 2048) -> Controller.Config:
    """``rl_grpo_qwen3_0_6b_varlen`` with masked-IS REINFORCE (``IcePopLoss``) (6 GPUs:
    4 gen + 2 train)."""
    config = rl_grpo_qwen3_0_6b_varlen(seq_len=seq_len)
    config.trainer.loss.loss_fn = IcePopLoss.Config(
        global_vocab_size=config.trainer.loss.loss_fn.global_vocab_size
    )
    return config


def rl_cispo_score_centering_qwen3_0_6b_varlen(
    *, seq_len: int = 2048
) -> Controller.Config:
    """``rl_cispo_qwen3_0_6b_varlen`` with score centering: arXiv 2609.20807's TIS + SC
    (6 GPUs: 4 gen + 2 train)."""
    config = rl_cispo_qwen3_0_6b_varlen(seq_len=seq_len)
    config.trainer.loss.loss_fn = dataclasses.replace(
        config.trainer.loss.loss_fn, score_centering=ScoreCentering.Config()
    )
    return config


def rl_icepop_score_centering_qwen3_0_6b_varlen(
    *, seq_len: int = 2048
) -> Controller.Config:
    """``rl_icepop_qwen3_0_6b_varlen`` with score centering: arXiv 2609.20807's masked IS + SC
    (6 GPUs: 4 gen + 2 train)."""
    config = rl_icepop_qwen3_0_6b_varlen(seq_len=seq_len)
    config.trainer.loss.loss_fn = dataclasses.replace(
        config.trainer.loss.loss_fn, score_centering=ScoreCentering.Config()
    )
    return config


def rl_dppo_score_centering_qwen3_0_6b_varlen(
    *, seq_len: int = 2048
) -> Controller.Config:
    """``rl_dppo_qwen3_0_6b_varlen`` with score centering (6 GPUs: 4 gen + 2 train)."""
    config = rl_dppo_qwen3_0_6b_varlen(seq_len=seq_len)
    config.trainer.loss.loss_fn = dataclasses.replace(
        config.trainer.loss.loss_fn, score_centering=ScoreCentering.Config()
    )
    return config


def rl_cispo_score_centering_qwen3_0_6b_varlen_top_p(
    *, seq_len: int = 2048
) -> Controller.Config:
    """``rl_cispo_score_centering_qwen3_0_6b_varlen`` sampling with top-k 64 and top-p 0.95: the
    loss replays each token's kept set, and score centering centers over it (6 GPUs: 4 gen +
    2 train)."""
    config = rl_cispo_score_centering_qwen3_0_6b_varlen(seq_len=seq_len)
    config.generator.sampling = dataclasses.replace(
        config.generator.sampling, top_k=64, top_p=0.95
    )
    # The head is each token's kept set.
    config.trainer.loss.loss_fn.score_centering = ScoreCentering.Config(
        num_topk_logprobs=None
    )
    return config


def rl_cispo_score_centering_qwen3_0_6b_varlen_sglang_top_p(
    *, seq_len: int = 2048
) -> Controller.Config:
    """``rl_cispo_score_centering_qwen3_0_6b_varlen_top_p`` on the SGLang engine (6 GPUs: 4 gen
    + 2 train)."""
    # Imported here so the other recipes do not depend on SGLang.
    from torchtitan.rl.generator.sglang.engine import SGLangEngine

    config = rl_cispo_score_centering_qwen3_0_6b_varlen_top_p(seq_len=seq_len)
    config.generator.engine = SGLangEngine.Config()
    return config


def rl_grpo_gpt_oss_debug_varlen(*, seq_len: int = 2048) -> Controller.Config:
    """Small GPT-OSS debug config (random init) to exercise the full RL loop."""
    num_samples_per_prompt = 8
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=1,
        tensor_parallel_degree=2,
        expert_parallel_degree=2,
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=1,
        tensor_parallel_degree=4,
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_gpt_oss_model_config,
        "debugmodel",
        seq_len=seq_len,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    return Controller.Config(
        hf_assets_path="tests/assets/tokenizer",
        async_loop=AsyncLoopConfig(
            num_training_steps=3,
            num_prompts_per_train_step=5,
            num_samples_per_prompt=num_samples_per_prompt,
            validation=ValidationConfig(steps=20),
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False,
                ),
            ),
        ),
        rollouter=_alphabet_sort_rollouter_config(max_rollout_tokens=seq_len),
        # Debug tokenizer (vocab 2048, matches debugmodel); the gpt_oss renderer
        # needs gpt-oss special tokens absent here, so use the qwen3 renderer
        # like the other debug configs.
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[WandBLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=2e-6)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=2,
                    decay_type="linear",
                ),
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=None,
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model)
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            parallelism=generator_parallelism,
            checkpointer=None,
            sampling=SamplingConfig(
                temperature=0.8,
                max_tokens=50,
            ),
        ),
    )


def rl_grpo_gpt_oss_debug_varlen_no_compile(
    *, seq_len: int = 2048
) -> Controller.Config:
    config = rl_grpo_gpt_oss_debug_varlen(seq_len=seq_len)
    for model_config in (config.trainer.model, config.generator.model):
        model_config.local_compile.regions = []
    return config


def rl_grpo_gpt_oss_debug_varlen_batch_invariant() -> Controller.Config:
    """Small GPT-OSS debug config in deterministic + batch-invariant mode.

    Trainer keeps fp32 master weights; FSDP mixed precision
    (precision.param_dtype="bfloat16", the default) casts them to bf16 for the
    forward (even at data_parallel_shard_degree=1), matching the bf16 generator.
    """
    batch_invariant_config = DebugConfig(batch_invariant=True, deterministic=True)
    num_samples_per_prompt = 8
    seq_len = 2048
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=1,
        tensor_parallel_degree=2,
        expert_parallel_degree=2,
        enable_sequence_parallel=False,
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=1,
        # Must match the trainer's TP for bitwise parity: a different TP
        # degree changes reduction order / sharding in the parallel
        # matmuls and attention, which batch-invariant ops do not undo.
        tensor_parallel_degree=2,
        expert_parallel_degree=2,
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_gpt_oss_model_config,
        "debugmodel",
        seq_len=seq_len,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    # Local compile regions do not support batch-invariant mode.
    for model_config in (trainer_model, generator_model):
        model_config.local_compile.regions = []
    return Controller.Config(
        hf_assets_path="tests/assets/tokenizer",
        async_loop=AsyncLoopConfig(
            num_training_steps=3,
            # Batch invariance: strict on-policy so trainer/generator logprobs
            # stay bitwise-identical every step.
            target_offpolicy_steps=0,
            num_prompts_per_train_step=5,
            num_samples_per_prompt=num_samples_per_prompt,
            validation=ValidationConfig(steps=20),
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False,
                ),
            ),
        ),
        rollouter=_alphabet_sort_rollouter_config(max_rollout_tokens=seq_len),
        # Debug tokenizer (vocab 2048, matches debugmodel); the gpt_oss renderer
        # needs gpt-oss special tokens absent here, so use the qwen3 renderer
        # like the other debug configs.
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[WandBLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=2e-6)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=2,
                    decay_type="linear",
                ),
            ),
            # fp32 master weights; FSDP mixed precision casts to bf16 for the
            # forward (precision.param_dtype="bfloat16" is the default).
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=None,
            debug=batch_invariant_config,
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model)
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            parallelism=generator_parallelism,
            # TODO: use FULL CUDA graphs once a CUDA-graph-compatible
            # distributed MoE token dispatcher is enabled for GPT-OSS.
            engine=VLLMEngine.Config(cuda_graph=VLLMCudaGraphConfig(mode="NONE")),
            checkpointer=None,
            sampling=SamplingConfig(
                temperature=0.8,
                max_tokens=50,
            ),
            debug=batch_invariant_config,
            reset_kv_cache_on_model_state_dict_load=True,
        ),
    )


def rl_grpo_qwen3_moe_debug_varlen() -> Controller.Config:
    """Debug MoE config with EP+TP on generator (8 GPUs: 4 gen + 4 train).

    Trainer uses data_parallel_shard_degree=2 as FSDP degree and TP=2.
    Generator uses data_parallel_degree=2 (vLLM pure DP), with TP=2.
    MoE layers use EP=4.
    """
    num_samples_per_prompt = 8
    seq_len = 2048
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=2,
        tensor_parallel_degree=2,
        data_parallel_replicate_degree=1,
        expert_parallel_degree=4,
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=2,
        tensor_parallel_degree=2,
        expert_parallel_degree=4,
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        "debugmodel_moe",
        seq_len=seq_len,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    return Controller.Config(
        hf_assets_path="tests/assets/tokenizer",
        async_loop=AsyncLoopConfig(
            num_training_steps=5,
            num_prompts_per_train_step=8,
            num_samples_per_prompt=num_samples_per_prompt,
            validation=ValidationConfig(steps=20),
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False,
                ),
            ),
        ),
        rollouter=_alphabet_sort_rollouter_config(max_rollout_tokens=seq_len),
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[WandBLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=2,
                    decay_type="linear",
                ),
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=None,
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model)
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            # Disable torch.compile + CUDA graph capture: the EP all-to-all
            # path issues an unpinned D2H copy of split sizes that the
            # piecewise/full graph capture rejects.
            engine=VLLMEngine.Config(cuda_graph=VLLMCudaGraphConfig(mode="NONE")),
            parallelism=generator_parallelism,
            checkpointer=None,
            sampling=SamplingConfig(
                temperature=1.0,
                max_tokens=50,
            ),
        ),
    )


def rl_grpo_qwen3_moe_debug_deepep() -> Controller.Config:
    """Debug MoE config on the DeepEP v2 backend with a CUDA-graph-capturable generator
    (8 GPUs: 4 gen + 4 train).

    Same EP/TP/DP layout as ``rl_grpo_qwen3_moe_debug_varlen`` (trainer FSDP=2/TP=2/EP=4,
    generator DP=2/TP=2/EP=4), but the MoE uses the DeepEP v2 comm backend. Unlike the
    standard all-to-all -- whose unpinned D2H split-size copy blocks CUDA graph capture, so
    that config disables it -- DeepEP v2's inference dispatch is a static, host-sync-free
    EXPAND layout, so this generator enables CUDA graph capture.

    Each role transforms its own model: the trainer keeps the compact, host-synced,
    backward-able DeepEP path, while the generator uses the CUDA-graph-compatible EXPAND
    layout. The ``fused_swiglu`` override applies to both models.
    """
    config = rl_grpo_qwen3_moe_debug_varlen()
    config.override = OverrideConfig(
        imports=["torchtitan_recipes.overrides.fused_swiglu.fused_swiglu"]
    )
    config.generator.engine.cuda_graph = VLLMCudaGraphConfig(mode="FULL")
    # vLLM's per-step token budget; it sizes the generator's DeepEP buffers.
    max_num_batched_tokens = 2048
    config.generator.max_num_batched_tokens = max_num_batched_tokens
    config.trainer = apply_transforms(
        config.trainer,
        [
            TokenDispatcherTransform(
                dispatcher=DeepEPTokenDispatcher,
                # Each EP rank dispatches one CP x TP shard of a microbatch.
                num_max_tokens_per_rank=(
                    config.trainer.training.num_tokens_per_microbatch_per_dp_rank
                    // (
                        config.trainer.parallelism.context_parallel_degree
                        * config.trainer.parallelism.tensor_parallel_degree
                    )
                ),
            )
        ],
    )
    config.generator = apply_transforms(
        config.generator,
        [
            TokenDispatcherTransform(
                dispatcher=DeepEPTokenDispatcher,
                # vLLM shards each engine step's token budget across TP ranks.
                num_max_tokens_per_rank=(
                    max_num_batched_tokens
                    // config.generator.parallelism.tensor_parallel_degree
                ),
                kwargs={"cuda_graph_compatible": True},
            )
        ],
    )
    return config


def rl_grpo_qwen3_moe_debug_varlen_batch_invariant(
    *, seq_len: int = 2048
) -> Controller.Config:
    """Batch-invariant MoE EP config for bitwise parity testing (8 GPUs).

    Trainer uses data_parallel_shard_degree=2 as FSDP degree and TP=2.
    Generator uses data_parallel_degree=2 (vLLM pure DP), with TP=2.
    MoE layers use EP=4.

    Parity: trainer FSDP2 TP2 EP4 matches generator DP2 TP2 EP4 bitwise
    (verified ``bit_wise/logprob_diff/max == 0``). The trainer holds fp32 master
    weights; FSDP mixed precision (``precision.param_dtype ==
    "bfloat16"``, the default) all-gathers the full params in bf16 before the
    forward, so the forward is numerically identical to the generator's
    replicated bf16 dense DP.

    """
    num_samples_per_prompt = 8
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=2,
        tensor_parallel_degree=2,
        data_parallel_replicate_degree=1,
        expert_parallel_degree=4,
        enable_sequence_parallel=False,
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=2,
        tensor_parallel_degree=2,
        expert_parallel_degree=4,
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        "debugmodel_moe",
        seq_len=seq_len,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    # Local compile regions do not support batch-invariant mode.
    for model_config in (trainer_model, generator_model):
        model_config.local_compile.regions = []
    return Controller.Config(
        hf_assets_path="tests/assets/tokenizer",
        async_loop=AsyncLoopConfig(
            num_training_steps=10,
            # Batch invariance: strict on-policy so trainer/generator logprobs
            # stay bitwise-identical every step.
            target_offpolicy_steps=0,
            num_prompts_per_train_step=8,
            num_samples_per_prompt=num_samples_per_prompt,
            validation=ValidationConfig(steps=20),
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False,
                ),
            ),
        ),
        rollouter=_alphabet_sort_rollouter_config(max_rollout_tokens=seq_len),
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[WandBLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=2,
                    decay_type="linear",
                ),
            ),
            # fp32 master weights; FSDP mixed precision casts to bf16 for the
            # forward (precision.param_dtype="bfloat16" is the default).
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=None,
            debug=_BATCH_INVARIANT_DEBUG,
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model)
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            engine=VLLMEngine.Config(cuda_graph=VLLMCudaGraphConfig(mode="NONE")),
            parallelism=generator_parallelism,
            checkpointer=None,
            sampling=SamplingConfig(
                temperature=1.0,
                max_tokens=50,
            ),
            debug=_BATCH_INVARIANT_DEBUG,
            reset_kv_cache_on_model_state_dict_load=True,
        ),
    )


def rl_grpo_qwen3_5_debug_varlen(*, seq_len: int = 2048) -> Controller.Config:
    """Random-init Qwen3.5 GRPO config for CI."""
    num_samples_per_prompt = 8
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=2,
        tensor_parallel_degree=2,
        enable_sequence_parallel=True,
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=1,
        tensor_parallel_degree=2,
    )
    trainer_model, generator_model = _qwen3_5_rl_model_configs(
        "debugmodel",
        seq_len=seq_len,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    return Controller.Config(
        hf_assets_path="tests/assets/tokenizer",
        async_loop=AsyncLoopConfig(
            num_training_steps=5,
            num_prompts_per_train_step=8,
            num_samples_per_prompt=num_samples_per_prompt,
            validation=ValidationConfig(steps=20),
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False,
                ),
            ),
        ),
        rollouter=_alphabet_sort_rollouter_config(max_rollout_tokens=seq_len),
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[WandBLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=1e-6)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=0,
                    min_lr_factor=1.0,
                ),
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=None,  # random-init weights
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model)
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            # vLLM models FULL-graph capture warmup as one sequence, so keep
            # its synthetic sequence within the GDN model's context length.
            max_num_batched_tokens=seq_len,
            engine=VLLMEngine.Config(cuda_graph=VLLMCudaGraphConfig(mode="FULL")),
            parallelism=generator_parallelism,
            checkpointer=None,
            sampling=SamplingConfig(
                temperature=0.8,
                max_tokens=256,
            ),
        ),
    )


def rl_grpo_qwen3_5_debug_varlen_batch_invariant(
    *, seq_len: int = 2048
) -> Controller.Config:
    """On-policy, batch-invariant Qwen3.5 GRPO config for CI."""
    config = rl_grpo_qwen3_5_debug_varlen(seq_len=seq_len)
    config.async_loop = dataclasses.replace(config.async_loop, target_offpolicy_steps=0)
    config.trainer = dataclasses.replace(
        config.trainer,
        debug=_BATCH_INVARIANT_DEBUG,
        parallelism=dataclasses.replace(
            config.trainer.parallelism,
            enable_sequence_parallel=False,
        ),
    )
    config.generator = dataclasses.replace(
        config.generator,
        debug=_BATCH_INVARIANT_DEBUG,
        reset_kv_cache_on_model_state_dict_load=True,
    )
    config.trainer.model, config.generator.model = _qwen3_5_rl_model_configs(
        "debugmodel",
        seq_len=seq_len,
        trainer_parallelism=config.trainer.parallelism,
        generator_parallelism=config.generator.parallelism,
    )
    # Local compile regions do not support batch-invariant mode.
    for model_config in (config.trainer.model, config.generator.model):
        model_config.local_compile.regions = []
    return config


def _kimi_k3_rl_model_configs(
    flavor: str,
    *,
    seq_len: int,
    attn_backend: str = "varlen",
    trainer_parallelism: ParallelismConfig,
    generator_parallelism: InferenceParallelismConfig,
) -> tuple[Decoder.Config, Decoder.Config]:
    """Kimi K3 ``(trainer, generator)`` model configs for RL, with the lm_head
    fp32 cast always on and no local compile regions."""
    trainer_model, generator_model = build_rl_model_configs(
        build_kimi_k3_model_config,
        flavor,
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
        seq_len=seq_len,
        attn_backend=attn_backend,
    )
    for model_config in (trainer_model, generator_model):
        model_config.local_compile.regions = []
    return trainer_model, generator_model


def rl_grpo_kimi_k3_debug_varlen(*, seq_len: int = 2048) -> Controller.Config:
    """Random-init Kimi K3 GRPO config for Blackwell integration testing."""
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=2,
        tensor_parallel_degree=1,
        storage_sharding=FullyShardConfig(defer_gradient_reduction=True),
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=1,
        tensor_parallel_degree=1,
    )
    trainer_model, generator_model = _kimi_k3_rl_model_configs(
        "debugmodel",
        seq_len=seq_len,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    return Controller.Config(
        hf_assets_path="tests/assets/tokenizer",
        async_loop=AsyncLoopConfig(
            num_training_steps=5,
            num_prompts_per_train_step=8,
            num_samples_per_prompt=8,
            training_batch_builder=TrainingBatchBuilder.Config(
                max_num_documents=32,
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False,
                ),
            ),
            validation=ValidationConfig(steps=20),
        ),
        rollouter=_alphabet_sort_rollouter_config(max_rollout_tokens=seq_len),
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[WandBLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=1e-6)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=0,
                    min_lr_factor=1.0,
                ),
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=seq_len,
            ),
            # Kimi K3 currently supports FSDP data parallelism but not TP.
            parallelism=trainer_parallelism,
            checkpointer=None,
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model)
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            engine=VLLMEngine.Config(
                cuda_graph=VLLMCudaGraphConfig(mode="FULL_DECODE_ONLY")
            ),
            parallelism=generator_parallelism,
            checkpointer=None,
            sampling=SamplingConfig(
                temperature=0.8,
                max_tokens=256,
            ),
        ),
    )


def _set_kimi_k3_batch_invariant(config: Controller.Config) -> Controller.Config:
    """Enable the shared trainer/generator batch-invariant execution mode."""
    config.async_loop = dataclasses.replace(
        config.async_loop,
        target_offpolicy_steps=0,
        windowed_fifo_batches=1,
    )
    config.trainer = dataclasses.replace(
        config.trainer,
        debug=_BATCH_INVARIANT_DEBUG,
        parallelism=dataclasses.replace(
            config.trainer.parallelism,
            enable_sequence_parallel=False,
        ),
    )
    config.generator = dataclasses.replace(
        config.generator,
        debug=_BATCH_INVARIANT_DEBUG,
        reset_kv_cache_on_model_state_dict_load=True,
    )
    config.trainer.model, config.generator.model = _kimi_k3_rl_model_configs(
        "debugmodel",
        seq_len=config.trainer.model.max_context_length,
        trainer_parallelism=config.trainer.parallelism,
        generator_parallelism=config.generator.parallelism,
    )
    return config


def rl_grpo_kimi_k3_debug_varlen_batch_invariant(
    *, seq_len: int = 2048
) -> Controller.Config:
    """On-policy, batch-invariant random-weight Kimi K3 GRPO config."""
    return _set_kimi_k3_batch_invariant(rl_grpo_kimi_k3_debug_varlen(seq_len=seq_len))


def rl_grpo_deepseek_v3_debug_varlen(*, seq_len: int = 2048) -> Controller.Config:
    """Random-init DeepSeek V3 GRPO whose generator caches compressed MLA latents.

    Without batch invariance, the generator decodes the compressed cache with
    Attention Gym's latent MLA kernel and captures decode CUDA graphs.
    """
    trainer_parallelism = ParallelismConfig(data_parallel_shard_degree=2)
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=1,
        tensor_parallel_degree=1,
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_deepseek_v3_model_config,
        "debugmodel",
        seq_len=seq_len,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    return Controller.Config(
        hf_assets_path="tests/assets/tokenizer",
        async_loop=AsyncLoopConfig(
            num_training_steps=5,
            num_prompts_per_train_step=8,
            num_samples_per_prompt=8,
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False,
                ),
            ),
            validation=ValidationConfig(steps=20),
        ),
        rollouter=_alphabet_sort_rollouter_config(max_rollout_tokens=seq_len),
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[WandBLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=2,
                    decay_type="linear",
                ),
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=None,
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model)
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            engine=VLLMEngine.Config(
                cuda_graph=VLLMCudaGraphConfig(mode="FULL_DECODE_ONLY")
            ),
            parallelism=generator_parallelism,
            checkpointer=None,
            sampling=SamplingConfig(
                temperature=1.0,
                max_tokens=50,
            ),
        ),
    )


def rl_grpo_inkling2_mini_debug(*, seq_len: int = 2048) -> Controller.Config:
    """Inkling 2 Mini debug model (random init, recurrent core) on one GPU each for
    the trainer and the generator."""
    num_samples_per_prompt = 4
    trainer_parallelism = ParallelismConfig(data_parallel_shard_degree=1)
    generator_parallelism = InferenceParallelismConfig()
    trainer_model, generator_model = build_rl_model_configs(
        build_inkling2_model_config,
        "debug-mini",
        seq_len=seq_len,
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
        # TODO: bf16 logits. LMHeadFP32OutputTransform can't convert Inkling2LMHead,
        # which soft-caps its logits; it needs a HiMidLoLinear-based variant with the cap.
        fp32_lm_head=False,
    )
    return Controller.Config(
        hf_assets_path="tests/assets/tokenizer",
        async_loop=AsyncLoopConfig(
            num_training_steps=3,
            num_prompts_per_train_step=4,
            num_samples_per_prompt=num_samples_per_prompt,
            validation=ValidationConfig(steps=20),
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False,
                ),
            ),
        ),
        rollouter=_alphabet_sort_rollouter_config(max_rollout_tokens=seq_len),
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[WandBLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=2e-6)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=2,
                    decay_type="linear",
                ),
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=None,
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model)
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            # Inkling 2 generation keeps one convolution state per request, which
            # cached prefixes would not restore.
            engine=VLLMEngine.Config(
                extra_engine_args={"enable_prefix_caching": False},
            ),
            parallelism=generator_parallelism,
            checkpointer=None,
            sampling=SamplingConfig(
                temperature=0.8,
                max_tokens=50,
            ),
        ),
    )


def _configure_ci(
    config: Controller.Config,
    *,
    steps: int,
    num_tokens_per_microbatch: int,
    max_generated_tokens: int,
    use_hf_assets_from_env: bool,
) -> Controller.Config:
    config.async_loop.num_training_steps = steps
    config.async_loop.num_samples_per_prompt = 2
    config.async_loop.training_batch_builder.training_sample_builder.drop_zero_std_reward_groups = (
        False
    )
    config.trainer.training.num_tokens_per_microbatch_per_dp_rank = (
        num_tokens_per_microbatch
    )
    config.generator.sampling.max_tokens = max_generated_tokens
    config.generator.gpu_memory_limit = 0.8
    config.metrics.loggers = []
    if use_hf_assets_from_env:
        assets_path = os.environ.get("TORCHTITAN_TEST_HF_ASSETS_PATH")
        if assets_path:
            config.hf_assets_path = assets_path
    return config


def rl_grpo_fsdp2_gen_tp2_no_compile() -> Controller.Config:
    config = rl_grpo_qwen3_0_6b_varlen_no_compile(seq_len=1024)
    config.num_generators = 3
    config.trainer.parallelism.data_parallel_shard_degree = 2
    config.trainer.parallelism.tensor_parallel_degree = 1
    config.generator.parallelism.tensor_parallel_degree = 2
    # Covers ModelStateDictTransport reads straight into generator GPU weights.
    config.generator.model_state_dict_load_mode = "gpu_fetch"
    # Covers validations beside training, then the validation after training.
    config.async_loop.validation = ValidationConfig(
        steps=20, freq=2, validate_after_training=True
    )
    return _configure_ci(
        config,
        steps=5,
        num_tokens_per_microbatch=2048,
        max_generated_tokens=256,
        use_hf_assets_from_env=True,
    )


def rl_grpo_cp2_fsdp2_gen_tp2() -> Controller.Config:
    config = rl_grpo_qwen3_0_6b_varlen_no_compile(seq_len=1024)
    config.num_generators = 2
    config.trainer.parallelism.data_parallel_shard_degree = 2
    config.trainer.parallelism.tensor_parallel_degree = 1
    config.trainer.parallelism.context_parallel_degree = 2
    config.generator.parallelism.tensor_parallel_degree = 2
    # Only the trainer shards the sequence; generators keep plain varlen attention.
    config.trainer = apply_transforms(
        config.trainer,
        [
            ContextParallelTransform(
                inner_attention_map={VarlenInnerAttention: UlyssesVarlenInnerAttention}
            )
        ],
    )
    return _configure_ci(
        config,
        steps=5,
        num_tokens_per_microbatch=2048,
        max_generated_tokens=256,
        use_hf_assets_from_env=True,
    )


def rl_grpo_fsdp2_gen_tp2_compile() -> Controller.Config:
    config = rl_grpo_qwen3_0_6b_varlen(seq_len=1024)
    config.num_generators = 3
    config.trainer.parallelism.data_parallel_shard_degree = 2
    config.trainer.parallelism.tensor_parallel_degree = 1
    config.generator.parallelism.tensor_parallel_degree = 2
    return _configure_ci(
        config,
        steps=5,
        num_tokens_per_microbatch=2048,
        max_generated_tokens=256,
        use_hf_assets_from_env=True,
    )


def rl_grpo_pp2_interleaved1f1b_fsdp2_gen_tp2() -> Controller.Config:
    config = rl_grpo_qwen3_0_6b_varlen_no_compile(seq_len=1024)
    config.num_generators = 2
    config.trainer.parallelism.pipeline_parallel_degree = 2
    # Two stages per rank, so each trainer rank also publishes two model parts.
    config.trainer.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.trainer.parallelism.num_pp_microbatches = 2
    config.trainer.parallelism.data_parallel_shard_degree = 2
    config.trainer.parallelism.tensor_parallel_degree = 1
    config.generator.parallelism.tensor_parallel_degree = 2
    # TODO: drop once trainer ranks read RDMA microbatches in pipeline-step groups.
    config.async_loop.training_batch_builder.rdma_min_tensor_bytes = None
    # Tied embeddings cannot be split across pipeline stages, and the generator
    # must hold the same untied weights as the trainer.
    for model_config in (config.trainer.model, config.generator.model):
        model_config.enable_weight_tying = False  # pyrefly: ignore[missing-attribute]
    return _configure_ci(
        config,
        steps=3,
        num_tokens_per_microbatch=2048,
        max_generated_tokens=256,
        use_hf_assets_from_env=True,
    )


def rl_grpo_moe_debug_tp4_ep4() -> Controller.Config:
    config = rl_grpo_gpt_oss_debug_varlen_no_compile(seq_len=1024)
    config.trainer.parallelism.data_parallel_shard_degree = 1
    config.trainer.parallelism.tensor_parallel_degree = 4
    config.trainer.parallelism.expert_parallel_degree = 4
    config.generator.parallelism.data_parallel_degree = 1
    config.generator.parallelism.tensor_parallel_degree = 4
    config.generator.parallelism.expert_parallel_degree = 4
    # Generator EP changes the expert sharding; rebuild both models for the
    # final layouts.
    config.trainer.model, config.generator.model = build_rl_model_configs(
        build_gpt_oss_model_config,
        "debugmodel",
        seq_len=1024,
        attn_backend="varlen",
        trainer_parallelism=config.trainer.parallelism,
        generator_parallelism=config.generator.parallelism,
    )
    for model_config in (config.trainer.model, config.generator.model):
        model_config.local_compile.regions = []
    # TODO: use FULL CUDA graphs once GPT-OSS CI enables a
    # CUDA-graph-compatible distributed MoE token dispatcher.
    config.generator.engine.cuda_graph.mode = "NONE"
    return _configure_ci(
        config,
        steps=5,
        num_tokens_per_microbatch=2048,
        max_generated_tokens=256,
        use_hf_assets_from_env=False,
    )


def rl_grpo_checkpoint_save() -> Controller.Config:
    config = rl_grpo_qwen3_0_6b_varlen_checkpoint_test(seq_len=1024)
    config.num_generators = 2
    config.trainer.parallelism.data_parallel_shard_degree = 2
    config.trainer.parallelism.tensor_parallel_degree = 1
    config.generator.parallelism.tensor_parallel_degree = 2
    return _configure_ci(
        config,
        steps=2,
        num_tokens_per_microbatch=2048,
        max_generated_tokens=256,
        use_hf_assets_from_env=True,
    )


def rl_grpo_checkpoint_resume() -> Controller.Config:
    config = rl_grpo_qwen3_0_6b_varlen_checkpoint_test(seq_len=1024)
    config.num_generators = 1
    config.trainer.parallelism.data_parallel_shard_degree = 1
    config.trainer.parallelism.tensor_parallel_degree = 2
    config.generator.parallelism.tensor_parallel_degree = 4
    return _configure_ci(
        config,
        steps=4,
        num_tokens_per_microbatch=2048,
        max_generated_tokens=256,
        use_hf_assets_from_env=True,
    )


def rl_grpo_0_6b_tp4_batch_invariant() -> Controller.Config:
    config = rl_grpo_qwen3_0_6b_varlen_batch_invariant(seq_len=1024)
    config.num_generators = 1
    config.trainer.parallelism.tensor_parallel_degree = 4
    config.generator.parallelism.tensor_parallel_degree = 4
    return _configure_ci(
        config,
        steps=3,
        num_tokens_per_microbatch=2048,
        max_generated_tokens=128,
        use_hf_assets_from_env=True,
    )


def rl_grpo_moe_debug_tp4_ep4_batch_invariant() -> Controller.Config:
    config = rl_grpo_qwen3_moe_debug_varlen_batch_invariant(seq_len=1024)
    return _configure_ci(
        config,
        steps=5,
        num_tokens_per_microbatch=2048,
        max_generated_tokens=256,
        use_hf_assets_from_env=False,
    )


def rl_grpo_qwen3_5_debug_tp2_batch_invariant() -> Controller.Config:
    config = rl_grpo_qwen3_5_debug_varlen_batch_invariant(seq_len=1024)
    config.num_generators = 2
    config.trainer.parallelism.data_parallel_shard_degree = 2
    config.trainer.parallelism.tensor_parallel_degree = 2
    config.generator.parallelism.tensor_parallel_degree = 2
    return _configure_ci(
        config,
        steps=3,
        num_tokens_per_microbatch=1024,
        max_generated_tokens=128,
        use_hf_assets_from_env=False,
    )


def rl_grpo_kimi_k3_debug_batch_invariant() -> Controller.Config:
    config = rl_grpo_kimi_k3_debug_varlen_batch_invariant(seq_len=1024)
    config.num_generators = 2
    config.trainer.parallelism.data_parallel_shard_degree = 2
    config.trainer.parallelism.tensor_parallel_degree = 1
    config.generator.parallelism.tensor_parallel_degree = 1
    return _configure_ci(
        config,
        steps=3,
        num_tokens_per_microbatch=1024,
        max_generated_tokens=128,
        use_hf_assets_from_env=False,
    )


def rl_grpo_deepseek_v3_debug() -> Controller.Config:
    """Trainer FSDP=2 (2 GPUs); two generators with TP=1 (2 GPUs)."""
    seq_len = 1024
    config = rl_grpo_deepseek_v3_debug_varlen(seq_len=seq_len)
    config.num_generators = 2
    return _configure_ci(
        config,
        steps=3,
        num_tokens_per_microbatch=2 * seq_len,
        max_generated_tokens=128,
        use_hf_assets_from_env=False,
    )


def rl_grpo_moe_debug_dist_moe_tp2_ep4() -> Controller.Config:
    """Dist-MoE on both RL roles, with generator CUDA graphs and uneven DP load.

    Trainer FSDP=2 x TP=2 with EP=4 (4 GPUs); one generator with vLLM DP=2 x TP=2
    and EP=4 (4 GPUs). The two generator DP replicas schedule different numbers of
    requests, so the Dist-MoE ranks see different token counts, which exercises
    the padding that keeps Dist-MoE's equal-token contract. The scratch factor is
    4.0, the topology maximum at EP=4, because a rank that receives more rows than
    the plan holds faults instead of raising. Needs an SM100+ GPU and the optional
    ``dist_moe`` package.
    """
    from torchtitan_recipes.dist_moe import require_dist_moe

    require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform
    from torchtitan.distributed.activation_remat import ActivationRematConfig
    from torchtitan.models.common.dist_moe import DistMoeRuntime

    config = rl_grpo_qwen3_moe_debug_varlen()
    # Full activation checkpointing would replay dist_moe's forward in backward and
    # corrupt its activation planner; ActivationRematConfig with no saved regions does not.
    config.trainer.activation_remat = ActivationRematConfig(save_regions=[])
    config.trainer.dist_moe_runtime = DistMoeRuntime.Config(scratch_capacity_factor=4.0)
    config.generator.dist_moe_runtime = DistMoeRuntime.Config(
        scratch_capacity_factor=4.0, inference=True
    )
    # The standard MoE dispatcher cannot be captured in a CUDA graph; Dist-MoE can,
    # prefill and decode steps alike.
    config.generator.engine.cuda_graph.mode = "FULL"
    config = _configure_ci(
        config,
        steps=3,
        num_tokens_per_microbatch=4096,
        max_generated_tokens=128,
        use_hf_assets_from_env=False,
    )
    config.trainer = apply_transforms(config.trainer, [DistMoeTransform()])
    config.generator = apply_transforms(config.generator, [DistMoeTransform()])
    return config


def rl_grpo_qwen3_8_flash_next_debug() -> Controller.Config:
    """Random-init Flash-Next on four GPUs: FSDP2 trainer and TP2/EP2 generator.

    Exercises FSDP weight publication, trainable PLE and indexer
    synchronization, compressed QSA caches, and cached PLE in decode and mixed graphs.
    The Dist-MoE scratch factors are the topology maxima, 1.0 for the trainer's
    EP=1 and 2.0 for the generator's EP=2, because a rank that receives more rows
    than the plan holds faults instead of raising. Requires SM100+ and the
    optional ``dist_moe`` package.
    """
    from torchtitan_recipes.dist_moe import require_dist_moe

    require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform
    from torchtitan.distributed.activation_remat import ActivationRematConfig
    from torchtitan.models.common.dist_moe import DistMoeRuntime
    from torchtitan.models.qwen3_8_flash_next import (
        build_model_config as build_flash_next_model_config,
    )
    from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexerLoss

    config = rl_grpo_qwen3_moe_debug_varlen()
    config.trainer.parallelism = ParallelismConfig(data_parallel_shard_degree=2)
    config.generator.parallelism = InferenceParallelismConfig(
        tensor_parallel_degree=2, expert_parallel_degree=2
    )
    config.trainer.model, config.generator.model = build_rl_model_configs(
        build_flash_next_model_config,
        "debugmodel",
        seq_len=1024,
        trainer_parallelism=config.trainer.parallelism,
        generator_parallelism=config.generator.parallelism,
        # Frozen random indexer weights would be excluded from weight publication.
        indexer_loss=QSAIndexerLoss.Config(coeff=1.0, reduce_mesh="loss"),
    )
    for model in (config.trainer.model, config.generator.model):
        model.local_compile.regions = []
    config.trainer.loss.loss_fn.global_vocab_size = decoder_vocab_size(
        config.trainer.model
    )
    config.trainer.activation_remat = ActivationRematConfig(save_regions=[])
    config.trainer.dist_moe_runtime = DistMoeRuntime.Config(scratch_capacity_factor=1.0)
    config.generator.dist_moe_runtime = DistMoeRuntime.Config(
        scratch_capacity_factor=2.0, inference=True
    )
    config.generator.engine.extra_engine_args = {"enable_prefix_caching": False}
    config.generator.max_num_batched_tokens = 1024
    config.override = OverrideConfig(
        imports=[
            "torchtitan_recipes.overrides.fused_softmax_topk_router."
            "fused_softmax_topk_router"
        ]
    )
    config = _configure_ci(
        config,
        steps=3,
        num_tokens_per_microbatch=1024,
        max_generated_tokens=64,
        use_hf_assets_from_env=False,
    )
    config.trainer = apply_transforms(
        config.trainer, [DistMoeTransform(expert_precision="bf16")]
    )
    config.generator = apply_transforms(
        config.generator, [DistMoeTransform(expert_precision="bf16")]
    )
    return config
