# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RL throughput benchmarks matched to MLPerf Training reference configurations.

Each recipe copies the GPU count, model, batch shape, parallelism, optimizer and
generation settings of one MLPerf reference, citing the reference key behind each
value, and lists the settings torchtitan cannot copy. Launch with:

    python -m torchtitan.rl.train \\
      --module torchtitan_recipes.perf_benchmark.rl \\
      --config rl_grpo_qwen3_5_397b_a17b_mlperf_256gpu

on a multi-host launcher (torchtitan/rl/actors/monarch/README.md#launchers).
"""

import verifiers.v1 as vf
from renderers import Qwen35RendererConfig

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import (
    Adam,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.renderer import from_renderers
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms, TokenDispatcherTransform
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.moe.token_dispatcher import HybridEPTokenDispatcher
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan.rl.controller.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from torchtitan.rl.examples.verifiers.data import VerifiersTaskDataset
from torchtitan.rl.examples.verifiers.generation_server import GenerationServer
from torchtitan.rl.examples.verifiers.rollouter import (
    RewardFromVerifiers,
    VerifiersRolloutWorker,
)
from torchtitan.rl.examples.verifiers.terminal_bench.harness import (
    register_harness_alias,
    TerminalBenchTerminusHarnessConfig,
)
from torchtitan.rl.examples.verifiers.terminal_bench.taskset import (
    TerminalTasksetConfig,
)
from torchtitan.rl.examples.verifiers.worker_setup import register_local_taskset_alias
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.generator.vllm.config import VLLMCudaGraphConfig
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.data import IterableRolloutDataLoader
from torchtitan.rl.rollout.rollouter import Rollouter
from torchtitan.rl.rollout.rubric import Rubric
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.routing.strategies import (
    LeastLoadedRoutingStrategy,
    StickySessionRoutingStrategy,
)
from torchtitan.rl.trainer.losses import DAPOLoss
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder
from verifiers.v1.configs.agent import TimeoutConfig as AgentTimeoutConfig

from torchtitan_recipes.rl.model_configs import build_rl_model_configs


def rl_grpo_qwen3_5_397b_a17b_mlperf_256gpu() -> Controller.Config:
    """MLPerf ``qwen35_397b_grpo`` at GBS 256 on 256 GB300: 64 trainer, 192 generator GPUs.

    Reference: MLPerf Training v6.1 ``llm_post_training``
    (https://github.com/mlcommons/training/tree/master/llm_post_training), NeMo-RL
    commit f987c05, ``qwen_35/configs/grpo_qwen35_397b_swe_openhands_async.yaml`` and
    its ``_gbs256.yaml`` child. Needs the Qwen3.5-397B-A17B HF checkpoint (the
    reference pins snapshot 8472618112abcbd45acbcdc58436aff4233c23f7), DeepEP's
    ``hybrid-ep`` branch, and the terminal-bench setup in
    torchtitan/rl/examples/verifiers/terminal_bench/README.md. The reference keeps
    each EP group inside one NVL72 rack (Slurm segment size 8); place these EP groups
    the same way.

    Copied from the reference (reference key -> this recipe):

        64 nodes x 4 GB300, colocated false        64 trainer GPUs, 24 generators x 8
        Qwen3.5-397B-A17B, mtp_num_layers 0        qwen3_5 "397B-A17B" (text, no MTP)
        16 prompts x 16 generations                16 prompts x 16 samples
        max_total_sequence_length 65536,           65536-token model context, trainer
          max_new_tokens 65536                       microbatch, rollout cap, max_tokens
        expert_model_parallel_size 32              trainer EP 32
        sequence_parallel true, CP 1               SP (the default), CP 1
        activation_checkpointing true              full activation remat
        flex dispatcher, hybridep backend          HybridEP, blocking (dropless)
        freeze_moe_router true,                    router gate frozen; expert bias
          load_balancing none, bias rate 0           frozen and no aux loss (RL default)
        params_dtype float32, bf16 compute,        fp32 master weights and Adam state,
          grad_reduce_in_fp32 false                  bf16 forward and gradient reduction
        defer_fp32_logits true                     fp32 lm_head logits (RL default)
        adam, lr 1e-6 constant, warmup 0,          Adam, lr 1e-6 constant, betas
          betas (0.9, 0.999), eps 1e-8, wd 0         (0.9, 0.999), eps 1e-8, wd 0
        max_grad_norm 0.125                        max_norm 0.125
        logprob_chunk_size 2048                    32 loss chunks of 2048 tokens
        ratio_clip_min 0.2, ratio_clip_max 0.28    DAPOLoss clip 0.2 / 0.28
        normalize_rewards true                     std-normalized group advantages
        use_dynamic_sampling false                 zero-std groups kept: every step
                                                     trains all 256 rollouts
        max_trajectory_age_steps 1                 target_offpolicy_steps 1
        max_num_steps 30                           30 training steps
        data.shuffle false, seed 42                no shuffle, seed 42
        checkpointing.enabled false                load the HF checkpoint, never save
        vLLM EP 8, 8 GPUs per engine               generator EP 8 over DP 4 x TP 2
        gpu_memory_utilization 0.80                gpu_memory_limit 0.8
        max_num_batched_tokens 16384               max_num_batched_tokens 16384
        cudagraph_mode FULL_AND_PIECEWISE          FULL, which needs a graph-safe
                                                     dispatcher: HybridEP non-blocking
                                                     at capacity 1.0 (dropless)
        prefix caching, reset after every refit    prefix caching (vLLM default), KV
                                                     reset on every weight load
        temperature 1.0, top_p 1.0, no top_k       the same
        enable_thinking false                      Qwen3.5 renderer, thinking off
        agent_max_turns 30, agent timeout 1800 s   30 turns, 1800 s rollout timeout

    Not copied:

    - Trainer TP4 x PP2 x DP8 becomes TP2 x FSDP32, no PP. Qwen3.5-397B has 2 KV
      heads and torchtitan shards the fused QKV by KV group, so TP is at most 2; the
      generator's TP8 likewise becomes DP4 x TP2. The reference's distributed
      optimizer (use_distributed_optimizer, no custom FSDP) shards only optimizer
      state over its 8 DP ranks, so it needs TP x PP = 8 to fit bf16 weights and
      gradients. FSDP shards weights, gradients and optimizer state over 32 ranks,
      which already leaves 1/64 of the model per GPU without PP. PP2 would add a
      pipeline bubble, and the microbatches per pipeline step that shrink it also
      coarsen the RL batch builder's rounding of each step up to a multiple of
      DP x num_pp_microbatches full microbatches.
    - Environment: R2E-Gym SWE tasks through OpenHands (NeMo-Gym) have no torchtitan
      integration. This recipe uses the closest one, the Verifiers terminal agent on
      TMax tasks in Docker: multi-turn coding with tool calls, up to 64K tokens. Task
      setup and grading timeouts stay the terminal-bench recipes' values; they
      depend on the task set, not on the training system.
    - Loss: force_on_policy_ratio fixes the reference's PPO ratio at 1, so its clip
      never binds, and seq-mask-tis [0.999, 1.002] masks whole sequences by their
      trainer/generator importance ratio. torchtitan has no sequence-masked
      importance-sampling loss, a leave-one-out baseline or overlong filtering, so
      DAPOLoss clips the trainer/generator ratio at the reference's bounds. None of
      these changes the work per step.
    - The reference runs a forward-only logprob pass over every rollout before
      training, because seq_logprob_error_threshold is set. torchtitan takes one
      optimizer step per batch, so its training forward already computes those
      pre-update logprobs; there is no separate pass.
    - Validation (pass@4 on 251 tasks, every step from step 18) is off: this recipe
      measures training throughput.
    - No torchtitan setting for moe_hybridep_num_sms 32, FlashAttention-2 or vLLM's
      Triton MoE backend.
    """
    max_context_length = 65536
    max_num_batched_tokens = 16384
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=32,
        tensor_parallel_degree=2,
        expert_parallel_degree=32,
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=4,
        tensor_parallel_degree=2,
        expert_parallel_degree=8,
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        "397B-A17B",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
        seq_len=max_context_length,
        attn_backend="varlen",
    )
    for model in (trainer_model, generator_model):
        for _, moe, _, _ in model.traverse(MoE.Config):
            moe.router.freeze_gate = True

    taskset_id = register_local_taskset_alias(TerminalTasksetConfig.__module__)
    training_taskset = TerminalTasksetConfig(id=taskset_id, dataset="local/tmax@v1")
    rollouter = Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(
            dataset=VerifiersTaskDataset.Config(
                verifiers_taskset=training_taskset, seed=42, shuffle=False
            ),
        ),
        # Rollouter.Config requires one; ValidationConfig(steps=0) never reads it.
        validation_dataset=VerifiersTaskDataset.Config(
            verifiers_taskset=TerminalTasksetConfig(
                id=taskset_id, dataset="terminal-bench/terminal-bench-2-1"
            ),
            seed=99,
            shuffle=False,
        ),
        worker=VerifiersRolloutWorker.Config(
            rubric=Rubric.Config(
                reward_fns=[RewardFromVerifiers.Config(weight=1.0)],
                error_reward=0.0,
            ),
            advantage=AdvantageEstimator.Config(should_std_normalize=True),
            environment=vf.SingleAgentEnvConfig(
                taskset=training_taskset,
                agent=vf.AgentConfig(
                    harness=TerminalBenchTerminusHarnessConfig(
                        id=register_harness_alias(), version="0.22.0"
                    ),
                    runtime=vf.DockerConfig(),
                    max_turns=30,
                    timeout=AgentTimeoutConfig(setup=600, rollout=1800, scoring=12000),
                ),
            ),
            generation_server=GenerationServer.Config(
                max_rollout_tokens=max_context_length
            ),
        ),
    )

    config = Controller.Config(
        hf_assets_path="./assets/hf/Qwen3.5-397B-A17B",
        dump_folder="outputs/rl/perf_benchmark/qwen3_5_397b_a17b_mlperf",
        async_loop=AsyncLoopConfig(
            num_training_steps=30,
            num_prompts_per_train_step=16,
            num_samples_per_prompt=16,
            target_offpolicy_steps=1,
            validation=ValidationConfig(steps=0),
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False
                )
            ),
        ),
        rollouter=rollouter,
        renderer=from_renderers(Qwen35RendererConfig(enable_thinking=False)),
        num_generators=24,
        # Each agent turn goes back to the generator holding its prefix KV.
        generator_router=InterGeneratorRouter.Config(
            strategy=StickySessionRoutingStrategy.Config(
                fallback_strategy=LeastLoadedRoutingStrategy.Config()
            )
        ),
        precision=PrecisionConfig(
            dtype="float32", param_dtype="bfloat16", reduce_dtype="bfloat16"
        ),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[
                        Adam.Config(
                            pattern=r".*",
                            lr=1e-6,
                            betas=(0.9, 0.999),
                            eps=1e-8,
                            weight_decay=0.0,
                        )
                    ]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=0, min_lr_factor=1.0
                ),
                max_norm=0.125,
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=max_context_length,
            ),
            parallelism=trainer_parallelism,
            activation_remat=FullActivationRematConfig(),
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True, load_only=True
            ),
            loss=ChunkedLossWrapper.Config(
                # 2048 tokens per chunk: the reference's logprob_chunk_size.
                num_chunks=max_context_length // 2048,
                loss_fn=DAPOLoss.Config(
                    ratio_clip_low=0.2,
                    ratio_clip_high=0.28,
                    global_vocab_size=decoder_vocab_size(trainer_model),
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            engine=VLLMEngine.Config(cuda_graph=VLLMCudaGraphConfig(mode="FULL")),
            parallelism=generator_parallelism,
            # Weight syncs skip the frozen router gates, so generators load them here.
            checkpointer=CheckpointManager.Config(initial_load_in_hf=True),
            gpu_memory_limit=0.8,
            max_num_batched_tokens=max_num_batched_tokens,
            reset_kv_cache_on_model_state_dict_load=True,
            sampling=SamplingConfig(
                temperature=1.0, top_p=1.0, max_tokens=max_context_length
            ),
        ),
    )
    config.trainer = apply_transforms(
        config.trainer,
        [
            TokenDispatcherTransform(
                dispatcher=HybridEPTokenDispatcher,
                # Each EP rank dispatches one TP shard of a microbatch.
                num_max_tokens_per_rank=(
                    max_context_length // trainer_parallelism.tensor_parallel_degree
                ),
            )
        ],
    )
    config.generator = apply_transforms(
        config.generator,
        [
            TokenDispatcherTransform(
                dispatcher=HybridEPTokenDispatcher,
                # vLLM shards each engine step's token budget across TP ranks.
                num_max_tokens_per_rank=(
                    max_num_batched_tokens
                    // generator_parallelism.tensor_parallel_degree
                ),
                kwargs={"non_blocking_capacity_factor": 1.0},
            )
        ],
    )
    return config
