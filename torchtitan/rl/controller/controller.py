# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
TLDR:
_data_input_loop -> _rollout_loop -> _training_batch_builder_loop -> training_batch_queue -> _trainer_loop
           |               ^                    ^
           v               |                    |
           +-------RolloutGroupWorkBuffer-------+

Detailed diagram:

_data_input_loop                                      _rollout_loop[N] (group workers)
+--------------------------------------------------+  +------------------------------------------------------+
| group_buffer.wait_for_slot()                     |  | work = group_buffer.claim_next()                     |
| index, sample = rollouter.get_training_sample()  |  | rollout_group_metadata, ref =                        |
| work = RolloutGroupWork(group_id, sample)        |  |     rollouter.run_group_rollouts(work.sample)        |
| group_buffer.add_work(work)                      |  | _rollout_group_refs_by_id[work.group_id] = ref       |
|                                                  |  | group_buffer.finalize_work(rollout_group_metadata)   |
+-----------------------+--------------------------+  +-----------------------+------------------------------+
                        |                                                     ^ |
                        |                                                     | |
                        | adds work entry                                     | | updates same entry
                        v                                                     | v
RolloutGroupWorkBuffer
+-------------------------------------------------------------------------------------------------------------------+
| active slots = (target_offpolicy_steps + 1) * num_prompts_per_train_step                                          |
| n = num_prompts_per_train_step                                                                                    |
|                                                                                                                   |
| caller                        group_buffer call                              state / active slot                  |
| _data_input_loop              add_work(RolloutGroupWork)                     WAITING; slot acquired               |
| _rollout_loop[N]              claim_next()                                   WAITING -> CLAIMED                   |
| _rollout_loop[N]              finalize_work(RolloutGroupMetadata)            CLAIMED -> FINALIZED                 |
| _training_batch_builder_loop  RolloutGroupMetadata = take_finalized()        FINALIZED -> taken (slot still held) |
| _training_batch_builder_loop  release_active_groups(1, "untrainable_group")  slot released                        |
| _trainer_loop                 release_active_groups(n, "trained")            slots released after state dict pull |
+-------------------------------------------------------------------------------------------------------------------+
                                                  |
                                                  | rollout_group_metadata = group_buffer.take_finalized()
                                                  v
_training_batch_builder_loop
+----------------------------------------------------------------------------------------+
| batch, trainable = training_batch_builder.add_group.call_one(rollout_group_metadata)   |
| if not trainable: del _rollout_group_refs_by_id[group_id]                              |
|                   _release_groups([group_id], "untrainable_group")                     |
| training_batch_queue.put(TrainingBatchPlan)                                            |
+-----------------------+------------------------------+---------------------------------+
                        |  ^                           |
          add metadata  |  | maybe_plan                | put plan
                        v  |                           v
TrainingBatchBuilder (own process)                   training_batch_queue
+-------------------------------------------------+   +----------------------------------------------+
| plan_training_samples per group (metadata only) |   | size 1; holds TrainingBatchPlan | None       |
| at P groups: plan -> TrainingBatchPlan          |   +---------------------+------------------------+
+-------------------------------------------------+                         |
                                                                         | plan = training_batch_queue.get()
                                                                         v
_trainer_loop
+----------------------------------------------------------------------------------------------------------+
| per DP rank d: leader_by_dp_rank[d].receive_replica_column(plan column d + refs to the rollouts it names) |
| by_dp_rank[d].forward_backward(num groups, global counts): the leader reads its rollouts from the rollout |
|   workers that keep them, packs, broadcasts to its replica                                               |
| -> optim -> push/pull weights -> _release_groups(plan.trainable_group_ids)                               |
|    (rollouter.release_groups -> the worker keeping each group drops it)                                  |
| read-ahead: if plan N+1 is queued when step N starts, its columns go out during forward_backward N, and  |
|   start_prefetching on every rank begins its reads and packing during optim N (`_read_ahead`)            |
+----------------------------------------------------------------------------------------------------------+

Backpressure (each loop: what it consumes/produces, and what gates each side):
_data_input_loop
  produces: RolloutGroupWork into group_buffer
    waits for:    a free active slot (group_buffer.wait_for_slot)
    unblocked by: _trainer_loop release_active_groups(num_prompts_per_train_step, "trained") after the pull
                  (and _training_batch_builder_loop release_active_groups(1,"untrainable_group"))
_rollout_loop[N]
  consumes: a WAITING RolloutGroupWork (group_buffer.claim_next)
    waits for:    a claimable WAITING entry
    unblocked by: _data_input_loop group_buffer.add_work()
  produces: RolloutGroupMetadata (group_buffer.finalize_work)
    waits for:    nothing (admits its own claimed slot)
    unblocked by: n/a

_training_batch_builder_loop
  consumes: the oldest FINALIZED group inside the window (group_buffer.take_finalized)
    waits for:    a group inside the window becoming FINALIZED (any group when windowed_fifo_batches is None)
    unblocked by: _rollout_loop[N] group_buffer.finalize_work()
  produces: TrainingBatchPlan (training_batch_queue.put)
    waits for:    a free training_batch_queue slot (maxsize=1)
    unblocked by: _trainer_loop training_batch_queue.get(), or its get_nowait() of the next plan
                  before forward/backward (read-ahead), so up to one plan more than maxsize is
                  held: the queue's and the one being read ahead
_trainer_loop
  consumes: a TrainingBatchPlan (training_batch_queue.get, or get_nowait for read-ahead)
    waits for:    a TrainingBatchPlan in the queue
    unblocked by: _training_batch_builder_loop training_batch_queue.put()
"""

import asyncio
import copy
import itertools
import json
import logging
import math
import os
import time
import warnings
from dataclasses import dataclass, field, replace
from typing import Any

# Allocator defaults are applied by apply_env_defaults() (torchtitan/rl/_env.py),
# which the RL entry points call before importing torch.
import torch  # noqa: F401

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.renderer import RendererConfig
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import (
    apply_overrides,
    Configurable,
    OverrideConfig,
    PrecisionConfig,
)
from torchtitan.config.format import format_config
from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.actors.system import ActorSystem, TrainerHandle
from torchtitan.rl.controller.metrics import (
    compute_perf_ratio_metrics,
    compute_policy_age_metrics,
    MetricsTimer,
)
from torchtitan.rl.controller.work_buffer import (
    RolloutGroupWork,
    RolloutGroupWorkBuffer,
)
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.mooncake_master import start_master
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import RolloutGroup
from torchtitan.rl.rollout.rollout_group_ref import RolloutGroupRef
from torchtitan.rl.rollout.rollouter import Rollouter
from torchtitan.rl.rollout.types import (
    Completion,
    GenerateFn,
    Prompt,
    ReleaseSessionFn,
    RolloutGroupMetadata,
)
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.trainer.losses import PolicyGradientLoss, ScoreCentering
from torchtitan.rl.trainer.microbatch_group_prefetcher import ReplicaColumn
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.trainer.training_batch_builder import (
    TrainingBatchBuilder,
    TrainingBatchPlan,
)
from torchtitan.rl.transport.model_state_dict import ModelStateDictTransport
from torchtitan.rl.transport.rdma_object import rdma_error
from torchtitan.tools.garbage_collector import GarbageCollector

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _ReadAhead:
    """The next step's plan, taken from the queue before this step's forward/backward: its
    columns are with the leaders and its trainer prefetchers have started (`Controller._read_ahead`).
    """

    plan: TrainingBatchPlan | None
    """None when the training batch builder closed: the next step stops on it."""


@dataclass(kw_only=True, slots=True)
class ValidationConfig:
    """Held-out validation: how many prompts each validation has (`steps`) and when validations run.

    The trainer loop never awaits a validation. The generators serve validation requests first (vLLM
    priority -1), so steps slow down while a validation runs. The weights change during a validation,
    so one validation can sample several policies.

    A validation is logged at the step it ends; `validation/started_at_step` holds the step it started
    at. Example: freq=25, 100 steps, each validation takes 30 steps (1 char = 5 steps; `.` waits for the
    running validation, `=` runs, `x` cancelled):

        step          0    25   50   75   100
        training      ====================|
        due at 0      ======                  logged at 30
        due at 25          .======            logged at 60
        due at 50               ..======      logged at 90
        due at 75                    ...==x   cancelled: training ended
    """

    steps: int = 20
    """Maximum prompts per validation. -1 reads the finite source once; 0 disables."""

    temperature: float = 1.0
    """Sampling temperature of validation rollouts."""

    num_samples_per_prompt: int = 1
    """Rollouts per validation prompt. With n > 1, `validation_reward/best_of_{n}` logs the mean
    of each prompt's best reward."""

    freq: int | None = None
    """A validation comes due at each multiple of `freq` after step 0; none starts at the last step. None:
    no periodic validations. A resumed run's start step follows the same rule: freq=25, resumed at 25 -> due at
    25, 50, ...; resumed at 13 -> due at 25, 50, ..."""

    validate_at_step_0: bool = True
    """A validation that starts at step 0. Turn it off when you already know that score."""

    validate_after_training: bool = False
    """After a completed run, one more validation on the final policy. Wasteful: the trainer GPUs sit
    idle until it ends. A validation that ends at the last step is also logged at that step, just before
    this one."""

    defer_new_if_not_finished: bool = True
    """True: a due validation waits for the running one to end, then starts; steps that come due while
    it waits add no extra validation. False: every due validation starts at once, so validations can
    pile up and slow training down."""

    def __post_init__(self) -> None:
        if self.steps < -1:
            raise ValueError("validation steps must be -1 or non-negative")
        if self.freq is not None and self.freq < 1:
            raise ValueError(f"validation freq must be None or >= 1, got {self.freq}")
        if self.temperature < 0:
            raise ValueError(
                f"validation temperature must be non-negative, got {self.temperature}"
            )
        if self.num_samples_per_prompt < 1:
            raise ValueError(
                "validation num_samples_per_prompt must be >= 1, got "
                f"{self.num_samples_per_prompt}"
            )
        if self.temperature == 0 and self.num_samples_per_prompt > 1:
            raise ValueError(
                "greedy validation (temperature=0) repeats the same rollout; set "
                f"num_samples_per_prompt=1, got {self.num_samples_per_prompt}"
            )


@dataclass(kw_only=True, slots=True)
class AsyncLoopConfig(Configurable.Config):
    num_training_steps: int = 10
    """Optimizer steps to run."""

    num_prompts_per_train_step: int = 8
    """Global number of prompt groups, across all DPs, whose surviving rollouts compose
    one train step (the global_batch_size, in groups)."""

    num_samples_per_prompt: int = 8
    """Sibling rollouts sampled per prompt (the GRPO group)."""

    target_offpolicy_steps: int = 3
    """Target steady-state offpolicy steps used to set the active buffer size to
    `(S + 1) * P`. Observed offpolicy steps are not guaranteed to equal this
    target: when rollout generation is the bottleneck, the buffer may not fill
    and observed offpolicy steps will be lower. A finite `windowed_fifo_batches` bounds
    how far a slow group may exceed this target; None leaves it unbounded. See
    ``torchtitan/rl/controller/WINDOWED_FIFO.md`` for details."""

    windowed_fifo_batches: int | None = None
    """FIFO look-ahead window in train batches.

    None (the default) is greedy: the training batch builder takes the oldest finished group
    anywhere in the buffer. An unfinished older group does not block a younger
    finished group. Maximum policy age is unbounded.

    Set to `n >= 1` to limit consumption to `n * P` group ids from the oldest
    group in the buffer. Maximum policy age is bounded by
    `target_offpolicy_steps + n`. A value of 1 is FIFO by batch. See
    ``torchtitan/rl/controller/WINDOWED_FIFO.md``."""

    group_buffer: RolloutGroupWorkBuffer.Config = field(
        default_factory=RolloutGroupWorkBuffer.Config
    )
    training_batch_builder: TrainingBatchBuilder.Config = field(
        default_factory=TrainingBatchBuilder.Config
    )
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    def __post_init__(self) -> None:
        if self.num_prompts_per_train_step < 1:
            raise ValueError(
                "num_prompts_per_train_step must be >= 1, got "
                f"{self.num_prompts_per_train_step}"
            )
        if self.num_samples_per_prompt < 1:
            raise ValueError(
                f"num_samples_per_prompt must be >= 1, got {self.num_samples_per_prompt}"
            )
        if self.target_offpolicy_steps < 0:
            raise ValueError(
                f"target_offpolicy_steps must be >= 0, got {self.target_offpolicy_steps}"
            )
        if self.windowed_fifo_batches is not None and self.windowed_fifo_batches < 1:
            raise ValueError(
                f"windowed_fifo_batches must be None or >= 1, got {self.windowed_fifo_batches}"
            )

    @property
    def max_active_rollout_groups(self) -> int:
        return (self.target_offpolicy_steps + 1) * self.num_prompts_per_train_step

    @property
    def max_rollouts_in_flight(self) -> int:
        """The most training rollouts in flight at once: groups in flight x group size."""
        return self.max_active_rollout_groups * self.num_samples_per_prompt

    @property
    def window_size(self) -> int | None:
        """FIFO look-ahead window in group ids, `windowed_fifo_batches * P`; None means no window."""
        if self.windowed_fifo_batches is None:
            return None
        return self.windowed_fifo_batches * self.num_prompts_per_train_step

    @property
    def max_offpolicy_steps(self) -> int | None:
        """Return the worst case consume-time offpolicy bound, or None without a window.

        For active buffer size `B`, window size `W`, and prompts per train step
        `P`, the bound is `(B + W - 2) // P`, which is `S + windowed_fifo_batches`.
        """
        if self.window_size is None:
            return None
        return (
            self.max_active_rollout_groups + self.window_size - 2
        ) // self.num_prompts_per_train_step


def _default_actor_system_config() -> ActorSystem.Config:
    # Imported here so the controller depends on Monarch only when it is the configured
    # actor system.
    from torchtitan.rl.actors.monarch.system import MonarchActorSystem

    return MonarchActorSystem.Config()


class Controller(Configurable):
    """Top-level RL async training orchestrator.

    Owns a `Trainer` actor (gradient updates), `Generator` actors
    (sampling), and a `Rollouter` (datasets + rubric + env construction),
    placed on processes by its `ActorSystem` (`Config.actor_system`).

    Check the docstring at the top of the file for more details.

    Example:

        config = recipes.rl_grpo_qwen3_0_6b_varlen()
        controller = config.build()
        try:
            await controller.setup_async()
            await controller.run()
        finally:
            await controller.close()
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        """Top-level config for RL training."""

        hf_assets_path: str = "./tests/assets/tokenizer"
        """Path to HF assets folder (model weights, tokenizer, config files)."""

        dump_folder: str = "outputs/rl"
        """Root output folder for RL artifacts (temp weights, logs, etc.)."""

        async_loop: AsyncLoopConfig = field(default_factory=AsyncLoopConfig)
        """How the data->rollout->batch->train loop is sized and coordinated."""

        rollouter: Rollouter.Config
        """The rollouter: its datasets, envs, and rubric."""
        # TODO: support multiple rollouters for data mixing.

        tokenizer: HuggingFaceTokenizer.Config = field(
            default_factory=HuggingFaceTokenizer.Config
        )
        """Tokenizer loaded from `hf_assets_path`."""

        vision_processor: VisionProcessor.Config | None = None
        """The model's image preprocessing, for image prompts, e.g.
        `VisionProcessor.Config(**QWEN3_5_VISION_PROCESSOR_KWARGS)`. The renderer computes each
        image's patch grid and number of placeholder tokens with it, and the generator
        and the trainer turn the image files into pixel values with it, so all three
        agree on every image. None: text prompts only."""

        renderer: RendererConfig
        """The model's chat template; renders messages to token ids and parses completions
        back. E.g. `from_renderers(Qwen3RendererConfig(enable_thinking=False))`."""

        trainer: Trainer.Config
        """Trainer config. Controls the trainer model, optimizer, training, parallelism."""

        precision: PrecisionConfig = field(default_factory=PrecisionConfig)
        """Parameter, compute, and gradient-reduction dtypes of the trainer model. The
        generators mirror it: they compute in ``param_dtype`` and hold the parameters
        the trainer sends in the dtypes it sends them."""

        # TODO: put generator, num generators and generator router in a separate config
        generator: Generator.Config
        """Generator actor configuration (generator model, vLLM engine, sampling)."""

        num_generators: int = 1
        """Number of generator replicas to spawn as separate proc meshes.

        This is distinct from intra-generator parallelism controlled by
        ``generator.parallelism``. Total generator GPU/process usage is
        ``num_generators * generator_world_size``.
        """

        generator_router: InterGeneratorRouter.Config = field(
            default_factory=InterGeneratorRouter.Config
        )
        """Generator routing strategy configuration."""

        actor_system: ActorSystem.Config = field(
            default_factory=_default_actor_system_config
        )
        """The actor framework that places the trainer, generators, router and rollout
        workers on processes, selected by config type, e.g.
        ``MonarchActorSystem.Config()`` (default)."""

        model_state_dict_transport: ModelStateDictTransport.Config | None = field(
            default_factory=ModelStateDictTransport.Config
        )
        """Moves the model state dict from the trainer into the generators with
        one-sided ``torch.distributed._transport`` reads, or None to move it through
        TorchStore. Requires ``generator.model_state_dict_load_mode="cpu_prefetch"``;
        ``gpu_fetch`` needs None. TODO: drop None (and TorchStore) once this covers
        ``gpu_fetch``. See ``torchtitan/rl/transport/MODEL_STATE_DICT_TRANSPORT.md``."""

        # TODO: rename it to metrics_processor
        metrics: m.MetricsProcessor.Config = field(
            default_factory=m.MetricsProcessor.Config
        )

        override: OverrideConfig = field(default_factory=OverrideConfig)
        """Registered overrides applied to this whole config tree, including the
        trainer and generator models, by ``resolve_overrides``: when the
        controller is constructed, and by the launcher's submit command before
        it plans the job."""

        def resolve_overrides(self) -> None:
            """Apply ``override`` to this config in place. Call it once, before
            reading the config, wherever the run is planned or built."""
            # Copy each model so overrides never write through a model config the
            # recipe shares between the trainer and generator.
            self.trainer.model = copy.deepcopy(self.trainer.model)
            self.generator.model = copy.deepcopy(self.generator.model)
            if self.override.imports:
                apply_overrides(self.override, self)

        def maybe_log(self) -> None:
            debug = self.trainer.debug
            if debug.print_config:
                logger.info(f"Running with configs: {format_config(self)}")

            if debug.save_config_file is not None:
                config_file = os.path.join(self.dump_folder, debug.save_config_file)
                os.makedirs(os.path.dirname(config_file), exist_ok=True)
                with open(config_file, "w") as file:
                    json.dump(self.to_dict(), file, indent=2)
                logger.info(f"Saved job configs to {config_file}")

        def __post_init__(self):
            trainer_model_cls = type(self.trainer.model)
            generator_model_cls = type(self.generator.model)
            if trainer_model_cls is not generator_model_cls:
                raise ValueError(
                    "The trainer and generator must use the same model class, got "
                    f"{trainer_model_cls.__qualname__} and "
                    f"{generator_model_cls.__qualname__}."
                )
            if self.num_generators < 1:
                raise ValueError(
                    f"num_generators must be at least 1, got {self.num_generators}"
                )
            # The loss scores rollouts under softmax(logits / temperature), which is NaN at
            # 0, and a greedy group repeats one rollout, so all its advantages are 0.
            training_temperature = self.generator.sampling.temperature
            if training_temperature <= 0:
                raise ValueError(
                    "generator.sampling.temperature must be positive, got "
                    f"{training_temperature}: the trainer divides the logits by it. "
                    "For greedy validation, set async_loop.validation.temperature=0."
                )
            group_size = self.async_loop.num_samples_per_prompt
            rollouts_per_worker = self.rollouter.rollouts_per_worker
            # TODO: place single rollouts on workers, instead of groups
            # so we can have less idle time as rollouts finish. This would require
            # rethinking where group-level postprocessing runs.
            if group_size > rollouts_per_worker:
                raise ValueError(
                    f"async_loop.num_samples_per_prompt ({group_size}) is larger than "
                    f"rollouter.rollouts_per_worker ({rollouts_per_worker}). Please raise "
                    "rollouter.rollouts_per_worker or lower async_loop.num_samples_per_prompt."
                )
            # TODO: support "gpu_fetch" by reading into generator GPU memory
            # (https://github.com/pytorch/torchtitan/issues/6070).
            if (
                self.model_state_dict_transport is not None
                and self.generator.model_state_dict_load_mode != "cpu_prefetch"
            ):
                raise ValueError(
                    "model_state_dict_transport requires "
                    'generator.model_state_dict_load_mode="cpu_prefetch"; set '
                    "model_state_dict_transport=None to use TorchStore with "
                    f'"{self.generator.model_state_dict_load_mode}"'
                )
            if (
                self.trainer.dist_moe_runtime is not None
                and self.precision.param_dtype != "bfloat16"
            ):
                raise ValueError("Dist-MoE requires precision.param_dtype='bfloat16'")
            if self.trainer.training.num_tokens_per_train_step != -1:
                warnings.warn(
                    "trainer.training.num_tokens_per_train_step is ignored by "
                    "the RL loop; configure async_loop.num_prompts_per_train_step "
                    "to control optimizer-step boundaries.",
                    stacklevel=2,
                )
            generator_model = self.generator.model
            if self.vision_processor is None:
                if isinstance(generator_model, MultimodalModel.Config):
                    raise ValueError(
                        "vision_processor is not set, but the generator model "
                        f"({type(generator_model).__qualname__}) is multimodal. Use "
                        "the model family's text-only flavor, or set vision_processor "
                        "to serve image prompts."
                    )
            else:
                # Images need the vision encoder in particular: a MultimodalModel may
                # have only other encoders (e.g. Muse Spark's audio encoder).
                if (
                    not isinstance(generator_model, MultimodalModel.Config)
                    or getattr(generator_model, "vision_encoder", None) is None
                ):
                    raise ValueError(
                        "vision_processor is set, but the generator model "
                        f"({type(generator_model).__qualname__}) is not a multimodal "
                        "model with a vision encoder."
                    )

            # TODO: add a check so that all seq_len related variables make sense
            # e.g. rollout max length cannot be larger than the model max_seq_len
            # or the packing len, etc.

            if self.generator.sampling.num_topk_logprobs != 0:
                raise ValueError(
                    "generator.sampling.num_topk_logprobs is filled by the controller (from "
                    "generator.sampling.top_k with top-k/top-p sampling, else from the policy "
                    "loss's ScoreCentering.Config); leave it 0, got "
                    f"{self.generator.sampling.num_topk_logprobs}."
                )

            if self.generator.sampling.filters_vocab:
                loss = self.trainer.loss
                if isinstance(loss, ChunkedLossWrapper.Config):
                    loss = loss.loss_fn
                if not isinstance(loss, PolicyGradientLoss.Config):
                    raise ValueError(
                        "top-k/top-p sampling (generator.sampling.top_k or top_p < 1) needs a "
                        "PolicyGradientLoss, which replays each token's kept set; got "
                        f"{type(loss).__qualname__}."
                    )

            top_k = self.generator.sampling.top_k
            vocab_size = self.generator.model.vocab_size
            if top_k is not None and top_k >= vocab_size:
                raise ValueError(
                    f"generator.sampling.top_k ({top_k}) must be below the vocabulary size "
                    f"({vocab_size}): at the size it filters nothing, and above it vLLM rejects "
                    "every training request."
                )

            score_centering = self._score_centering
            if score_centering is not None:
                filters_vocab = self.generator.sampling.filters_vocab
                if filters_vocab and score_centering.num_topk_logprobs is not None:
                    raise ValueError(
                        "With top-k/top-p sampling, score centering's head is each token's "
                        "kept set (generator.sampling.top_k logprobs): set "
                        "ScoreCentering.Config.num_topk_logprobs=None, got "
                        f"{score_centering.num_topk_logprobs}."
                    )
                if not filters_vocab and score_centering.num_topk_logprobs is None:
                    raise ValueError(
                        "Sampling from the full vocabulary, score centering needs "
                        "ScoreCentering.Config.num_topk_logprobs: the generator's top-k "
                        "logprobs per token (e.g. 32)."
                    )

            if self.trainer.debug.batch_invariant:
                if torch.version.hip is not None:
                    raise ValueError(
                        "batch_invariant mode is not supported on ROCm: the varlen "
                        "attention path cannot force num_splits=1 (rejected by ROCm), "
                        "so split-k reductions are non-deterministic."
                    )
                if not self.trainer.debug.deterministic:
                    raise ValueError("batch_invariant requires deterministic=True")
                # Batch-invariant mode computes in bf16. The generator computes in
                # precision.param_dtype, and so does the trainer forward: the trainer
                # always wraps the model in FSDP (even at data_parallel_shard_degree=1,
                # where FSDP acts purely as a mixed-precision boundary), which casts
                # the master weights to param_dtype before any matmul.
                if self.precision.param_dtype != "bfloat16":
                    raise ValueError(
                        "batch_invariant requires the trainer and generator to compute "
                        "in bfloat16. Set precision.param_dtype='bfloat16'. "
                        "Got param_dtype="
                        f"{self.precision.param_dtype!r}."
                    )
                if self.trainer.parallelism.enable_sequence_parallel:
                    raise ValueError(
                        "batch_invariant mode doesn't support SP now. "
                        "SP uses reduce-scatter which only supports Ring in NCCL "
                        "and has not been validated for determinism."
                    )

        @property
        def num_topk_logprobs(self) -> int:
            """Generator top-k logprobs per generated training token:

            top-k/top-p sampling               top_k (each row is the token's kept set)
            full vocabulary, score centering   ScoreCentering.Config.num_topk_logprobs
            full vocabulary, no centering      0
            """
            if self.generator.sampling.filters_vocab:
                assert self.generator.sampling.top_k is not None
                return self.generator.sampling.top_k
            score_centering = self._score_centering
            if score_centering is None:
                return 0
            # An int with full-vocabulary sampling (checked in __post_init__).
            assert score_centering.num_topk_logprobs is not None
            return score_centering.num_topk_logprobs

        @property
        def _score_centering(self) -> ScoreCentering.Config | None:
            """The policy loss's score centering, if any."""
            loss = self.trainer.loss
            if isinstance(loss, ChunkedLossWrapper.Config):
                loss = loss.loss_fn
            if isinstance(loss, PolicyGradientLoss.Config):
                return loss.score_centering
            return None

        @property
        def max_num_seqs_per_generator_dp_rank(self) -> int:
            """2x each generator DP rank's even share of the training rollouts in flight,
            rounded up to a power of two, clamped to [token budget / 64, token budget]. The token
            budget is ``generator.max_num_batched_tokens``, or 2048 when unset.

            Example (token budget unset):
                1536 rollouts in flight, 8 generator DP ranks -> 2 x 192 = 384 -> 512
                64 rollouts in flight, 3 generator DP ranks   -> 2 x 22 = 44   -> 64
                16 rollouts in flight, 2 generator DP ranks   -> 2 x 8 = 16    -> 32
            """
            # TODO: add a generator.max_num_seqs override when a recipe needs a smaller value.
            num_generator_dp_ranks = (
                self.num_generators * self.generator.parallelism.data_parallel_degree
            )
            even_share = math.ceil(
                self.async_loop.max_rollouts_in_flight / num_generator_dp_ranks
            )
            # 2x is headroom
            max_num_seqs = 2 * even_share
            max_num_batched_tokens = self.generator.max_num_batched_tokens or 2048
            # TODO(https://github.com/Dao-AILab/flash-attention/issues/3117): drop once fixed. vLLM's memory
            # profile splits a power-of-two budget evenly over max_num_seqs; FA2 writes out of bounds past 64 each.
            max_num_seqs = 2 ** math.ceil(
                math.log2(max(max_num_seqs, max_num_batched_tokens / 64))
            )
            # vLLM requires max_num_seqs <= max_num_batched_tokens, which defaults to 2048 for
            # the engine torchtitan builds.
            return min(max_num_seqs, max_num_batched_tokens)

    def __init__(self, config: Config):
        self.config = config
        config.resolve_overrides()
        config.maybe_log()
        self.actor_system: ActorSystem | None = None
        self.trainer: TrainerHandle | None = None
        self.generator_router: InterGeneratorRouter | None = None
        # The training batch builder's single-actor handle.
        self.training_batch_builder: Any | None = None
        # Where each trainable group the training batch builder has stays (in its rollout worker), until its step
        # sends each trainer DP replica leader refs to the rollouts it trains on. Only refs: the
        # controller never holds a training group's arrays.
        self._rollout_group_refs_by_id: dict[int, RolloutGroupRef] = {}
        # Resume step (0 = fresh); set in setup_async from the loaded checkpoint.
        self.start_step = 0
        self.metrics_processor: m.MetricsProcessor = config.metrics.build(
            log_dir=config.dump_folder,
            job_config=config.to_dict(),
        )
        self.tokenizer = config.tokenizer.build(tokenizer_path=config.hf_assets_path)
        vision_processor = (
            config.vision_processor.build()
            if config.vision_processor is not None
            else None
        )
        self.renderer = config.renderer.build(
            tokenizer=self.tokenizer, vision_processor=vision_processor
        )

        # Carry the base seed, renderer stop tokens and the loss's top-k logprobs on the sampling
        # config so the generator reads them off each request; the rollouter offsets the
        # seed per sample. Avoids the generator depending on request_id format.
        self._sampling = replace(
            config.generator.sampling,
            seed=config.generator.debug.seed,
            stop_token_ids=list(self.renderer.get_stop_token_ids()),
            num_topk_logprobs=config.num_topk_logprobs,
        )
        self._rollouter: Rollouter = config.rollouter.build(
            max_rollouts_in_flight=config.async_loop.max_rollouts_in_flight
        )
        # TODO: move validation (its schedule, tasks and logging) into a Validator class, like
        # pretraining's (torchtitan/components/validator.py).
        # One task per validation that runs beside training (all its prompts), from its start until
        # `_log_ended_validations` logs its metrics once or drops it.
        self._validation_tasks: list[asyncio.Task[list[m.Metric]]] = []
        # `_trainer_loop`'s in-flight pull task, which `run()` cancels at teardown.
        self._model_state_dict_pull_tasks: list[asyncio.Task[float]] = []
        # A validation that came due but hasn't started: it waits for the running one
        # (`defer_new_if_not_finished`).
        self._has_pending_validation = False
        # Count down from -1, since training group ids count up from 0. A shared id would give two requests
        # the same id (`group=5/rollout=0/turn=0`), which crashes the generator's engine loop, and would give
        # two groups one pinned policy version (their prefix-cache salt). Negative ids also get vLLM priority
        # -1, so the generators serve validation requests before training requests.
        self._validation_group_ids = itertools.count(start=-1, step=-1)

    async def close(self):
        """Best-effort: tear down actors, close metric backends, then stop the actor system."""
        logger.info("Closing: tearing down actors and process meshes.")

        if self.trainer is not None:
            try:
                await self.trainer.all_ranks.close.call()
            except Exception:
                logger.exception("trainer.close failed")

        # Close generators before the rollouter, so in-flight rollout groups fail fast; see `Rollouter.close`.
        if self.generator_router is not None:
            try:
                close_results = await self.generator_router.close_generators.call_one()
                for idx, result in enumerate(close_results):
                    if isinstance(result, BaseException):
                        actor_name = (
                            "generator"
                            if len(close_results) == 1
                            else f"generator[{idx}]"
                        )
                        logger.error(
                            "%s.close failed",
                            actor_name,
                            exc_info=(type(result), result, result.__traceback__),
                        )
            except Exception:
                logger.exception("generator_router.close_generators failed")

        try:
            await self._rollouter.close()
        except Exception:
            logger.exception("rollouter.close failed")

        try:
            self.metrics_processor.close()
        except Exception:
            logger.exception("metrics_processor close failed")

        if self.actor_system is not None:
            await self.actor_system.stop()

    def _get_rank_0_value(self, result):
        """Extract rank 0 result from a Monarch ValueMesh.

        Monarch actor endpoints return results from all ranks in the mesh.
        This method picks out rank 0's result. This should be used in cases
        where all ranks return the same result.
        """
        return result.get(0)

    def _make_generate_fn(self) -> GenerateFn:
        """Build the rollouter's `GenerateFn`: reserve a generator from the generator router, pinning sticky
        routing on `routing_session_id` (a sample's turns reuse one generator's prefix KV), and call it
        directly."""
        # TODO: make this a pluggable config (a GenerateFn factory) so non-router generate backends can be swapped in.
        # Bind the router handle to a local so the closure captures it instead of
        # `self`. A GenerateFn may be shipped to another process, where an actor
        # handle serializes cheaply and the whole controller does not.
        generator_router = self.generator_router

        @sl.log_trace_span("generate")
        async def generate(
            prompt: Prompt,
            *,
            request_id: str,
            group_id: int,
            routing_session_id: str | None = None,
            sampling_config: SamplingConfig | None = None,
        ) -> Completion | None:
            # TODO: a cancelled caller releases while the generator still runs its call,
            #   and a caller that dies never releases. Moot today: nothing cancels a
            #   generate call, and a dead rollout worker fails the run.
            generator = await generator_router.reserve.call_one(
                request_id, routing_session_id=routing_session_id
            )
            try:
                return await generator.generate.call_one(
                    prompt,
                    request_id=request_id,
                    group_id=group_id,
                    routing_session_id=routing_session_id,
                    sampling_config=sampling_config,
                )
            finally:
                generator_router.release_reservation.broadcast(request_id)

        return generate

    def _make_release_session_fn(self) -> ReleaseSessionFn:
        """Build the rollouter's `ReleaseSessionFn`: tell the generator router a routing session
        makes no more model calls."""
        generator_router = self.generator_router

        async def release_session(*, routing_session_id: str) -> None:
            try:
                await generator_router.release_session.call_one(
                    routing_session_id=routing_session_id
                )
            except Exception:
                # A failed release shouldn't fail the rollout. It may slow multi-turn rollouts.
                logger.exception(
                    "releasing routing session %s failed", routing_session_id
                )
                sl.log_trace_instant("release_session_failed")

        return release_session

    async def _build_actor_system(self) -> ActorSystem:
        """Build the actor system ``setup_async`` spawns the services through.

        Subclasses override it to build the actor system differently, e.g. on
        hosts a launcher allocated (``MonarchControllerWithLauncher``).
        """
        return self.config.actor_system.build()

    @sl.log_trace_span("setup_async")
    async def setup_async(self):
        """Spawn the services through the actor system and initialize weights.

        Kept separate from ``__init__`` because provisioning processes, spawning
        actors, model state dict transport initialization, and the initial model
        state dict push/pull are all ``await``-based runtime side effects that
        cannot run in a synchronous constructor.

        Provisions and spawns the trainer, generators, router, training batch builder and rollout
        workers through the actor system, and synchronizes initial weights from
        trainer to generator. Must be called before :meth:`run`.
        """
        async_loop = self.config.async_loop
        config = self.config

        trainer_parallelism = config.trainer.parallelism
        dp_shard = max(trainer_parallelism.data_parallel_shard_degree, 1)
        self.trainer_dp_degree = (
            trainer_parallelism.data_parallel_replicate_degree * dp_shard
        )

        max_num_seqs = config.max_num_seqs_per_generator_dp_rank
        logger.info("max_num_seqs=%d per generator DP rank", max_num_seqs)

        # The generators' Mooncake Store master runs on this (the controller's)
        # host until this process exits.
        mooncake_master_address = (
            start_master() if config.generator.engine.uses_mooncake_store else None
        )

        with sl.log_trace_span("mesh_spawn"):
            actor_system = await self._build_actor_system()
            self.actor_system = actor_system
            await actor_system.provision(
                trainer_parallelism=config.trainer.parallelism,
                generator_parallelism=config.generator.parallelism,
                num_generators=config.num_generators,
            )
            self.trainer = await actor_system.spawn_trainer(
                config.trainer,
                dp_degree=self.trainer_dp_degree,
                precision=config.precision,
                hf_assets_path=config.hf_assets_path,
                max_num_documents=config.async_loop.training_batch_builder.max_num_documents,
                output_dir=config.dump_folder,
                training_sample_builder=async_loop.training_batch_builder.training_sample_builder,
                microbatch_packer=async_loop.training_batch_builder.microbatch_packer,
                pad_id=self.tokenizer.eos_id,
                temperature=self._sampling.temperature,
                num_topk_logprobs=config.num_topk_logprobs,
                replays_kept_sets=config.generator.sampling.filters_vocab,
                vision_processor=config.vision_processor,
            )
            # TODO: torch.compile with aot_eager backend (inductor crashes the vLLM engine on the shared model path).
            self.generator_router = await actor_system.spawn_generator_router(
                config.generator_router,
                generator_config=config.generator,
                precision=config.precision,
                model_path=config.hf_assets_path,
                max_num_seqs=max_num_seqs,
                output_dir=config.dump_folder,
                vision_processor=config.vision_processor,
                mooncake_master_address=mooncake_master_address,
            )
            self.training_batch_builder = await actor_system.spawn_training_batch_builder(
                async_loop.training_batch_builder,
                num_tokens_per_microbatch_per_dp_rank=(
                    config.trainer.training.num_tokens_per_microbatch_per_dp_rank
                ),
                max_context_length=config.trainer.model.max_context_length,
                num_prompts_per_train_step=async_loop.num_prompts_per_train_step,
                dp_degree=self.trainer_dp_degree,
                num_pp_microbatches=(
                    config.trainer.parallelism.num_pp_microbatches
                    if config.trainer.parallelism.pipeline_parallel_degree > 1
                    else 1
                ),
                output_dir=config.dump_folder,
                enable_structured_logging=config.trainer.debug.enable_structured_logging,
                vision_processor=config.vision_processor,
            )

            await self._rollouter.setup_async(
                actor_system=actor_system,
                tokenizer_config=config.tokenizer,
                renderer_config=config.renderer,
                hf_assets_path=config.hf_assets_path,
                dump_dir=config.dump_folder,
                vision_processor_config=config.vision_processor,
            )
            # Each leader fetches its rollouts from the workers that keep them.
            await asyncio.gather(
                *(
                    leader.receive_rollout_workers.call_one(
                        self._rollouter.worker_handles_by_rank
                    )
                    for leader in self.trainer.leader_by_dp_rank
                )
            )

        if config.rollouter.worker.rdma_min_group_bytes is not None:
            logger.info(
                "Rollout groups of >= %d bytes stay in the rollout workers as RDMA objects; "
                "trainer DP replica leaders read them by RDMA",
                config.rollouter.worker.rdma_min_group_bytes,
            )

        if config.model_state_dict_transport is not None:
            with sl.log_trace_span("model_state_dict_transport_init"):
                await actor_system.initialize_model_state_dict_transport(
                    config.model_state_dict_transport
                )
        else:
            # Initialize TorchStore, which carries the model state dict from the trainer to the generators.
            with sl.log_trace_span("torchstore_init"):
                await actor_system.initialize_torchstore()

        # Resume: __init__ ran CheckpointManager.load(); read back the restored
        # policy version and rollouter state.
        self.start_step, resume_state = await asyncio.gather(
            self.trainer.rank0.get_policy_version.call_one(),
            self.trainer.rank0.get_resume_state.call_one(),
        )
        if resume_state is not None:
            self._rollouter.load_state_dict(resume_state)
            logger.info("Restored RL dataloader state")
            # TODO: Replay cached finished rollouts instead of regenerating all
            # pending prompts after resume.
        elif self.start_step > 0:
            logger.warning(
                "Resumed at step %d without RL data state; the prompt stream "
                "restarts from the beginning.",
                self.start_step,
            )
        if self.start_step > 0:
            logger.info(f"Resuming RL training from step {self.start_step}")

        # Start each generator's engine loop on all ranks once, before any
        # rank-0-only generate / pull (rank 0 drives the followers through this
        # loop, so every rank must be running it first).
        with sl.log_trace_span("generator_start_engine_loop"):
            await self.generator_router.start_engine_loop.call_one()

        # Initial push and pull: generators pull the trainer's trainable weights at
        # start_step; they load the frozen ones (e.g. a LoRA base) from
        # `generator.checkpointer`.
        with sl.log_trace_span("trainer_push_model_state_dict"):
            await self.trainer.all_ranks.push_model_state_dict.call()
        with sl.log_trace_span("generator_pull_model_state_dict"):
            await self.generator_router.pull_model_state_dict.call_one(self.start_step)

    @sl.log_trace_span("_collect_validation_rollouts")
    async def _collect_validation_rollouts(
        self,
        *,
        samples: list[object],
        sampling: SamplingConfig,
        num_samples_per_prompt: int,
        step: int,
    ) -> tuple[list[RolloutGroup], list[m.Metric]]:
        """Run each held-out prompt `num_samples_per_prompt` times concurrently and emit validation metrics.

        Example: 2 prompts x 2 samples with rewards [[1, 0], [0, 0]]:

            validation_reward/_mean           0.25   # mean over all 4 rollouts
            validation_reward/best_of_2/mean  0.5    # best rollout per prompt, averaged (n > 1 only)
        """
        generate = self._make_generate_fn()
        release_session_fn = self._make_release_session_fn()
        # Each id is used once, so validations that run at the same time never share one.
        group_ids = [next(self._validation_group_ids) for _ in samples]
        # TODO(naming): reserve "sample" for TrainingSample; rename the rollouter's raw-prompt "sample" -> "prompt"/"data_input".
        group_results = await asyncio.gather(
            *(
                self._rollouter.run_group_rollouts(
                    generate_fn=generate,
                    release_session_fn=release_session_fn,
                    sample=sample,
                    group_id=group_id,
                    group_size=num_samples_per_prompt,
                    sampling=sampling,
                    is_validation=True,
                )
                for group_id, sample in zip(group_ids, samples, strict=True)
            ),
            return_exceptions=True,
        )
        # Drop the generators' pinned cache salts and held KV for these groups.
        await self.generator_router.release_groups.call_one(group_ids)

        # Keep the groups that succeeded; log + count the ones that raised.
        rollout_groups: list[RolloutGroup] = []
        num_failed_groups = 0
        for group_id, result in zip(group_ids, group_results, strict=True):
            if isinstance(result, BaseException):
                if (error_from_rdma := rdma_error(result)) is not None:
                    raise error_from_rdma from result
                logger.error(
                    f"validation group {group_id} (step={step}) failed; dropping",
                    exc_info=(type(result), result, result.__traceback__),
                )
                num_failed_groups += 1
                continue
            # A validation group's metadata holds its rewards and metrics.
            rollout_group_metadata, _ = result
            rollout_groups.append(rollout_group_metadata.group)

        # The rollout workers computed each group's metrics (`run_and_record_group`).
        metrics = [metric for group in rollout_groups for metric in group.metrics]
        # Training logs the same turn metrics, so prefix validation's to keep them apart in W&B:
        #   generator/queue_time_ms -> validation_generator/queue_time_ms
        #   math_verify/timeouts    -> validation_math_verify/timeouts
        # The workers already named every other key validation/* or validation_reward*.
        for index, metric in enumerate(metrics):
            if not metric.key.startswith("validation"):
                metrics[index] = m.Metric(f"validation_{metric.key}", metric.value)
        metrics.append(
            m.Metric("validation/group_failures", m.Sum(float(num_failed_groups)))
        )
        if num_samples_per_prompt > 1:
            # Equals pass@n when rewards are 0/1. A prompt with no scored rollout is left out.
            best_rewards = []
            for group in rollout_groups:
                rewards = [
                    rollout.reward
                    for rollout in group.rollouts
                    if rollout.reward is not None
                ]
                if rewards:
                    best_rewards.append(max(rewards))
            metrics.append(
                m.Metric(
                    f"validation_reward/best_of_{num_samples_per_prompt}",
                    m.Mean.from_list(best_rewards),
                )
            )
        return rollout_groups, metrics

    @sl.log_trace_span("validate")
    async def validate(self, *, step: int) -> list[m.Metric]:
        """Run validation on held-out prompts.

        Args:
            step: Training step this validation starts at.

        Returns:
            Validation rollout metrics, generation metrics, validation timing,
            and the step it started at.
        """
        t_validate_start = time.perf_counter()
        validation = self.config.async_loop.validation
        steps = validation.steps
        if steps == 0:  # skip validation (e.g. loss guard CI)
            return []
        logger.info(f"Validation started at step {step}")
        # TODO: read prompts as slots free up and drop each once its metrics are folded, instead of
        # reading every prompt first. That also bounds the slots a validation takes in the generators and
        # in a rollouter's own limit. Do it when validation moves out of the controller.
        # Off the event loop: training runs meanwhile, and building the dataset can take seconds.
        samples = await asyncio.to_thread(self._rollouter.get_validation_samples, steps)
        # Validation rollouts are never trained, so skip the top-k transport.
        sampling = replace(
            self._sampling, temperature=validation.temperature, num_topk_logprobs=0
        )

        rollout_groups, validation_metrics = await self._collect_validation_rollouts(
            samples=samples,
            sampling=sampling,
            num_samples_per_prompt=validation.num_samples_per_prompt,
            step=step,
        )

        t_validate_s = time.perf_counter() - t_validate_start
        validation_metrics.append(m.Metric("timing/validate", m.NoReduce(t_validate_s)))
        validation_metrics.append(
            m.Metric("validation/started_at_step", m.NoReduce(step))
        )
        return validation_metrics

    async def run(self) -> None:
        """Start every async loop and run until training completes or a stage crashes.

        Producers (_data_input_loop, _rollout_loop[N], _training_batch_builder_loop) loop forever,
        and _generator_loop waits for the generators' engine loops, which run until close;
        _trainer_loop is the only finite loop -- it runs num_training_steps, then returns, which
        drives shutdown. _generator_loop watches the training loop only: an engine loop that dies
        during the validation after training shows up as failed validation rollouts.

        Shutdown (healthy):  _trainer_loop finishes N steps -> run() finally ->
          group_buffer.close()  (wakes _data_input_loop / _rollout_loop / _training_batch_builder_loop blocked on the buffer)
          -> task.cancel()      (wakes anything blocked on training_batch_queue.put/get; close does NOT wake these)
          -> gather(..., return_exceptions=True)
          -> _maybe_validate_after_training()  (logs ended validations; runs the one after training)
        Shutdown (crash):    any loop raises -> appears in `done` -> run() re-raises -> same finally.
        """
        # Setup objects (modules, configs, dataset, actor handles) live until exit. Freeze them
        # so full GCs skip them: ~1M objects, ~0.5 s per full GC (Python 3.12, x86).
        GarbageCollector.freeze(
            "Full GC before freezing the controller's setup objects"
        )
        # Start measuring after setup and the freeze: both hold the loop.
        self._event_loop_lag = m.EventLoopLag("controller")

        async_loop = self.config.async_loop
        num_training_steps = async_loop.num_training_steps
        logger.info(f"Running {num_training_steps} steps of async RL training")

        sl.log_trace_instant("training_start")

        # Trainer policy version, seeded from the resumed step; advances at each optimizer step.
        self._trainer_policy_version = self.start_step

        # Depth (S + 1) * P targets the mean policy age; the window caps the max age.
        max_active_rollout_groups = async_loop.max_active_rollout_groups
        window_size = async_loop.window_size
        logger.info(
            f"max_active_rollout_groups={max_active_rollout_groups}, "
            f"target_offpolicy_steps={async_loop.target_offpolicy_steps}, "
            f"windowed_fifo_batches={async_loop.windowed_fifo_batches}, "
            f"max_offpolicy_steps={async_loop.max_offpolicy_steps}"
        )

        self._group_buffer = async_loop.group_buffer.build(
            max_active_rollout_groups=max_active_rollout_groups,
            window_size=window_size,
        )

        # training_batch_queue
        training_batch_queue: asyncio.Queue[
            TrainingBatchPlan | Exception | None
        ] = asyncio.Queue(maxsize=1)

        # rollout_loop
        generate_fn = self._make_generate_fn()
        release_session_fn = self._make_release_session_fn()

        # One rollout loop per group that can be in flight at once (`max_active_rollout_groups`).
        # A loop is an asyncio task: it rolls out one group at a time, on the worker the rollouter picks.
        # TODO: support warm start
        rollout_tasks = [
            asyncio.create_task(
                self._rollout_loop(
                    group_buffer=self._group_buffer,
                    generate_fn=generate_fn,
                    release_session_fn=release_session_fn,
                ),
                name=f"rollout_loop_{loop_index}",
            )
            for loop_index in range(max_active_rollout_groups)
        ]

        # data_input_loop
        data_input_task = asyncio.create_task(
            self._data_input_loop(self._group_buffer), name="data_input"
        )

        # training_batch_builder_loop
        training_batch_builder_task = asyncio.create_task(
            self._training_batch_builder_loop(
                training_batch_queue=training_batch_queue
            ),
            name="training_batch_builder",
        )

        # trainer_loop
        trainer_task = asyncio.create_task(
            self._trainer_loop(
                training_batch_queue, num_training_steps=num_training_steps
            ),
            name="trainer",
        )

        # Engine loops run until the generators close, so this ends only if one stops mid-run.
        # Otherwise a crashed generator would only show up as failed rollouts.
        generator_task = asyncio.create_task(
            self._generator_loop(), name="generator_wait_engine_loop"
        )

        # run everything until trainer finishes its number of steps
        # or some other loop breaks
        background_tasks = [
            data_input_task,
            *rollout_tasks,
            training_batch_builder_task,
            generator_task,
        ]
        try:
            # TODO: on resume, restart the validation that was still running when the previous run
            # stopped. The checkpoint doesn't record it, so it is lost unless the start step is due.
            self._maybe_start_validation(step=self.start_step)
            done, _ = await asyncio.wait(
                [trainer_task, *background_tasks], return_when=asyncio.FIRST_COMPLETED
            )
            # The trainer is the finite clock: it runs num_training_steps then returns -> training is done.
            # Producers loop forever, so a producer in `done` means it crashed (await re-raises) or wrongly
            # returned cleanly (the RuntimeError). Check producers even when the trainer also finished this
            # wakeup, so a simultaneous producer crash isn't hidden behind the finished trainer.
            for task in done:
                if task is trainer_task:
                    continue
                await task  # raises if task crashed; returns if task ended cleanly
                raise RuntimeError(f"{task.get_name()} exited unexpectedly")
            if trainer_task in done:
                await trainer_task
        finally:
            # Graceful first: buffer.close() (awaited) wakes loops blocked on the buffer so they return.
            # Then cancel covers anything blocked on the queue (which close does not wake); gather awaits all.
            # Cancel the validations too: `_validation_tasks` holds every validation not logged yet. On a
            # healthy end, a validation that already ended keeps its result for the call after training. A
            # cancelled validation is never logged, and its groups stay pinned in the generators. Its rollouts
            # keep running until close() if the rollouter shields them (the base Rollouter does).
            # TODO: abort a cancelled validation's rollouts and release its groups. The generators have no abort
            # path yet.
            await self._group_buffer.close()
            # TODO: cancelling stops only the controller's waits. The remote pull can still run
            # while close() tears down the actors.
            for task in (
                *background_tasks,
                trainer_task,
                *self._validation_tasks,
                *self._model_state_dict_pull_tasks,
            ):
                task.cancel()
            await asyncio.gather(
                *background_tasks,
                trainer_task,
                *self._validation_tasks,
                *self._model_state_dict_pull_tasks,
                return_exceptions=True,
            )
            self._rollout_group_refs_by_id.clear()
            self._event_loop_lag.close()

        await self._maybe_validate_after_training(step=num_training_steps)

    async def _generator_loop(self) -> None:
        """Wait until every generator's engine loop exits; raise as soon as one crashes."""
        await self.generator_router.wait_engine_loop.call_one()

    def _should_validate(self, step: int) -> bool:
        """Whether a validation comes due at `step`: step 0 if `validate_at_step_0`, else each multiple
        of `freq`. `_maybe_start_validation` still starts none at the last step."""
        validation = self.config.async_loop.validation
        if step == 0:
            return validation.validate_at_step_0
        return validation.freq is not None and step % validation.freq == 0

    def _log_ended_validations(self, *, step: int) -> None:
        """Log, at `step`, the validations that ended. A failed one raises here; a cancelled one is never
        logged."""
        for task in [task for task in self._validation_tasks if task.done()]:
            self._validation_tasks.remove(task)
            if task.cancelled():
                logger.info(f"{task.get_name()} was cancelled: training ended first")
                continue
            self.metrics_processor.log(
                step=step, metrics=task.result(), is_validation=True
            )

    def _maybe_start_validation(self, *, step: int) -> None:
        """Log the validations that ended, then start the due validation as a task. Never waits.

        Called at the start step and after each training step. A validation that comes due while another
        runs waits for it if `defer_new_if_not_finished`; steps that come due while it waits add no extra
        one. No validation starts at the last step: training ends right after.
        """
        self._log_ended_validations(step=step)
        if step >= self.config.async_loop.num_training_steps:
            return
        should_validate = self._should_validate(step)
        must_wait = (
            self.config.async_loop.validation.defer_new_if_not_finished
            and bool(self._validation_tasks)
        )
        if should_validate and must_wait:
            logger.info(
                f"Validation due at step {step} waits for the running one to end"
            )
        self._has_pending_validation = self._has_pending_validation or should_validate
        if self._has_pending_validation and not must_wait:
            self._validation_tasks.append(
                asyncio.create_task(
                    self.validate(step=step),
                    name=f"validation started at step {step}",
                )
            )
            self._has_pending_validation = False

    async def _maybe_validate_after_training(self, *, step: int) -> None:
        """Log the validations that ended, then run one more on the final policy if
        `validate_after_training`, and log it. run() calls it after cancelling the running ones.
        """
        self._log_ended_validations(step=step)
        if self.config.async_loop.validation.validate_after_training:
            metrics = await self.validate(step=step)
            self.metrics_processor.log(step=step, metrics=metrics, is_validation=True)

    async def _data_input_loop(self, group_buffer: RolloutGroupWorkBuffer) -> None:
        """produces a RolloutGroupWork into group_buffer.
        waits for:    a free active slot (group_buffer.wait_for_slot)
        unblocked by: _trainer_loop release_active_groups(num_prompts_per_train_step, "trained")
            after the pull (and _training_batch_builder_loop
            release_active_groups(1,"untrainable_group"))

        Separate from `_rollout_loop`, so slow data prep (e.g. on-the-fly question generation) overlaps
        generation instead of serializing in front of it.
        """
        # TODO(perf): Slots are current released in batches, while this loop is a single producer.
        # we could a) increase the number of threads; b) revisit how we release slots and see if we
        # can release them in _training_batch_builder_loop while still preserving max offpolicy
        # steps. finally, c) we need to check how will this data input loop truly overlaps with the
        # rollout loop.
        while await group_buffer.wait_for_slot():
            with sl.log_trace_span("get_training_sample"):
                # to_thread: Dont block on dataset reads
                index, sample = await asyncio.to_thread(
                    self._rollouter.get_training_sample
                )
            await group_buffer.add_work(
                RolloutGroupWork(
                    group_id=index,
                    sample=sample,
                )
            )
        logger.info("Buffer closed; data input loop stopping")

    async def _rollout_loop(
        self,
        *,
        group_buffer: RolloutGroupWorkBuffer,
        generate_fn: GenerateFn,
        release_session_fn: ReleaseSessionFn,
    ) -> None:
        """Generate + score one group at a time; a failed group becomes an empty group + a failure metric.

        Staleness is bounded by the buffer's active-slot budget. The rollout worker computes the group's
        rollout metrics and records its rollouts before any drop, so dropped groups stay inspectable on disk
        (see `BaseRolloutWorker.run_and_record_group`).

        consumes: a WAITING RolloutGroupWork (group_buffer.claim_next)
            waits for:    a claimable WAITING entry
            unblocked by: _data_input_loop group_buffer.add_work()
        produces: RolloutGroupMetadata (group_buffer.finalize_work); the group stays in its rollout
            worker, and its ref in `_rollout_group_refs_by_id` until its step (or until the training batch builder
            finds it untrainable)
            waits for:    nothing (admits its own claimed slot)
            unblocked by: n/a
        """
        while True:
            work = await group_buffer.claim_next()
            if work is None:  # group_buffer closed/shutdown signal
                logger.info("Buffer closed; rollout loop stopping")
                return
            try:
                with sl.log_trace_span("rollout_group"):
                    (
                        rollout_group_metadata,
                        ref,
                    ) = await self._rollouter.run_group_rollouts(
                        generate_fn=generate_fn,
                        release_session_fn=release_session_fn,
                        sample=work.sample,
                        group_id=work.group_id,
                        group_size=self.config.async_loop.num_samples_per_prompt,
                        sampling=self._sampling,
                        is_validation=False,
                    )
            except Exception as error:
                if (error_from_rdma := rdma_error(error)) is not None:
                    raise error_from_rdma from error
                logger.exception(f"rollout group {work.group_id} failed; dropping")
                # Its worker may have kept it before the failure. As an empty group it is
                # untrainable, so `_training_batch_builder_loop` releases it to the workers like any other.
                rollout_group_metadata = RolloutGroupMetadata.from_group(
                    RolloutGroup(
                        group_id=work.group_id,
                        rollouts=[],
                        metrics=[m.Metric("rollout/group_failures", m.Sum(1.0))],
                    )
                )
                ref = None
            # The group makes no more generation calls, so its cache salts can go.
            await self.generator_router.release_groups.call_one([work.group_id])
            if ref is not None:
                self._rollout_group_refs_by_id[work.group_id] = ref
            await group_buffer.finalize_work(rollout_group_metadata)
            del rollout_group_metadata, ref, work

    async def _training_batch_builder_loop(
        self,
        *,
        training_batch_queue: "asyncio.Queue[TrainingBatchPlan | Exception | None]",
    ) -> None:
        """Send each finalized group's metadata to the training batch builder actor and queue each
        training batch it returns. Release an untrainable group; `_trainer_loop` sends the others'
        refs.

        On a clean close/shutdown the group_buffer drains and returns None; we forward a `None` sentinel
        so the trainer stops.

        consumes: the oldest FINALIZED group inside the window (group_buffer.take_finalized)
            waits for:    a group inside the window becoming FINALIZED (any group when windowed_fifo_batches is None)
            unblocked by: _rollout_loop[N] group_buffer.finalize_work()
        produces: TrainingBatchPlan (training_batch_queue.put)
            waits for:    a free training_batch_queue slot (maxsize=1)
            unblocked by: _trainer_loop training_batch_queue.get(), or its get_nowait() of the
                          next plan before forward/backward (read-ahead)
        """
        while True:
            rollout_group_metadata = await self._group_buffer.take_finalized()
            if rollout_group_metadata is None:  # closed and drained
                logger.info("Buffer drained; training batch builder loop stopping")
                break
            # We put a group in. We may get a plan back
            # if there are enough accumulated trainable groups to return one.
            with sl.log_trace_span("training_batch_builder_add_group"):
                (
                    maybe_plan,
                    group_is_trainable,
                ) = await self.training_batch_builder.add_group.call_one(
                    rollout_group_metadata=rollout_group_metadata
                )
            if not group_is_trainable:
                # A failed group has no ref.
                self._rollout_group_refs_by_id.pop(
                    rollout_group_metadata.group.group_id, None
                )
                await self._release_groups(
                    [rollout_group_metadata.group.group_id], reason="untrainable_group"
                )
            del rollout_group_metadata
            if maybe_plan is not None:
                await training_batch_queue.put(maybe_plan)
        await training_batch_queue.put(None)
        # TODO(async-rl): if finite datasets are supported, drain a final partial batch here.

    async def _trainer_loop(
        self,
        training_batch_queue: "asyncio.Queue[TrainingBatchPlan | Exception | None]",
        *,
        num_training_steps: int,
    ) -> None:
        """Run num_training_steps optimizer steps: train one planned batch, push the trainer's model
        state dict, then pull it into the generators, log metrics.

        The pull of policy N overlaps forward/backward N+1; the push before it does not:

            Controller: if plan N+1 is already queued, take it
            Trainer:    forward/backward N
                          (Controller, meanwhile: send plan N+1's columns)
            Controller: if it took plan N+1, start its prefetchers
                          |-> Trainer leaders: read, build samples, pack plan N+1's first groups
            Trainer:    optimizer N -> policy N
            Controller: await pull N-1     (push N must not overwrite pushed weights mid-pull)
            Controller: await push N       (forward/backward N+1 would hold back its reply; see the await)
            Controller: start pull N -> release groups, in the background
                          |-> Generators: load policy N (cpu_prefetch: prefetch it into pinned CPU memory first)
                          |-> Group buffer: admit the next rollout groups
            Trainer:    forward/backward N+1

        See `Generator.load_model_state_dict` for how a generator applies the load between steps.

        Impact on off-policiness: no sample is born stale, because the buffer admits new rollout
        groups only after the generators load the new policy.

        A failed pull puts its error into `training_batch_queue`, so this loop raises it at
        its next wait for a plan instead of waiting forever. If that plan is already queued, the
        error is raised where this loop awaits the pull instead.

        consumes: a TrainingBatchPlan (training_batch_queue.get, or get_nowait for read-ahead)
            waits for:    a TrainingBatchPlan in the queue
            unblocked by: _training_batch_builder_loop training_batch_queue.put()
        """
        # The previous step's pull, returning its wall time; None before the first.
        pull_task: asyncio.Task[float] | None = None
        # The plan the previous step took from the queue before its forward/backward, with its
        # columns sent and its trainer prefetchers started (`_read_ahead`).
        read_ahead: _ReadAhead | None = None
        for step in range(self.start_step + 1, num_training_steps + 1):
            sl.set_step(step)  # propagate the step counter to the actors
            with sl.log_trace_span("sync_log_step"):
                await self.trainer.all_ranks.sync_log_step.call(step)
                await self.generator_router.sync_log_step.call_one(step)
                # Not awaited: it would wait behind an in-flight add_group.
                self.training_batch_builder.sync_log_step.broadcast(step)
                await self._rollouter.sync_log_step(step)
            step_timer = MetricsTimer()

            with (
                sl.log_trace_span("train_step"),
                step_timer.record("timing/step/total"),
            ):
                # Waits for a TrainingBatchPlan to be ready (or None on shutdown).
                with (
                    sl.log_trace_span("wait_for_training_batch"),
                    step_timer.record("timing/step/wait_for_training_batch"),
                ):
                    if read_ahead is None:
                        plan = await training_batch_queue.get()
                    else:
                        plan = read_ahead.plan
                # This step's columns went and its prefetchers started during the previous step.
                read_ahead_started = read_ahead is not None
                read_ahead = None

                # A failed pull put its error here (`_pull_model_state_dict_and_release_groups`).
                if isinstance(plan, Exception):
                    raise plan
                if plan is None:
                    logger.info(
                        "Training batch builder closed and drained; stopping training"
                    )
                    break

                # Policy age is computed HERE, at consumption time, against the live trainer version, so it is
                # faithful to what this step trains on -- not the version when the batch was planned.
                policy_age_panel = compute_policy_age_metrics(
                    trainer_policy_version=self._trainer_policy_version,
                    min_policy_versions=plan.min_policy_versions,
                    target_offpolicy_steps=(
                        self.config.async_loop.target_offpolicy_steps
                    ),
                    max_offpolicy_steps=self.config.async_loop.max_offpolicy_steps,
                )

                # TODO(async): can't stream microbatches (interleave pack->train) -- the loss is normalized by
                #   global counts over ALL microbatches, needed before any fwd/bwd. To
                #   support streaming, accumulate raw loss/token counts across microbatches and scale before optimizer.
                # Unless the previous step sent this step's columns and started its prefetchers
                # (`_read_ahead`: off-policy runs whose plan was queued in time), the columns go
                # now, and the first microbatch group waits for the leaders' reads, sample building
                # and packing.
                with (
                    sl.log_trace_span("send_replica_columns"),
                    step_timer.record("timing/step/send_replica_columns"),
                ):
                    if not read_ahead_started:
                        await self._send_replica_columns(plan)
                # If the training batch builder already queued the next plan (trainer-bound off-policy runs usually
                # have it by now; on-policy, its groups wait for this step's pull), take it and send its
                # columns while forward/backward runs.
                next_columns = (
                    self._start_sending_next_columns(training_batch_queue)
                    if step < num_training_steps
                    else None
                )
                try:
                    with (
                        sl.log_trace_span("forward_backward"),
                        step_timer.record("timing/step/forward_backward"),
                    ):
                        fwd_bwd_results = await asyncio.gather(
                            *(
                                trainer_at_dp_rank.forward_backward.call(
                                    num_microbatch_groups=len(plan.microbatch_groups),
                                    global_loss_token_counts=plan.global_loss_token_counts,
                                    global_routing_token_counts=(
                                        plan.global_routing_token_counts
                                    ),
                                )
                                for trainer_at_dp_rank in self.trainer.by_dp_rank
                            )
                        )
                        # Under PP, only trainer ranks holding the last stage
                        # compute the loss; the others return None.
                        fwd_bwd_metrics = next(
                            rank_metrics
                            for rank_metrics in fwd_bwd_results[0].values()
                            if rank_metrics is not None
                        )

                        if not math.isfinite(fwd_bwd_metrics["loss/mean"]):
                            logger.error("Loss is NaN/Inf; training diverged")
                            break

                    # If it took the next plan, start its trainer prefetchers now, so the leaders'
                    # reads, sample building and first packs overlap this step's optimizer step, pull
                    # wait and push. The timer is what stays exposed: the rest of the column
                    # send, and the start_prefetching calls.
                    with (
                        sl.log_trace_span("read_ahead"),
                        step_timer.record("timing/step/read_ahead"),
                    ):
                        if next_columns is not None:
                            read_ahead = await self._read_ahead(next_columns)
                finally:
                    # Every way out before the read-ahead finishes (an error, the NaN break)
                    # stops the next step's send, so it does not outlive the loop.
                    if next_columns is not None:
                        next_columns.cancel()

                with (
                    sl.log_trace_span("optim_step"),
                    step_timer.record("timing/step/optimizer"),
                ):
                    # Commit only at the checkpoint transaction boundary:
                    # doing it earlier could lose prompts if the process exits
                    # before the corresponding optimizer step is durable. The
                    # training batch builder includes every consumed group ID here, including
                    # metric-only zero-std groups excluded from model inputs.
                    self._rollouter.commit_training_sample_ids(plan.group_ids)
                    optimizer_result = self._get_rank_0_value(
                        await self.trainer.all_ranks.optim_step.call(
                            resume_state=self._rollouter.state_dict(),
                            last_step=(step == num_training_steps),
                        )
                    )
                self._trainer_policy_version = optimizer_result.policy_version

                # Await the generator model state dict pull to finish before the trainer's next push.
                with (
                    sl.log_trace_span("blocking_generator_pull_model_state_dict"),
                    step_timer.record(
                        "timing/step/blocking_generator_pull_model_state_dict"
                    ),
                ):
                    pull_s = await pull_task if pull_task is not None else 0.0

                # Finish the push before forward/backward N+1: forward/backward blocks the trainer's event loop,
                # so a push still running then would reply after it and start the pull late.
                # TODO: to hide the push, reply from the push's worker thread (or run forward_backward on a thread),
                # and order optimizer N+1 after the stage on the device, not with a host wait (TorchStore's put still
                # needs one). Worth it once timing/step/blocking_trainer_push_model_state_dict grows: today 0.12 s
                # vs a 45 s forward/backward (Qwen3.5-27B, 2 GB300 hosts).
                with (
                    sl.log_trace_span("blocking_trainer_push_model_state_dict"),
                    step_timer.record(
                        "timing/step/blocking_trainer_push_model_state_dict"
                    ),
                ):
                    push_start = time.perf_counter()
                    await self.trainer.all_ranks.push_model_state_dict.call()
                    push_s = time.perf_counter() - push_start

                # Overlap this step's pull -> group release with the next step's fwd/bwd.
                pull_task = asyncio.create_task(
                    self._pull_model_state_dict_and_release_groups(
                        optimizer_result.policy_version,
                        trainable_group_ids=plan.trainable_group_ids,
                        training_batch_queue=training_batch_queue,
                    )
                )
                self._model_state_dict_pull_tasks = [pull_task]

            # TODO(metrics): See if metrics are being computed at the right place. E.g. should we put all
            # rollout related metrics here, or move all of them to the rollouter.
            time_metrics = step_timer.flush()
            with sl.log_trace_span("metrics_log"):
                self.metrics_processor.log(
                    step=step,
                    is_validation=False,
                    metrics=[
                        *plan.metrics,
                        # 1 when this step's columns went and its prefetchers started during the
                        # previous step.
                        m.Metric(
                            "trainer/read_ahead", m.NoReduce(float(read_ahead_started))
                        ),
                        *[
                            m.Metric(key, m.NoReduce(value))
                            for key, value in fwd_bwd_metrics.items()
                        ],
                        *[
                            m.Metric(key, m.NoReduce(value))
                            for key, value in optimizer_result.metrics.items()
                        ],
                        *self._group_buffer.metrics(),
                        *time_metrics,
                        # The event loop's longest delay, and how many ms late it ran per second
                        *self._event_loop_lag.flush(),
                        *policy_age_panel,
                        # This step's push and the previous step's pull.
                        m.Metric(
                            "timing/weight_sync/trainer_push_model_state_dict",
                            m.NoReduce(push_s),
                        ),
                        m.Metric(
                            "timing/weight_sync/generator_pull_model_state_dict",
                            m.NoReduce(pull_s),
                        ),
                        *compute_perf_ratio_metrics(
                            num_global_valid_tokens=int(
                                plan.global_loss_token_counts.reshape(-1)[0]
                            ),
                            time_metrics=time_metrics,
                        ),
                    ],
                )

            self._maybe_start_validation(step=step)

        # Finish the last pull so generators hold the final weights for the validation after training
        # (`validate_after_training`).
        if pull_task is not None:
            await pull_task

    async def _send_replica_columns(self, plan: TrainingBatchPlan) -> None:
        """Send each DP replica's leader its column of `plan`. The leaders now hold the groups'
        refs."""
        assert self.trainer is not None
        columns = self._replica_columns(plan)
        for group_id in plan.trainable_group_ids:
            del self._rollout_group_refs_by_id[group_id]
        await asyncio.gather(
            *(
                leader.receive_replica_column.call_one(column)
                for leader, column in zip(
                    self.trainer.leader_by_dp_rank, columns, strict=True
                )
            )
        )

    def _start_sending_next_columns(
        self,
        training_batch_queue: "asyncio.Queue[TrainingBatchPlan | Exception | None]",
    ) -> asyncio.Task[_ReadAhead] | None:
        """If the training batch builder already queued the next plan, take it and start a task that sends its
        columns; else None, and the next step takes its plan itself. The task runs once the loop
        yields, after the `forward_backward` calls went out, so the pickling and the transfer
        overlap `forward_backward`. A column may reach a leader before or after `forward_backward`
        takes the current one; the leader keeps them in arrival order (`Trainer._replica_columns`).
        """
        try:
            plan = training_batch_queue.get_nowait()
        except asyncio.QueueEmpty:
            return None
        # A failed pull put its error here (`_pull_model_state_dict_and_release_groups`).
        if isinstance(plan, Exception):
            raise plan

        async def send() -> _ReadAhead:
            if plan is not None:
                await self._send_replica_columns(plan)
            return _ReadAhead(plan=plan)

        return asyncio.create_task(send())

    async def _read_ahead(self, next_columns: asyncio.Task[_ReadAhead]) -> _ReadAhead:
        """Finish sending the next step's columns and start its prefetchers on every trainer rank
        (`Trainer.start_prefetching`). A `None` plan (shutdown) passes through for the next step to
        stop on."""
        read_ahead = await next_columns
        if read_ahead.plan is not None:
            await self.trainer.all_ranks.start_prefetching.call(
                num_microbatch_groups=len(read_ahead.plan.microbatch_groups)
            )
        return read_ahead

    def _replica_columns(self, plan: TrainingBatchPlan) -> list[ReplicaColumn]:
        """Each DP replica's column of `plan`, with refs to the rollouts it names: a group's
        rollouts can land on several replicas, and each reads only the ones it trains on."""
        columns = []
        for dp_rank in range(self.trainer_dp_degree):
            microbatch_groups = [
                [row[dp_rank] for row in group] for group in plan.microbatch_groups
            ]
            rollout_ids_by_group_id: dict[int, set[int]] = {}
            for group in microbatch_groups:
                for microbatch_specs in group:
                    for spec in microbatch_specs:
                        rollout_ids_by_group_id.setdefault(
                            spec.rollout_id.group_id, set()
                        ).add(spec.rollout_id.rollout_id)
            columns.append(
                ReplicaColumn(
                    microbatch_groups=microbatch_groups,
                    rollout_group_refs=[
                        self._rollout_group_refs_by_id[group_id].select(rollout_ids)
                        for group_id, rollout_ids in rollout_ids_by_group_id.items()
                    ],
                )
            )
        return columns

    async def _pull_model_state_dict_and_release_groups(
        self,
        version: int,
        *,
        trainable_group_ids: list[int],
        training_batch_queue: "asyncio.Queue[TrainingBatchPlan | Exception | None]",
    ) -> float:
        """Load policy ``version`` into every generator, then release the step's
        ``trainable_group_ids`` to admit the next rollout groups; returns the pull's wall time in
        seconds."""
        try:
            with sl.log_trace_span("generator_pull_model_state_dict"):
                start = time.perf_counter()
                await self.generator_router.pull_model_state_dict.call_one(version)
                pull_s = time.perf_counter() - start
        except Exception as error:
            # No groups get admitted, so no batch follows: hand the error to `_trainer_loop`, which waits for one.
            # A full queue means `_trainer_loop` already has its batch and raises when it awaits this task.
            if not training_batch_queue.full():
                training_batch_queue.put_nowait(error)
            raise
        # TODO(perf): pull_model_state_dict awaits ALL generators before we release any buffer slots,
        #   so a generator that finishes its pull early idles until the slowest one. Investigate
        #   per-generator release (router surfaces each pull's completion -> release that generator's
        #   share / resume it early); needs the born-fresh invariant to hold per-generator, not globally.

        # Born-fresh: admit the next groups only now that the generators are on `version`, so a new
        # rollout starts at the current version (keeps policy_age within the derived freshness bound).
        await self._release_groups(trainable_group_ids, reason="trained")
        return pull_s

    async def _release_groups(self, group_ids: list[int], *, reason: str) -> None:
        """Free the groups' active slots (`RolloutGroupWorkBuffer.release_active_groups`) and tell
        every rollout worker: the one that keeps a group drops it, and the others ignore the id.
        Every leader's read of a trained group ends before its step's `forward_backward`
        returns, before this."""
        await self._group_buffer.release_active_groups(len(group_ids), reason=reason)
        self._rollouter.release_groups(group_ids)
