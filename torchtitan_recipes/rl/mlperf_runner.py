# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MLPerf Training v6.1 (`qwen35_397b_grpo`) recipe-local runner and `mllog` wrapper.

Wraps ``Controller`` outside core TorchTitan so no MLPerf code sits in
``TrainingEngine``, ``Controller``, or ``torchtitan/rl/train.py``. Requires the
optional ``mlperf-logging`` package (``pip install -r
torchtitan_recipes/rl/mlperf_requirements.txt``) only when ``MLPerfRun.Config`` is
instantiated.

Command to run::

    python3 -m torchtitan_recipes.rl.mlperf_runner \\
        --module my_mlperf_configs --config my_mlperf_run_config

``--output-dir``, ``--override``, ``--comm-backend`` and ``--resume-step`` raise
here: they look for top-level fields (``dump_folder``, ``override``, ``trainer``)
that ``MLPerfRun.Config`` doesn't have. Set them on its ``controller_config`` in
the recipe instead.
"""

from __future__ import annotations

if __name__ == "__main__":
    # Apply process env defaults (e.g. CUDA allocator config) before importing torch.
    from torchtitan.rl._env import apply_env_defaults

    apply_env_defaults()

import asyncio
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import get_args, Literal, TYPE_CHECKING

from torchtitan.components.optim.optimizer import AdamW
from torchtitan.config import ConfigLoader, Configurable
from torchtitan.observability import structured_logger as sl
from torchtitan.observability.logging import init_logger
from torchtitan.rl.controller.controller import Controller

if TYPE_CHECKING:
    from torchtitan.rl.actors.system import ActorSystem

logger = logging.getLogger(__name__)

# Pre-approved Closed-division formats (MLPerf Training rules v6.1).
Precision = Literal[
    "fp64",
    "fp32",
    "tf32",
    "fp16",
    "fp8",
    "mxfp6",
    "nvfp4",
    "mxfp4",
    "bfloat16",
    "int8",
    "uint8",
    "int4",
    "uint4",
]

_TARGET_PASS_AT_4 = 0.69
_REQUIRED_VALIDATION_TOP_P = 0.95
_MAX_CLOSED_INIT_MS = 30 * 60 * 1000


def draw_mlperf_seed() -> int:
    """Return a fresh 31-bit integer seed from ``os.urandom`` (non-repeating across runs)."""
    return int.from_bytes(os.urandom(4), "little") & 0x7FFF_FFFF


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _mlperf_config_keys(
    controller_config: Controller.Config,
    *,
    max_trajectory_age_steps: int | None,
) -> dict[str, int | float | str]:
    """Extract all v6.1 ``qwen35_397b_grpo`` hyperparameter and topology MLLOG keys.

    Key order matters for ``mlperf_logging``'s v6.1 compliance checker:
    ``global_batch_size`` must precede ``opt_base_learning_rate``,
    ``opt_gradient_clip_norm``, and ``num_generations_per_prompt``;
    ``num_prompts_per_step`` must precede ``num_generations_per_prompt``.
    """
    async_loop = controller_config.async_loop
    validation = async_loop.validation
    trainer = controller_config.trainer
    trainer_p = trainer.parallelism
    gen_p = controller_config.generator.parallelism
    gen_sampling = controller_config.generator.sampling

    gbs = async_loop.num_prompts_per_train_step * async_loop.num_samples_per_prompt
    if trainer_p.data_parallel_shard_degree < 1:
        raise ValueError(
            "MLPerf v6.1 requires an explicit positive data_parallel_shard_degree "
            f"(not -1 auto-sharding), got {trainer_p.data_parallel_shard_degree}"
        )
    dp_degree = (
        trainer_p.data_parallel_shard_degree * trainer_p.data_parallel_replicate_degree
    )
    if gbs % dp_degree != 0:
        raise ValueError(
            f"global_batch_size ({gbs}) must be divisible by trainer DP degree ({dp_degree})"
        )

    age_bound = (
        max_trajectory_age_steps
        if max_trajectory_age_steps is not None
        else async_loop.max_offpolicy_steps
    )
    if age_bound is None or age_bound < 1:
        raise ValueError(
            "MLPerf v6.1 requires a positive integer max_trajectory_age_steps; "
            f"set max_trajectory_age_steps or async_loop.windowed_fifo_batches, got {age_bound!r}"
        )

    seed = trainer.debug.seed
    generator_seed = controller_config.generator.debug.seed
    if seed is None or generator_seed != seed:
        raise ValueError(
            "MLPerf v6.1 requires one explicit integer seed; set trainer.debug.seed "
            "and generator.debug.seed to the same value (e.g. draw_mlperf_seed()), "
            f"got {seed!r} and {generator_seed!r}"
        )

    if validation.steps < 1:
        raise ValueError(
            f"MLPerf v6.1 requires a positive eval_samples (validation.steps), got {validation.steps}"
        )

    optimizers = trainer.optim.optimizer.optimizers
    if len(optimizers) != 1 or not isinstance(optimizers[0], AdamW.Config):
        raise ValueError(
            f"MLPerf qwen35_397b_grpo requires a single AdamW.Config optimizer, got {optimizers!r}"
        )
    opt = optimizers[0]

    lr_sched = trainer.optim.lr_scheduler
    decay_schedule = (
        "constant" if lr_sched.min_lr_factor == 1.0 else lr_sched.decay_type
    )

    # Match Controller.validate(): validation.top_p overrides generator.sampling.top_p.
    val_top_p = validation.top_p if validation.top_p is not None else gen_sampling.top_p
    if val_top_p != _REQUIRED_VALIDATION_TOP_P:
        raise ValueError(
            f"MLPerf qwen35_397b_grpo requires validation top_p={_REQUIRED_VALIDATION_TOP_P}; "
            f"set async_loop.validation.top_p={_REQUIRED_VALIDATION_TOP_P}, got {val_top_p!r}"
        )

    return {
        "seed": seed,
        # Checker evaluates formulas referencing global_batch_size & num_prompts_per_step below.
        "global_batch_size": gbs,
        "num_prompts_per_step": async_loop.num_prompts_per_train_step,
        "num_generations_per_prompt": async_loop.num_samples_per_prompt,
        "max_sequence_length": trainer.model.max_context_length,
        "eval_samples": validation.steps,
        "train_samples": async_loop.num_training_steps * gbs,
        "init_checkpoint_step": 0,
        "max_steps": async_loop.num_training_steps,
        "opt_name": "adamw",
        "opt_base_learning_rate": opt.lr,
        "opt_adamw_beta_1": opt.betas[0],
        "opt_adamw_beta_2": opt.betas[1],
        "opt_adamw_epsilon": opt.eps,
        "opt_adamw_weight_decay": opt.weight_decay,
        "opt_gradient_clip_norm": trainer.optim.max_norm,
        "opt_learning_rate_warmup_steps": lr_sched.warmup_steps,
        "opt_learning_rate_decay_schedule": decay_schedule,
        "generation_training_rollout_temperature": gen_sampling.temperature,
        "generation_training_rollout_top_p": gen_sampling.top_p,
        "generation_validation_rollout_temperature": validation.temperature,
        "generation_validation_rollout_top_p": val_top_p,
        # Token-packed microbatches hold variable sample counts; v6.1 common/closed_common
        # schemas require positive integers with mbs * grad_accum * dp == global_batch_size.
        "gradient_accumulation_steps": gbs // dp_degree,
        "max_trajectory_age_steps": age_bound,
        "tensor_parallelism": trainer_p.tensor_parallel_degree,
        "pipeline_parallelism": trainer_p.pipeline_parallel_degree,
        "context_parallelism": trainer_p.context_parallel_degree,
        "expert_parallelism": trainer_p.expert_parallel_degree,
        "generation_tensor_parallelism": gen_p.tensor_parallel_degree,
        # Generators do not support PP (InferenceParallelismConfig has no PP axis).
        "generation_pipeline_parallelism": 1,
        "generation_expert_parallelism": gen_p.expert_parallel_degree,
        "micro_batch_size": 1,
    }


class MLPerfRun(Configurable):
    """Times one MLPerf v6.1 ``qwen35_397b_grpo`` run around a ``Controller``.

    Lifecycle::

        setup_async()            init_start + config keys -> controller.setup_async()
                                 -> init_stop, run_start (capped at +30 min), block_start
        run()                    controller.run() -> block_stop -> evaluate_final_policy()
        evaluate_final_policy()  step V: validate live final policy (eval_start/accuracy/stop)
                                 -> run_stop(status=success, time_ms=T_V) if pass@4 > 0.69

    Scores the live policy at ``V = ceil(2.5 + 3840 / GBS)`` (``num_training_steps == V``).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        org: str
        """Submitting organization name (``submission_org``)."""

        platform: str
        """Submitting system name (``submission_platform``)."""

        config_filename: str
        """Submitted config identifier (``config_filename``)."""

        lowest_numerical_precision_in_linear: Precision
        """Lowest pre-approved numerical format used in linear / GEMM compute."""

        lowest_numerical_precision_in_attn: Precision
        """Lowest pre-approved numerical format used in attention compute."""

        lowest_numerical_precision_in_comm: Precision
        """Lowest pre-approved numerical format used in collective communication."""

        controller_config: Controller.Config
        """RL ``Controller.Config`` that ``main()`` builds and wraps."""

        status: Literal["onprem", "cloud", "research"] = "onprem"
        """MLPerf submission status (``submission_status``)."""

        max_trajectory_age_steps: int | None = None
        """Optional explicit staleness bound when ``async_loop.windowed_fifo_batches`` is None."""

        log_file: str = "mlperf/result.txt"
        """Path relative to ``controller.config.dump_folder`` for ``:::MLLOG`` output."""

        def __post_init__(self) -> None:
            for field_name in (
                "lowest_numerical_precision_in_linear",
                "lowest_numerical_precision_in_attn",
                "lowest_numerical_precision_in_comm",
            ):
                value = getattr(self, field_name)
                if value not in get_args(Precision):
                    raise ValueError(
                        f"{field_name}={value!r} is not a pre-approved MLPerf format: "
                        f"{get_args(Precision)}"
                    )
            if not self.config_filename.strip():
                raise ValueError("config_filename must be a non-empty string")
            if (
                self.max_trajectory_age_steps is not None
                and self.max_trajectory_age_steps < 1
            ):
                raise ValueError(
                    "max_trajectory_age_steps must be >= 1, got "
                    f"{self.max_trajectory_age_steps}"
                )
            try:
                import mlperf_logging  # noqa: F401  # pyrefly: ignore[missing-import]
            except ModuleNotFoundError as error:
                if error.name != "mlperf_logging":
                    raise
                raise ModuleNotFoundError(
                    "MLPerf logging needs the optional mlperf-logging package: "
                    "pip install mlperf-logging==4.1.69",
                    name="mlperf_logging",
                ) from error

    def __init__(self, config: Config, *, controller: Controller) -> None:
        from mlperf_logging.mllog.mllog import (  # pyrefly: ignore[missing-import]
            MLLogger,
        )

        async_loop = controller.config.async_loop
        validation = async_loop.validation
        self.config = config
        self.controller = controller
        self.global_batch_size = (
            async_loop.num_prompts_per_train_step * async_loop.num_samples_per_prompt
        )
        # Earliest legal eval step: CEIL(2.5 + 3840 / GBS) (MLPerf v6.1 training_rules.adoc:510,678).
        self.first_eval_step = math.ceil(2.5 + 3840 / self.global_batch_size)

        if (
            validation.freq is not None
            or validation.validate_at_step_0
            or validation.validate_after_training
        ):
            raise ValueError(
                "MLPerf evaluates after training; set validation.freq=None, "
                "validate_at_step_0=False, and validate_after_training=False"
            )
        if validation.num_samples_per_prompt != 4:
            raise ValueError(
                "qwen35_397b_grpo scores pass@4; got "
                f"validation.num_samples_per_prompt={validation.num_samples_per_prompt}"
            )
        if async_loop.num_training_steps != self.first_eval_step:
            raise ValueError(
                f"Live MLPerf eval requires num_training_steps == first_eval_step "
                f"({self.first_eval_step} at GBS {self.global_batch_size}), got "
                f"{async_loop.num_training_steps}; multi-step offline checkpoint reload "
                "is not yet implemented"
            )

        self.keys = _mlperf_config_keys(
            controller.config,
            max_trajectory_age_steps=config.max_trajectory_age_steps,
        )

        self.log_path = Path(controller.config.dump_folder, config.log_file)
        if self.log_path.exists() and '"init_start"' in self.log_path.read_text(
            encoding="utf-8"
        ):
            raise ValueError(
                f"{self.log_path} already holds an MLPerf run; use a fresh dump_folder"
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        # Write MLLOG lines to both log_path and stdout regardless of TITAN_LOG_LEVEL.
        python_logger = logging.getLogger(f"{__name__}.{self.log_path}")
        python_logger.handlers.clear()
        python_logger.propagate = False
        python_logger.setLevel(logging.INFO)
        python_logger.addHandler(logging.FileHandler(self.log_path, encoding="utf-8"))
        python_logger.addHandler(logging.StreamHandler(sys.stdout))
        self._mllogger = MLLogger(logger=python_logger)
        self._init_start_ms: int | None = None
        self._last_train_end_ms: int | None = None

    async def setup_async(self) -> None:
        """Emit ``init_start`` + config keys, run controller setup, then emit ``run_start``."""
        self._init_start_ms = _now_ms()
        self._mllogger.start("init_start", time_ms=self._init_start_ms)

        cfg = self.config
        disclosure = {
            "submission_benchmark": "qwen35_397b_grpo",
            "submission_division": "closed",
            "submission_org": cfg.org,
            "submission_platform": cfg.platform,
            "submission_status": cfg.status,
            "config_filename": cfg.config_filename,
            "lowest_numerical_precision_in_linear": cfg.lowest_numerical_precision_in_linear,
            "lowest_numerical_precision_in_attn": cfg.lowest_numerical_precision_in_attn,
            "lowest_numerical_precision_in_comm": cfg.lowest_numerical_precision_in_comm,
        }
        for key, value in (*disclosure.items(), *self.keys.items()):
            self._mllogger.event(key, value)

        await self.controller.setup_async()
        if self.controller.start_step != 0:
            raise RuntimeError(
                "MLPerf runs must start from the pretrained checkpoint; "
                f"got start_step={self.controller.start_step}"
            )

        now_ms = _now_ms()
        latest_ms = self._init_start_ms + _MAX_CLOSED_INIT_MS - 1
        if now_ms > latest_ms:
            init_min = (now_ms - self._init_start_ms) / 60_000
            logger.warning(
                "MLPerf init took %.1f min (over 30 min cap); %.1f min count as run time",
                init_min,
                init_min - 30.0,
            )
            run_start_ms = latest_ms
        else:
            run_start_ms = now_ms

        self._mllogger.end("init_stop", time_ms=run_start_ms)
        self._mllogger.start("run_start", time_ms=run_start_ms)
        num_samples = (
            self.controller.config.async_loop.num_training_steps
            * self.global_batch_size
        )
        self._mllogger.start(
            "block_start",
            metadata={"samples_count": num_samples, "step": 0},
            time_ms=run_start_ms,
        )

    async def run(self) -> None:
        """Train through ``first_eval_step``, then evaluate the final policy."""
        await self.controller.run()
        self._last_train_end_ms = _now_ms()
        step = self.first_eval_step
        self._mllogger.end(
            "block_stop",
            metadata={
                "samples_count": step * self.global_batch_size,
                "step": step,
            },
            time_ms=self._last_train_end_ms,
        )
        await self.evaluate_final_policy()

    async def evaluate_final_policy(self) -> None:
        """Score the live final policy at ``first_eval_step`` and emit backdated ``run_stop``."""
        step = self.first_eval_step
        eval_samples = int(self.keys["eval_samples"])
        samples_count = step * self.global_batch_size
        metadata = {"samples_count": samples_count, "step": step}

        self._mllogger.start("eval_start", metadata=metadata)
        metrics = await self.controller.validate(step=step)
        self.controller.metrics_processor.log(
            step=step, metrics=metrics, is_validation=True
        )

        from torchtitan.rl.observability import metrics as rl_metrics

        best_of_4 = next(
            metric.value
            for metric in metrics
            if metric.key == "validation_reward/best_of_4"
        )
        if not isinstance(best_of_4, rl_metrics.Mean):
            raise TypeError(
                f"Expected Mean for validation_reward/best_of_4, got {type(best_of_4).__name__}"
            )
        if best_of_4.count != eval_samples:
            raise RuntimeError(
                f"pass@4 at step {step} covers {best_of_4.count:.0f} tasks; "
                f"expected eval_samples={eval_samples}"
            )
        accuracy = best_of_4.value / best_of_4.count
        self._mllogger.event(
            "eval_accuracy",
            accuracy,
            metadata={"samples_count": samples_count},
        )
        self._mllogger.end("eval_stop", metadata=metadata)

        if accuracy > _TARGET_PASS_AT_4:
            if self._last_train_end_ms is None:
                raise RuntimeError(
                    "evaluate_final_policy() requires run() to record train end time first"
                )
            self._mllogger.end(
                "run_stop",
                metadata={"status": "success", "samples_count": samples_count},
                time_ms=self._last_train_end_ms,
            )
            return

        self._mllogger.end(
            "run_stop",
            metadata={"status": "aborted", "samples_count": samples_count},
        )


async def main() -> ActorSystem | None:
    """Load an ``MLPerfRun.Config`` via ``ConfigLoader``, run training + eval, and close."""
    init_logger()
    config = ConfigLoader().load()
    if not isinstance(config, MLPerfRun.Config):
        raise ValueError(f"mlperf_runner expects an MLPerfRun.Config, got {config!r}")
    controller_cfg = config.controller_config
    sl.init_structured_logger(
        source="rl_controller",
        output_dir=controller_cfg.dump_folder,
        rank=0,
        enable=controller_cfg.trainer.debug.enable_structured_logging,
    )
    sl.log_trace_instant("structured_logger_started")

    rl_trainer: Controller = controller_cfg.build()
    try:
        runner = config.build(controller=rl_trainer)
        await runner.setup_async()
        await runner.run()
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Interrupted; attempting graceful shutdown...")
        raise
    finally:
        await rl_trainer.close()
    return rl_trainer.actor_system


if __name__ == "__main__":
    actor_system = asyncio.run(main())
    # Match torchtitan/rl/train.py: shut down Monarch cleanly before exiting without
    # interpreter finalization (pre-3.14 pthread_exit inside PyO3 aborts with exit 134).
    if actor_system is not None:
        actor_system.shutdown()
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
