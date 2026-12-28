# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import copy
import json
import logging
import os
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import timedelta

import torch
from torch.distributed.pipelining.schedules import (
    get_schedule_class,
    Schedule1F1B,
    ScheduleGPipe,
    ScheduleInterleaved1F1B,
    ScheduleLoopedBFS,
)

from torchtitan.components.checkpointer import DATALOADER
from torchtitan.components.data.loader import BaseDataLoader, DataloaderExhaustedError

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.components.loss import combine_loss_metrics
from torchtitan.components.tokenizer import BaseTokenizer, HuggingFaceTokenizer
from torchtitan.components.validator import BaseValidator, Validator
from torchtitan.config import (
    apply_overrides,
    Configurable,
    OverrideConfig,
    PrecisionConfig,
)
from torchtitan.config.format import format_config
from torchtitan.config.validation import validate_model_training_config
from torchtitan.distributed import utils as dist_utils
from torchtitan.models.base.model import BaseModel
from torchtitan.models.common.aux_loss import collect_aux_loss_metrics
from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.observability import structured_logger as sl
from torchtitan.observability.metrics import ensure_pp_loss_visible, MetricsProcessor
from torchtitan.observability.tensor_logger import TensorLogger
from torchtitan.training_engine import TrainingEngine


logger = logging.getLogger(__name__)


class Trainer(Configurable):
    """Dataset-driven training application that owns a :class:`TrainingEngine`.

    The trainer owns input, validation, and reporting policy. Its training engine
    owns model execution, optimization, checkpointing, profiling, and replay.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TrainingEngine.Config):
        """
        Default container for training configuration.
        """

        model: BaseModel.Config

        precision: PrecisionConfig = field(default_factory=PrecisionConfig)
        """Parameter, compute, and gradient-reduction dtypes of the model."""

        hf_assets_path: str = "./tests/assets/tokenizer"
        """
        Path to HF assets folder. This folder contains local copies of Hugging Face assets,
        including model weights in .safetensors format, the model.safetensor.index.json file
        (fqn to file mapping), the config.json file, generation_config.json, and tokenizer files.
        """

        metrics: MetricsProcessor.Config = field(
            default_factory=MetricsProcessor.Config
        )
        tensor_logger: TensorLogger.Config | None = None
        """Per-layer statistics of tensors that model code logs with
        ``torchtitan.observability.tensor_logger``. See its README."""
        tokenizer: BaseTokenizer.Config = field(
            default_factory=HuggingFaceTokenizer.Config
        )
        vision_processor: VisionProcessor.Config | None = None
        """The model's image and video preprocessing, e.g.
        ``VisionProcessor.Config(**QWEN3_5_VISION_PROCESSOR_KWARGS)`` with the
        settings next to the model's special tokens. Built once and handed to
        the dataloader, like the tokenizer. None: no image or video inputs."""
        dataloader: BaseDataLoader.Config = field(default_factory=BaseDataLoader.Config)
        validator: Validator.Config | None = None
        dump_folder: str = "./outputs"

        create_seed_checkpoint: bool = False
        """Initialize and save an unsharded model-only checkpoint, then exit."""

        override: OverrideConfig = field(default_factory=OverrideConfig)
        """Registered overrides applied to this config tree when the trainer is
        constructed."""

        def __post_init__(self):
            TrainingEngine.Config.__post_init__(self)
            if (
                self.dist_moe_runtime is not None
                and self.precision.param_dtype != "bfloat16"
            ):
                raise ValueError("Dist-MoE requires precision.param_dtype='bfloat16'")
            if self.debug.batch_invariant:
                raise ValueError(
                    "Batch-invariant mode is not needed in supervised learning."
                )

            if self.model is not None:
                validate_model_training_config(
                    self.model,
                    parallelism=self.parallelism,
                    training=self.training,
                    debug=self.debug,
                    activation_remat=self.activation_remat,
                    max_num_documents=self.dataloader.max_num_documents,
                )
            if self.create_seed_checkpoint and (
                self.checkpointer is None or self.checkpointer.load_only
            ):
                raise ValueError(
                    "create_seed_checkpoint requires a checkpointer with "
                    "load_only=False."
                )

            if self.tensor_logger is not None:
                if self.tensor_logger.log_freq % self.metrics.log_freq != 0:
                    raise ValueError(
                        f"tensor_logger.log_freq ({self.tensor_logger.log_freq}) must be "
                        f"a multiple of metrics.log_freq ({self.metrics.log_freq}), so "
                        "every recorded step is published."
                    )
                if self.sdc_replayer is not None:
                    raise ValueError(
                        "tensor_logger does not support sdc_replayer: the replay reruns "
                        "forward and backward and would record each tensor again."
                    )
                parallelism = self.parallelism
                if parallelism.pipeline_parallel_degree > 1 and (
                    parallelism.pipeline_parallel_schedule_csv
                    or get_schedule_class(parallelism.pipeline_parallel_schedule)
                    not in (
                        Schedule1F1B,
                        ScheduleGPipe,
                        ScheduleInterleaved1F1B,
                        ScheduleLoopedBFS,
                    )
                ):
                    # TODO: support schedules with split backward (see
                    # `_splits_backward` in distributed/pipeline_parallel.py). Their
                    # weight-gradient pass fires a hook on a linear output a second
                    # time; an identity autograd.Function fires once.
                    raise ValueError(
                        "tensor_logger supports the pipeline schedules that run one "
                        "full backward per microbatch (1F1B, GPipe, Interleaved1F1B, "
                        "LoopedBFS) without a schedule CSV, got schedule "
                        f"{parallelism.pipeline_parallel_schedule!r} and CSV "
                        f"{parallelism.pipeline_parallel_schedule_csv!r}."
                    )

        def maybe_log(self) -> None:
            if self.debug.print_config:
                logger.info(f"Running with configs: {format_config(self)}")

            if self.debug.save_config_file is not None:
                config_file = os.path.join(
                    self.dump_folder, self.debug.save_config_file
                )
                if torch.distributed.is_initialized():
                    if torch.distributed.get_rank() == 0:
                        os.makedirs(os.path.dirname(config_file), exist_ok=True)
                        with open(config_file, "w") as f:
                            json.dump(self.to_dict(), f, indent=2)
                    logger.info(f"Saved job configs to {config_file}")
                else:
                    logger.warning(
                        "Job configs logging is disabled due to torch.distributed not initialized."
                    )

    config: Config
    engine: TrainingEngine
    engine_cls: type[TrainingEngine] = TrainingEngine

    tokenizer: BaseTokenizer
    vision_processor: VisionProcessor | None
    dataloader: BaseDataLoader
    validator: BaseValidator
    metrics_processor: MetricsProcessor
    tensor_logger: TensorLogger | None
    gradient_accumulation_steps: int
    num_pp_microbatches: int

    def __init__(self, config: Config):
        self.config = config
        self.tensor_logger = None
        config.model = copy.deepcopy(config.model)
        if config.override.imports:
            apply_overrides(config.override, config)
        model_config = config.model

        self.engine = self.engine_cls(
            config,
            model_config=model_config,
            precision=config.precision,
            max_num_documents=config.dataloader.max_num_documents,
            output_dir=config.dump_folder,
        )
        engine = self.engine
        parallelism_context = engine.parallelism_context

        # Logging needs to happen after distributed initialized
        config.maybe_log()

        if parallelism_context.dp_enabled:
            dp_mesh = parallelism_context.get_mesh("dp")
            dp_degree, dp_rank = dp_mesh.size(), dp_mesh.get_local_rank()
            dp_ranks = torch.distributed.get_process_group_ranks(dp_mesh.get_group())
        else:
            dp_degree, dp_rank, dp_ranks = 1, 0, None

        # metrics logging
        self.metrics_processor = config.metrics.build(
            parallelism_context=parallelism_context,
            device_memory_monitor=engine.device_memory_monitor,
            dump_folder=config.dump_folder,
            pp_schedule=config.parallelism.pipeline_parallel_schedule,
            config_dict=config.to_dict(),
            has_quantization=engine.has_quantization,
        )
        self._local_num_flops_since_last_log = 0
        color = self.metrics_processor.color

        self.num_pp_microbatches = (
            config.parallelism.num_pp_microbatches
            if parallelism_context.pp_enabled
            else 1
        )
        num_tokens_per_dp_rank = (
            config.training.num_tokens_per_microbatch_per_dp_rank
            * self.num_pp_microbatches
        )
        num_tokens_per_train_step = config.training.num_tokens_per_train_step
        if num_tokens_per_train_step < 0:
            num_tokens_per_train_step = num_tokens_per_dp_rank * dp_degree
        if num_tokens_per_train_step % (num_tokens_per_dp_rank * dp_degree) != 0:
            raise ValueError(
                "training.num_tokens_per_train_step "
                f"({num_tokens_per_train_step}) must be divisible by the number "
                "of tokens processed globally in one gradient accumulation "
                f"iteration ({num_tokens_per_dp_rank * dp_degree})."
            )
        self.gradient_accumulation_steps = num_tokens_per_train_step // (
            num_tokens_per_dp_rank * dp_degree
        )

        self.tokenizer = config.tokenizer.build(tokenizer_path=config.hf_assets_path)
        self.vision_processor = (
            config.vision_processor.build()
            if config.vision_processor is not None
            else None
        )
        self.build_mrope_positions = (
            isinstance(config.model, MultimodalModel.Config)
            and config.model.uses_mrope_positions
        )
        num_tokens_per_microbatch = (
            config.training.num_tokens_per_microbatch_per_dp_rank
        )
        self.dataloader = config.dataloader.build(
            dp_world_size=dp_degree,
            dp_rank=dp_rank,
            tokenizer=self.tokenizer,
            max_context_length=config.model.max_context_length,
            num_tokens_per_microbatch=num_tokens_per_microbatch,
            vision_processor=self.vision_processor,
            build_mrope_positions=self.build_mrope_positions,
            dp_ranks=dp_ranks,
        )

        try:
            engine.initialize(
                extra_states={DATALOADER: self.dataloader},
                hf_assets_path=config.hf_assets_path,
                create_seed_checkpoint=config.create_seed_checkpoint,
            )
        except Exception:
            # config.build() cannot return this partially initialized Trainer,
            # so the outer entrypoint has no object through which to close it.
            engine.close()
            raise

        if parallelism_context.pp_enabled:
            ensure_pp_loss_visible(
                parallelism_context=parallelism_context,
                pp_schedule=config.parallelism.pipeline_parallel_schedule,
                color=color,
            )
        self.metrics_processor.optimizers = engine.optim.optimizers
        self.metrics_processor.model_parts = engine.model_parts

        if self.metrics_processor.gpu_peak_flops is not None:
            logger.info(
                "Peak FLOPS used for computing MFU: "
                f"{self.metrics_processor.gpu_peak_flops:.3e}"
            )
        logger.info(
            f"{engine.device.type.upper()} memory usage for model: "
            f"{engine.model_device_mem_stats.max_reserved_gib:.2f}GiB"
            f"({engine.model_device_mem_stats.max_reserved_pct:.2f}%)"
        )

        # Build validator if validation is configured
        if config.validator is not None:
            pp_schedule, pp_has_first_stage, pp_has_last_stage = (
                (
                    engine.pp_schedule,
                    engine.pp_has_first_stage,
                    engine.pp_has_last_stage,
                )
                if parallelism_context.pp_enabled
                else (None, None, None)
            )

            self.validator = config.validator.build(
                accelerator_graph_enabled=engine._forward_backward_accelerator_graph_enabled,
                cuda_graph_annotation_config=config.profiler.maybe_cuda_graph_annotation_config(),
                parallelism=config.parallelism,
                dp_world_size=dp_degree,
                dp_rank=dp_rank,
                tokenizer=self.tokenizer,
                vision_processor=self.vision_processor,
                build_mrope_positions=self.build_mrope_positions,
                parallelism_context=parallelism_context,
                loss_fn=engine.loss_fn,
                metrics_processor=self.metrics_processor,
                seq_len=config.model.max_context_length,
                num_tokens_per_microbatch=num_tokens_per_microbatch,
                pp_schedule=pp_schedule,
                pp_has_first_stage=pp_has_first_stage,
                pp_has_last_stage=pp_has_last_stage,
            )

        # Built last: the logger is process-global, and a failure earlier in
        # __init__ must not leave it set.
        if config.tensor_logger is not None:
            self.tensor_logger = config.tensor_logger.build(
                model_parts=engine.model_parts,
                device=engine.device,
                accelerator_graph_enabled=engine._forward_backward_accelerator_graph_enabled,
                pp_schedule=(
                    engine.pp_schedule if parallelism_context.pp_enabled else None
                ),
            )

        logger.info(
            "Trainer is initialized with "
            f"{num_tokens_per_dp_rank} tokens per DP rank, "
            f"{num_tokens_per_train_step} tokens per train step, "
            f"gradient accumulation steps {self.gradient_accumulation_steps}, "
            f"maximum context length {config.model.max_context_length}, "
            f"total steps {config.training.steps} "
            f"(warmup {config.optim.lr_scheduler.warmup_steps})"
        )

    def microbatch_generator(
        self, data_iterable: Iterable[TrainingMicrobatch]
    ) -> Iterator[TrainingMicrobatch]:
        """Return microbatches while recording data-loading metrics.

        Note: Tensors are yielded on CPU. The caller is responsible for moving
        them to GPU when needed. This allows for more efficient memory usage
        when doing gradient accumulation.
        """
        data_iterator = iter(data_iterable)

        while True:
            data_load_start = time.perf_counter()
            try:
                microbatch = next(data_iterator)
            except StopIteration as ex:
                # If data runs out during gradient accumulation, that
                # entire step will not be executed.
                raise DataloaderExhaustedError() from ex
            ntokens_microbatch = (
                self.config.training.num_tokens_per_microbatch_per_dp_rank
            )
            self.metrics_processor.ntokens_since_last_log += ntokens_microbatch
            self.metrics_processor.data_loading_times.append(
                time.perf_counter() - data_load_start
            )

            # Tensors stay on CPU; moved to GPU per-microbatch during training
            yield microbatch

    def train_step(self, data_iterator: Iterator[TrainingMicrobatch]):
        engine = self.engine
        current_step = engine.num_completed_steps + 1
        should_log = self.metrics_processor.should_log(current_step)
        # Start a new metrics window on the first step after loading and right
        # after the last log or validation, so it leaves out a checkpoint saved
        # or a validation run at that step. should_log() above initializes
        # step_last_log on the first step, so keep this check after it.
        if self.metrics_processor.step_last_log == engine.num_completed_steps:
            self.metrics_processor.reset()
            self._local_num_flops_since_last_log = 0

        # Keep these variables local to shorten the code as these are
        # the major variables that are used in the training loop.
        parallelism_context = engine.parallelism_context
        # All groups form one optimizer step. Each microbatch group forms one
        # complete PP step, or one local forward/backward when PP is disabled.
        microbatch_groups: list[list[TrainingMicrobatch]] = []
        local_loss_token_counts: torch.Tensor | None = None
        local_routing_token_counts: torch.Tensor | None = None
        for _ in range(self.gradient_accumulation_steps):
            microbatch_group = []
            for _ in range(self.num_pp_microbatches):
                with sl.log_trace_span("fetching_batch"):
                    microbatch = next(data_iterator)
                if local_loss_token_counts is None:
                    local_loss_token_counts = torch.zeros_like(
                        microbatch.loss_token_counts
                    )
                    local_routing_token_counts = torch.zeros_like(
                        microbatch.routing_token_counts
                    )
                local_loss_token_counts.add_(microbatch.loss_token_counts)
                assert local_routing_token_counts is not None
                local_routing_token_counts.add_(microbatch.routing_token_counts)
                microbatch_group.append(microbatch)
            microbatch_groups.append(microbatch_group)
        assert local_loss_token_counts is not None
        assert local_routing_token_counts is not None
        local_main_loss_token_count = (
            local_loss_token_counts
            if local_loss_token_counts.ndim == 0
            else local_loss_token_counts[0]
        )
        sl.log_trace_scalar({"local_valid_tokens": int(local_main_loss_token_count)})
        num_loss_objectives = local_loss_token_counts.numel()
        global_token_counts = torch.cat(
            (
                local_loss_token_counts.reshape(-1),
                local_routing_token_counts.reshape(-1),
            )
        ).to(engine.device, non_blocking=True)
        if parallelism_context.dp_enabled:
            global_token_counts = dist_utils.dist_sum_tensor(
                global_token_counts, parallelism_context.get_mesh("dp")
            )
        global_loss_token_counts = global_token_counts[:num_loss_objectives].reshape(
            local_loss_token_counts.shape
        )
        global_routing_token_counts = global_token_counts[num_loss_objectives:].reshape(
            local_routing_token_counts.shape
        )
        with (
            self.tensor_logger.maybe_record(current_step)
            if self.tensor_logger is not None
            else contextlib.nullcontext()
        ):
            forward_backward_result = engine.forward_backward(
                microbatch_groups=microbatch_groups,
                global_loss_token_counts=global_loss_token_counts,
                global_routing_token_counts=global_routing_token_counts,
            )
        # Emit the previous logged step after this step is queued, so waiting
        # for its values overlaps with this step on the device.
        self.metrics_processor.flush()
        global_main_loss_token_count = (
            global_loss_token_counts
            if global_loss_token_counts.ndim == 0
            else global_loss_token_counts[0]
        )

        # Capture the learning rates used by this optimizer update before the
        # scheduler advances in engine.optim_step().
        lr_metrics = engine.optim.lr_schedulers.get_metrics() if should_log else {}
        grad_norm = engine.optim_step()
        self._local_num_flops_since_last_log += forward_backward_result.num_flops

        # log metrics
        if not should_log:
            return

        accumulated_loss = forward_backward_result.loss
        mean_num_flops = self._local_num_flops_since_last_log

        with sl.log_trace_span("collect_dist_metrics"):
            # Combine loss metrics over microbatches and loss-mesh ranks; under PP,
            # ranks without the last stage have none.
            # TODO(#4202): migrate loss-metric collection to the distributed
            # tensor logging framework once it lands.
            loss_mesh = parallelism_context.get_optional_mesh("loss")
            loss_metrics = dict(
                combine_loss_metrics(
                    (
                        microbatch_metrics
                        for group_metrics in forward_backward_result.loss_metrics
                        for microbatch_metrics in group_metrics
                    ),
                    mesh=loss_mesh,
                )
            )

            if parallelism_context.dp_cp_enabled:

                # For global_avg_loss, we want the average loss across all ranks:
                # accumulated_loss = local_loss_sum / global_valid_tokens
                # global_avg_loss = sum(local_loss_sum) / global_valid_tokens
                #                 = sum(accumulated_loss)
                #
                # For global_max_loss, we want the max of the DP-local average losses.
                # local_valid_tokens counts the tokens of the whole CP group, so the
                # DP-local loss sum also sums over CP:
                # dp_local_avg_loss = dp_local_loss_sum / local_valid_tokens
                #                   = sum_cp(accumulated_loss) * global_valid_tokens
                #                     / local_valid_tokens
                # global_max_loss = max_dp(dp_local_avg_loss)
                dp_local_loss = dist_utils.dist_sum_tensor(
                    accumulated_loss, parallelism_context.get_optional_mesh("cp")
                )
                dp_local_avg_loss = (
                    dp_local_loss
                    * global_main_loss_token_count
                    / local_main_loss_token_count
                )
                global_avg_loss, global_max_loss, global_ntokens_seen = (
                    dist_utils.dist_sum_tensor(accumulated_loss, loss_mesh),
                    dist_utils.dist_max_tensor(
                        dp_local_avg_loss, parallelism_context.get_optional_mesh("dp")
                    ),
                    dist_utils.dist_sum_tensor(
                        torch.tensor(engine.ntokens_seen, dtype=torch.int64).to(
                            engine.device, non_blocking=True
                        ),
                        loss_mesh,
                    ),
                )
                if parallelism_context.dp_enabled:
                    mean_num_flops = dist_utils.dist_mean_tensor(
                        torch.tensor(mean_num_flops, dtype=torch.float64).to(
                            engine.device, non_blocking=True
                        ),
                        parallelism_context.get_mesh("dp"),
                    )
            else:
                global_avg_loss = global_max_loss = accumulated_loss
                global_ntokens_seen = engine.ntokens_seen

        extra_metrics = {
            "n_tokens_seen": global_ntokens_seen,
            **lr_metrics,
            **collect_aux_loss_metrics(parallelism_context),
            **loss_metrics,
        }
        self.metrics_processor.log_async(
            engine.num_completed_steps,
            global_avg_loss,
            global_max_loss,
            grad_norm,
            extra_metrics=extra_metrics,
            num_flops=mean_num_flops,
            trace_scalars={"global_valid_tokens": global_main_loss_token_count},
            read_tensor_stats=(
                self.tensor_logger.collect() if self.tensor_logger is not None else None
            ),
        )

    def train(self):
        config = self.config
        engine = self.engine

        sl.log_trace_instant("training_start")

        engine.load_checkpoint()

        # Capture loaded step for relative_step calculation.
        # After checkpoint load, this is the restored number of completed updates.
        loaded_step = engine.num_completed_steps

        logger.info(f"Training starts at step {engine.num_completed_steps + 1}")

        engine.start_profiler()
        try:
            data_iterator = self.microbatch_generator(self.dataloader)
            while self.should_continue_training():
                current_step = engine.num_completed_steps + 1
                sl.set_step(current_step, relative_step=current_step - loaded_step)

                with sl.log_trace_span("step"):
                    try:
                        self.train_step(data_iterator)
                    except DataloaderExhaustedError:
                        logger.warning("Ran out of data; last step was canceled.")
                        break

                    engine.save_checkpoint(
                        last_step=(engine.num_completed_steps == config.training.steps)
                    )

                    if config.validator is not None and self.validator.should_validate(
                        engine.num_completed_steps
                    ):
                        self.metrics_processor.flush()
                        self.validator.validate(
                            engine.model_parts, engine.num_completed_steps
                        )

                    engine.step_profiler()

                    # Reduce timeout after the first train step of THIS process
                    # (assuming lazy init and compilation are finished). Use the
                    # relative step so this fires on resumed runs too.
                    if engine.num_completed_steps - loaded_step == 1:
                        dist_utils.set_pg_timeouts(
                            timeout=timedelta(
                                seconds=config.comm.train_timeout_seconds
                            ),
                            parallelism_context=engine.parallelism_context,
                        )
            self.metrics_processor.flush()
        except BaseException as e:
            # Pass the failure so an OOM writes the exit memory snapshot. The
            # entry point also calls close() for checkpoint and graph cleanup;
            # close the profiler here so direct train() callers get balanced
            # lifecycle handling.
            engine.close_profiler(e)
            raise
        else:
            engine.close_profiler()

        if torch.distributed.get_rank() == 0:
            logger.info("Sleeping 2 seconds for other ranks to complete")
            time.sleep(2)

        logger.info("Training completed")

    def should_continue_training(self) -> bool:
        return self.engine.num_completed_steps < self.config.training.steps

    def close(self) -> None:
        if self.tensor_logger is not None:
            self.tensor_logger.close()
        if hasattr(self, "dataloader") and self.dataloader:
            self.dataloader.close()
        if hasattr(self, "engine"):
            self.engine.close()
        if hasattr(self, "metrics_processor") and self.metrics_processor:
            self.metrics_processor.close()
