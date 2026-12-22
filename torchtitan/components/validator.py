# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import torch
from torch.distributed.pipelining.schedules import (
    _PipelineSchedule,
    PipelineScheduleMulti,
    PipelineScheduleSingle,
)
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.balancing import LocalBalancer
from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.components.loss import (
    combine_loss_metrics,
    loss_metric_reduce_op,
    LossFunction,
)
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.config import Configurable
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext, utils as dist_utils
from torchtitan.distributed.accelerator_graph import (
    accelerator_graph_manager,
    accelerator_graphs_supported,
    wrap_with_accelerator_graph,
)
from torchtitan.distributed.fsdp import post_validate_fsdp_for_accelerator_graph
from torchtitan.distributed.pipeline_parallel import (
    build_pipeline_eval_schedule,
    prepare_pipeline_schedule_for_accelerator_graph,
)
from torchtitan.models.base.model import BaseModel
from torchtitan.observability import structured_logger as sl
from torchtitan.observability.metrics import HostRatio, MetricsProcessor
from torchtitan.tools import utils


logger = logging.getLogger(__name__)


class BaseValidator(Configurable):
    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        freq: int = 10
        """Frequency of validation"""

        start_step: int = 1
        """First scheduled validation step; later steps validate every
        ``freq`` steps. With eval accelerator graphs, ``Validator`` also
        validates after each earlier update until eval captures."""

        def __post_init__(self) -> None:
            if self.freq <= 0:
                raise ValueError(
                    f"validation frequency must be positive, got {self.freq}"
                )
            if self.start_step < 1:
                raise ValueError(
                    f"validation start_step must be positive, got {self.start_step}"
                )

    def __init__(
        self,
        config: Config,
        **kwargs,
    ):
        self.config = config

    def validate(self, model_parts: list[BaseModel], step: int) -> None:
        raise NotImplementedError("validate method not implemented")

    def should_validate(self, step: int) -> bool:
        start_step = self.config.start_step
        return step == start_step or (
            step > start_step and step % self.config.freq == 0
        )

    def close(self) -> None:
        """Release resources retained across validation events."""
        pass


class Validator(BaseValidator):
    # TODO: Simplify validation by limiting its options and matching the training
    # forward workload. See Tianyu's review:
    # https://github.com/pytorch/torchtitan/pull/5241#discussion_r4301298181
    """
    Simple validator focused on correctness and integration.

    Args:
        config: Validator.Config configuration
        parallelism: ParallelismConfig configuration
        dp_world_size: Data parallel world size
        dp_rank: Data parallel rank
        tokenizer: Tokenizer
        parallelism_context: Parallel dimensions
        loss_fn: Loss function to use for validation
        metrics_processor: Metrics processor
        pp_schedule: Pipeline schedule (optional)
        pp_has_first_stage: Whether this rank has the first PP stage; True
            without PP.
        pp_has_last_stage: Whether this rank has the last PP stage, which
            evaluates the loss; True without PP. Only these ranks reduce and
            log the validation loss and metrics.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseValidator.Config):
        steps: int = -1
        """
        Number of validation steps. -1 consumes the finite dataset once
        (dataloader repeat=False). Ranks then stop independently, so this
        requires data-parallel degree 1; otherwise validation collectives hang.
        Use a positive count when DP > 1 so every rank runs the same number of
        steps with repeat=True.
        """

        num_tokens_per_step: int = -1
        """
        Global input-token slots in one validation step, across data-parallel
        ranks and pipeline microbatches. It must be a multiple of the
        data-parallel degree times
        `training.num_tokens_per_microbatch_per_dp_rank`. The default, -1, runs
        `parallelism.num_pp_microbatches` microbatches per data-parallel rank
        with pipeline parallelism, or one without it; this is smaller than a
        training step under gradient accumulation. Under pipeline parallelism,
        another microbatch count builds a separate eval schedule over the same
        stage modules.
        """

        dataloader: BaseDataLoader.Config = field(
            default_factory=lambda: GrainDataLoader.Config(
                dataset=ConcatThenSplitPackingConfig(
                    dataset=DATASETS["c4_validation"],
                ),
                repeat=False,
            )
        )
        """DataLoader configuration for validation"""

        def __post_init__(self):
            BaseValidator.Config.__post_init__(self)
            if not (self.steps > 0 or self.steps == -1):
                raise ValueError(
                    f"validation steps must be positive or -1, got {self.steps}"
                )
            if self.num_tokens_per_step != -1 and self.num_tokens_per_step <= 0:
                raise ValueError(
                    "validator.num_tokens_per_step must be -1 or positive, got "
                    f"{self.num_tokens_per_step}"
                )
            # Each event rewinds the retained loader, which joins its prefetch
            # thread; a communicating balancer's collectives on that thread could
            # block the join. LocalBalancer only reorders this rank's window.
            if isinstance(self.dataloader, GrainDataLoader.Config) and not isinstance(
                self.dataloader.balancer, LocalBalancer.Config | None
            ):
                raise ValueError(
                    "validator.dataloader supports only LocalBalancer, which does "
                    "not communicate"
                )

    # TODO: improve the constructor signature
    def __init__(
        self,
        config: Config,
        *,
        parallelism: ParallelismConfig,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        parallelism_context: ParallelismContext,
        loss_fn: LossFunction,
        metrics_processor: MetricsProcessor,
        seq_len: int,
        num_tokens_per_microbatch: int,
        vision_processor: VisionProcessor | None = None,
        build_mrope_positions: bool = False,
        accelerator_graph_enabled: bool = False,
        cuda_graph_annotation_config: dict[str, Any] | None = None,
        pp_schedule: _PipelineSchedule | None = None,
        pp_has_first_stage: bool,
        pp_has_last_stage: bool,
        **kwargs,
    ):
        super().__init__(config=config)
        self.parallelism = parallelism
        self.tokenizer = tokenizer
        self.vision_processor = vision_processor
        self.build_mrope_positions = build_mrope_positions
        self.parallelism_context = parallelism_context
        self.loss_fn = loss_fn
        # A bounded validation run repeats data; steps=-1 consumes one finite pass.
        self.dl_config = replace(config.dataloader, repeat=config.steps != -1)
        self.dp_world_size = dp_world_size
        self.dp_rank = dp_rank
        if config.steps == -1 and self.dp_world_size > 1:
            raise ValueError(
                "validation.steps=-1 runs one finite pass (dataloader "
                "repeat=False). With data-parallel degree > 1, ranks can exhaust "
                "at different steps and hang on validation collectives. Got "
                f"dp_world_size={self.dp_world_size}. Set validation.steps to a "
                "positive count so every rank runs the same number of steps, "
                "or run with data-parallel degree 1."
            )
        self.seq_len = seq_len
        self.num_tokens_per_microbatch = num_tokens_per_microbatch
        self.metrics_processor = metrics_processor
        self.pp_schedule = pp_schedule
        self.pp_has_first_stage = pp_has_first_stage
        self.pp_has_last_stage = pp_has_last_stage
        self._num_microbatches_per_step = (
            parallelism.num_pp_microbatches if parallelism_context.pp_enabled else 1
        )
        if config.num_tokens_per_step != -1:
            self._num_microbatches_per_step, remainder = divmod(
                config.num_tokens_per_step, dp_world_size * num_tokens_per_microbatch
            )
            if remainder:
                raise ValueError(
                    f"validator.num_tokens_per_step ({config.num_tokens_per_step}) "
                    "must be divisible by the data-parallel degree times tokens "
                    f"per microbatch ({dp_world_size * num_tokens_per_microbatch})"
                )
        if (
            parallelism_context.pp_enabled
            and self._num_microbatches_per_step != parallelism.num_pp_microbatches
        ):
            assert pp_schedule is not None
            self.pp_schedule = build_pipeline_eval_schedule(
                pp_schedule,
                num_microbatches=self._num_microbatches_per_step,
                parallelism=parallelism,
                loss_fn=loss_fn,
            )
        # Built on the first validation event, then rewound to its initial state.
        self._validation_dataloader: BaseDataLoader | None = None
        self._initial_dataloader_state: dict[str, Any] = {}
        # The global valid-token count is fixed across events; checked once.
        self._checked_valid_tokens = False
        self._run_eval = None
        self._cuda_graph_annotation_config = cuda_graph_annotation_config
        self._accelerator_graph_enabled = (
            accelerator_graph_enabled and accelerator_graphs_supported()
        )
        if self._accelerator_graph_enabled:
            # Keep training and optimizer eager until eval captures.
            accelerator_graph_manager.capture_allowed = False
        elif accelerator_graph_enabled:
            logger.warning(
                "Graph capture is unavailable on this accelerator; "
                "using eager validation."
            )

    def should_validate(self, step: int) -> bool:
        """Return whether validation is scheduled or eval capture is pending.

        With eval accelerator graphs enabled, validate after each training update until
        eval captures. These passes warm up eval and capture it before training capture.
        """
        return super().should_validate(step) or (
            self._accelerator_graph_enabled
            and not accelerator_graph_manager.capture_allowed
        )

    def _init_validate_fn(self, model_parts):
        evaluate = partial(self._validate_body, model_parts)
        if not self._accelerator_graph_enabled:
            return evaluate

        if self._run_eval is None:

            def prepare_for_capture(prepared) -> None:
                """Prepare eval PP metadata outside capture.

                Training changes the schedule mode after eval warmup. Rebuilding
                metadata can synchronize with the CPU, which capture does not allow.
                """
                assert self.pp_schedule is not None
                inputs, labels, kwargs = prepared[0]
                with self.parallelism_context.activate_spmd():
                    prepare_pipeline_schedule_for_accelerator_graph(
                        self.pp_schedule,
                        args=(inputs,) if self.pp_has_first_stage else (),
                        kwargs=kwargs,
                        target=labels if self.pp_has_last_stage else None,
                        loss_kwargs={},
                        for_eval=True,
                    )

            # Keep the first validation pass eager, including all its groups.
            self._run_eval = wrap_with_accelerator_graph(
                evaluate,
                num_warmup_iterations=1,
                prepare_for_capture=prepare_for_capture
                if self.parallelism_context.pp_enabled
                else None,
                name="validation",
                annotation_config=self._cuda_graph_annotation_config,
            )
        elif (
            not accelerator_graph_manager.capture_allowed
            and accelerator_graph_manager.all_wrappers_warmed_up
        ):
            accelerator_graph_manager.capture_allowed = True
        return self._run_eval

    def _validate_body(self, model_parts, prepared):
        with self.parallelism_context.activate_spmd():
            if self.parallelism_context.pp_enabled:
                assert self.pp_schedule is not None
                losses = [] if self.pp_has_last_stage else None
                # The last stage's loss fills one dict per microbatch.
                loss_metrics: list[dict[str, torch.Tensor]] = [{} for _ in prepared]
                self.pp_schedule.eval(
                    arg_mbs=[(inputs,) for inputs, _, _ in prepared]
                    if self.pp_has_first_stage
                    else None,
                    kwarg_mbs=[kwargs for _, _, kwargs in prepared],
                    target_mbs=[labels for _, labels, _ in prepared]
                    if self.pp_has_last_stage
                    else None,
                    loss_kwarg_mbs=[{"loss_metrics": m} for m in loss_metrics],
                    losses=losses,
                    return_outputs=False,
                )
                if self.pp_has_last_stage:
                    assert losses is not None
                    loss_sum = torch.stack(losses).sum().to(utils.device_type)
                else:
                    loss_sum = torch.full((1,), -1.0, device=utils.device_type)
                # Eval has no backward pass to release stage outputs.
                if isinstance(self.pp_schedule, PipelineScheduleSingle):
                    self.pp_schedule._stage.clear_runtime_states()
                elif isinstance(self.pp_schedule, PipelineScheduleMulti):
                    for stage in self.pp_schedule._stages:
                        stage.clear_runtime_states()
            else:
                assert len(model_parts) == 1
                loss_terms = []
                loss_metrics = []
                for inputs, labels, kwargs in prepared:
                    predictions = model_parts[0](inputs, **kwargs)
                    loss, metrics = self.loss_fn(predictions, labels)
                    loss_terms.append(loss)
                    loss_metrics.append(metrics)
                    del predictions
                loss_sum = torch.stack(loss_terms).sum()
            post_validate_fsdp_for_accelerator_graph(model_parts)
        return loss_sum.detach(), loss_metrics

    @sl.log_trace_span("eval")
    @torch.no_grad()
    def validate(
        self,
        model_parts: list[BaseModel],
        step: int,
    ) -> None:
        modes = [
            (module, module.training) for m in model_parts for module in m.modules()
        ]
        try:
            for model in model_parts:
                model.eval()
            sl.add_step_tag("eval")
            self.metrics_processor.reset()

            parallelism_context = self.parallelism_context

            accumulated_loss: torch.Tensor | None = None
            accumulated_metrics: dict[str, torch.Tensor] = {}
            evaluate: (
                Callable[..., tuple[torch.Tensor, list[dict[str, torch.Tensor]]]] | None
            ) = None
            device_type = utils.device_type
            # Counted on the host; reduced once after the loop, not per step.
            total_local_valid_tokens = torch.zeros((), dtype=torch.int64)
            num_steps = 0

            # Rewind the retained loader through its checkpoint state, keeping
            # its source, storage clients and reader threads between events.
            if self._validation_dataloader is None:
                self._validation_dataloader = self.dl_config.build(
                    dp_world_size=self.dp_world_size,
                    dp_rank=self.dp_rank,
                    tokenizer=self.tokenizer,
                    max_context_length=self.seq_len,
                    num_tokens_per_microbatch=self.num_tokens_per_microbatch,
                    vision_processor=self.vision_processor,
                    build_mrope_positions=self.build_mrope_positions,
                )
                self._initial_dataloader_state = (
                    self._validation_dataloader.state_dict()
                )
            else:
                self._validation_dataloader.load_state_dict(
                    self._initial_dataloader_state
                )
            validation_iterator = iter(self._validation_dataloader)
            while True:
                # pyrefly: ignore [missing-attribute, unsupported-operation]
                if self.config.steps != -1 and num_steps >= self.config.steps:
                    break

                microbatch_group = []
                local_loss_token_count = torch.zeros((), dtype=torch.int64)
                num_group_tokens = 0
                try:
                    for _ in range(self._num_microbatches_per_step):
                        microbatch = next(validation_iterator)
                        local_loss_token_count.add_(
                            microbatch.loss_token_counts.reshape(-1)[0]
                        )
                        num_group_tokens += microbatch.labels.numel()
                        input_dict = microbatch.to_input_dict(
                            device_type, non_blocking=True
                        )
                        microbatch_group.append(input_dict)
                except StopIteration:
                    if microbatch_group:
                        # Each step scores a fixed number of microbatches (PP
                        # schedules and captured graphs need it), so a short
                        # final group is not scored.
                        logger.warning(
                            f"Validation skipped the final {len(microbatch_group)} "
                            f"of {self._num_microbatches_per_step} microbatches of "
                            "a step at the end of the dataset; set "
                            "validator.num_tokens_per_step to a size that divides "
                            "the dataset to score them."
                        )
                    break
                self.metrics_processor.ntokens_since_last_log += num_group_tokens
                total_local_valid_tokens.add_(local_loss_token_count)

                prepared = []
                for input_dict in microbatch_group:
                    with parallelism_context.activate_spmd():
                        inputs, labels, kwargs, _ = model_parts[0].preprocess_inputs(
                            input_dict,
                            parallelism_context=parallelism_context,
                            parallelism=self.parallelism,
                            max_num_documents=self.dl_config.max_num_documents,
                        )
                    prepared.append((inputs, labels, kwargs))
                if evaluate is None:
                    evaluate = self._init_validate_fn(model_parts)
                loss_sum, step_metrics = evaluate(prepared)

                if accumulated_loss is None:
                    accumulated_loss = loss_sum.clone()
                else:
                    accumulated_loss.add_(loss_sum)
                # Clone: graph replay overwrites the output tensors.
                accumulated_metrics = combine_loss_metrics(
                    [
                        accumulated_metrics,
                        *({k: v.clone() for k, v in m.items()} for m in step_metrics),
                    ]
                )
                num_steps += 1

            if accumulated_loss is None:
                raise ValueError(
                    "Validation ran zero batches on this rank. This happens when the "
                    "validation dataset supplies fewer than num_tokens_per_microbatch "
                    "tokens on this rank, because concat-then-split packing drops "
                    "partially filled batches. Decrease "
                    "training.num_tokens_per_microbatch_per_dp_rank or use a larger "
                    "validation dataset."
                )

            # Only the loss stage needs the global count, but the zero check
            # must fail on every rank: a rank that returned would block in its
            # next collective. Each event rewinds the loader to its initial
            # state, so the count is the same on every pass; check it once, on
            # the first pass, where every rank joins the reduction and the host
            # sync.
            check_valid_tokens = not self._checked_valid_tokens
            global_valid_tokens = None
            if self.pp_has_last_stage or check_valid_tokens:
                global_valid_tokens = total_local_valid_tokens.to(
                    device_type, non_blocking=True
                )
                if parallelism_context.dp_enabled:
                    global_valid_tokens = dist_utils.dist_sum_tensor(
                        global_valid_tokens, parallelism_context.get_mesh("dp")
                    )
            if check_valid_tokens:
                assert global_valid_tokens is not None
                if global_valid_tokens.item() == 0:
                    raise ValueError(
                        "Validation ran on zero valid tokens; cannot compute an "
                        "average validation loss. Ensure the validation batches "
                        "contain unmasked labels."
                    )
                self._checked_valid_tokens = True

            if self.pp_has_last_stage:
                assert global_valid_tokens is not None
                loss_mesh = parallelism_context.get_optional_mesh("loss")
                global_avg_loss = HostRatio(
                    dist_utils.dist_sum_tensor(accumulated_loss, loss_mesh),
                    global_valid_tokens,
                )
                # The loss runs without token counts here, so /mean and /frac
                # metrics are raw sums; normalize them like the loss above.
                global_metrics = combine_loss_metrics(
                    [accumulated_metrics], mesh=loss_mesh
                )
                extra_metrics = {
                    f"validation_metrics/{key}": (
                        HostRatio(value, global_valid_tokens)
                        if loss_metric_reduce_op(key) == "sum"
                        else value
                    )
                    for key, value in global_metrics.items()
                }
            else:
                # Ranks without the loss stage log the -1 loss sentinel that
                # _validate_body returns for them. They reduce nothing, so their
                # validation communicates only through the schedule's P2P.
                global_avg_loss, extra_metrics = -1.0, {}

            self.metrics_processor.log_validation_async(
                step, loss=global_avg_loss, extra_metrics=extra_metrics
            )
        finally:
            for module, training in modes:
                module.training = training

    def close(self) -> None:
        """Close the retained validation loader and its prefetch workers."""
        if self._validation_dataloader is not None:
            self._validation_dataloader.close()
            self._validation_dataloader = None


def iterate_and_close_dataloader(
    dataloader: BaseDataLoader,
) -> Iterator[TrainingMicrobatch]:
    """Close a temporary dataloader when its consumer stops iterating."""
    try:
        yield from dataloader
    finally:
        dataloader.close()
