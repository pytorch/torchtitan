# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import sys
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch

from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.distributed.accelerator_graph import (
    accelerator_graphs_supported,
    NUM_ACCELERATOR_GRAPH_WARMUP_STEPS,
    wrap_fwd_bwd_with_accelerator_graph,
)
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.experiments.graph_trainer.graph_pp.pipeline import (
    make_spmd_graph_runtime,
)
from torchtitan.experiments.graph_trainer.graph_pp.runner import GraphRuntime
from torchtitan.experiments.graph_trainer.memory_policy import (
    validate_memory_policy_config,
)
from torchtitan.experiments.graph_trainer.paged_stash_memory_policy import (
    build_paged_stash_runner,
    PagedStashManager,
    PagedStashRunner,
)
from torchtitan.experiments.graph_trainer.passes import resolve_registered_graph_passes
from torchtitan.experiments.graph_trainer.traced_optimizer import (
    make_optimizer_capturable,
    TracedOptimizerStep,
)
from torchtitan.models.base import BaseModel
from torchtitan.models.base.sharding import state_shard_axis
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.linear import Linear
from torchtitan.observability import structured_logger as sl
from torchtitan.trainer import Trainer
from torchtitan.training_engine import (
    ForwardBackwardResult,
    LossAndMetrics,
    TrainingEngine,
)


logger = logging.getLogger(__name__)


class GraphTrainingEngine(TrainingEngine):
    """Training engine for the experimental whole-step graph backend.

    TODO: Validate this as an optional execution backend for other workflows,
    such as RL training.
    """

    # Set in ``_initialize_forward_backward`` only when paged stashing is
    # enabled. Class-level, so engines without it -- including those a test
    # harness builds without running initialization -- see it as disabled.
    _paged_stash_runner: PagedStashRunner | None = None
    _optimizer_step: TracedOptimizerStep | None = None

    def __init__(
        self,
        config: "GraphTrainer.Config",
        *,
        model_config: BaseModel.Config,
        precision: PrecisionConfig,
        max_num_documents: int | None,
        output_dir: str,
    ) -> None:
        if config.optim.enable_accelerator_graph:
            raise ValueError("Optim CUDA graphs are not supported with GraphTrainer.")
        if model_config.local_compile.regions:
            raise ValueError(
                "GraphTrainer traces the whole step into one graph; set "
                "model.local_compile.regions = [] "
                f"(got {model_config.local_compile.regions})."
            )
        if config.parallelism.storage_sharding.symm_mem_scope is not None:
            raise ValueError(
                "GraphTrainer's SimpleFSDP does not support "
                "parallelism.storage_sharding.symm_mem_scope; set it to None."
            )
        validate_memory_policy_config(config.compile)
        # Fail before building the model rather than at trace time.
        resolve_registered_graph_passes(config.compile.extra_passes)
        super().__init__(
            config,
            model_config=model_config,
            precision=precision,
            max_num_documents=max_num_documents,
            output_dir=output_dir,
        )
        self._pinned_pool_ctx = None

    def _parallelize_kwargs(self) -> dict[str, Any]:
        """Return the extra kwargs ``model.parallelize``/``model.pipeline`` expect for this engine's models.

        GraphTrainer models expect ``compile_config`` (whole-step compile) instead of
        ``local_compile``, and ``training`` in ``parallelize``: the token-budget check and
        AutoParallel read it.
        """
        # TODO: apply local compile outside parallelize/pipeline (#5026 review). That needs
        # GraphTrainer to stop reading its compile config there first (apply_compile,
        # EP-overlap chunking, enable_autoparallel, GraphPP runtime).
        kwargs: dict[str, Any] = {"compile_config": self.config.compile}
        # The PP path already receives ``training`` from the core pipeline call.
        if not self.parallelism_context.pp_enabled:
            kwargs["training"] = self.config.training
        return kwargs

    def _initialize_forward_backward(self) -> None:
        if self.config.parallelism.storage_sharding.defer_gradient_reduction:
            raise ValueError(
                "GraphTrainer does not support "
                "parallelism.storage_sharding.defer_gradient_reduction."
            )

        if self.config.dist_moe_runtime is not None:
            graph_runtime = None
            if self.parallelism_context.pp_enabled:
                graph_runtime = self.pp_schedule
                assert isinstance(graph_runtime, GraphRuntime)
            self._dist_moe_runtime = self.config.dist_moe_runtime.build(
                model_parts=self.model_parts,
                parallelism_context=self.parallelism_context,
                device=self.device,
                num_tokens_per_microbatch_per_dp_rank=(
                    self.config.training.num_tokens_per_microbatch_per_dp_rank
                ),
                pp_schedule=(
                    graph_runtime.pipeline_liveness_schedule
                    if graph_runtime is not None
                    else None
                ),
                register_post_metadata_inference_cleanup=(
                    graph_runtime.register_post_metadata_inference_cleanup
                    if graph_runtime is not None
                    else None
                ),
                set_forward_context=(
                    graph_runtime.set_dist_moe_forward_context
                    if graph_runtime is not None
                    else None
                ),
                wgrad_dtype=TORCH_DTYPE_MAP[self.precision.param_dtype],
            )

        if not self.parallelism_context.pp_enabled:
            num_tokens_per_train_step = self.config.training.num_tokens_per_train_step
            if num_tokens_per_train_step < 0:
                num_microbatches = 1
            else:
                num_tokens_per_microbatch = (
                    self.config.training.num_tokens_per_microbatch_per_dp_rank
                    * self.parallelism_context.dp_replicate
                    * self.parallelism_context.dp_shard
                )
                num_microbatches = (
                    num_tokens_per_train_step // num_tokens_per_microbatch
                )
            optimizer_step = None
            if self.config.compile.trace_optimizer_step:
                if num_microbatches > 1:
                    raise ValueError(
                        "compile.trace_optimizer_step is not supported with "
                        "gradient accumulation."
                    )
                optimizer_step = TracedOptimizerStep(self.optim)
                self.optim._run_update = optimizer_step.recorded_grad_norm
                self._optimizer_step = optimizer_step
            graph_runtime = make_spmd_graph_runtime(
                self.model_parts[0],
                gradient_accumulation_steps=num_microbatches,
                parallelism_context=self.parallelism_context,
                device=self.device,
                loss_fn=self.loss_fn,
                trainer_config=self.config,
                optimizer_step=optimizer_step,
            )
            # The inherited PP execution path calls `pp_schedule.step`
            # GraphRuntime implements that interface and owns the underlying schedule
            # in graph_runtime.schedule.
            self.pp_schedule = graph_runtime
            stages = graph_runtime.schedule._stages
            self.pp_has_first_stage = any(stage.is_first for stage in stages)
            self.pp_has_last_stage = any(stage.is_last for stage in stages)
            assert self.pp_has_first_stage and self.pp_has_last_stage

        sdc_config = self.config.sdc_replayer
        self.sdc_replayer = None
        if sdc_config is not None:
            self.sdc_replayer = sdc_config.build(
                modules=self.model_parts,
                device=self.device,
            )

        if self.parallelism_context.pp_enabled:
            self._pp_loss_sentinel_on_non_last_stage = torch.full(
                (1,), -1.0, device=self.device
            )

        eager_forward_backward_fn = partial(
            self._forward_backward_body,
            defer_fsdp_gradient_reduction=False,
        )
        self._run_forward_backward = eager_forward_backward_fn
        if self.config.compile.memory_policy == "sac_and_paged_stash":
            self._paged_stash_runner = build_paged_stash_runner(
                self.config.compile.paged_stash,
                optimizers=self.optim.optimizers,
                model_parts=self.model_parts,
                device=self.device,
                pp_enabled=self.parallelism_context.pp_enabled,
            )
            self._run_forward_backward = partial(
                self._page_stashed_forward_backward_body,
                defer_fsdp_gradient_reduction=False,
            )

        if (
            not self.config.training.disable_accelerator_graphs
            and accelerator_graphs_supported()
        ):
            self._run_forward_backward = wrap_fwd_bwd_with_accelerator_graph(
                self._run_forward_backward,
                parameters=(
                    parameter
                    for model_part in self.model_parts
                    for parameter in model_part.parameters()
                ),
                num_warmup_iterations=NUM_ACCELERATOR_GRAPH_WARMUP_STEPS,
                annotation_config=self.config.profiler.maybe_cuda_graph_annotation_config(),
            )

        if self.config.compile.memory_policy == "sac_and_offload":
            from torch._functorch._activation_offloading.offload_ops import (
                pinned_memory_pool,
            )

            self._pinned_pool_ctx = pinned_memory_pool()
            self._pinned_pool_ctx.__enter__()
        else:
            self._pinned_pool_ctx = None

    def _initialize_optim(self) -> None:
        super()._initialize_optim()
        if self.config.compile.trace_optimizer_step:
            for optimizer in self.optim.optimizers:
                make_optimizer_capturable(optimizer)

    def forward_backward(
        self,
        *,
        microbatch_groups: list[list[TrainingMicrobatch]],
        global_loss_token_counts: int | torch.Tensor,
        global_routing_token_counts: torch.Tensor,
    ) -> ForwardBackwardResult:
        if self._optimizer_step is not None and hasattr(self, "checkpointer"):
            self.checkpointer.maybe_wait_for_staging()
        return super().forward_backward(
            microbatch_groups=microbatch_groups,
            global_loss_token_counts=global_loss_token_counts,
            global_routing_token_counts=global_routing_token_counts,
        )

    def _preprocess_microbatch_groups(
        self,
        microbatch_groups: list[list[TrainingMicrobatch]],
        *,
        global_routing_token_counts: torch.Tensor,
    ) -> list[tuple[Any, ...]]:
        """Prepare GraphRuntime schedule inputs for AOT single-stage execution."""
        # The traced loss only receives the shared loss arguments, on both the
        # single-stage and the PP path.
        if any(
            microbatch.as_input_dict().get("loss_kwargs")
            for microbatch_group in microbatch_groups
            for microbatch in microbatch_group
        ):
            raise ValueError(
                "Per-microbatch loss arguments are not supported with GraphRuntime yet."
            )
        if self.parallelism_context.pp_enabled:
            pp_microbatch_groups = super()._preprocess_microbatch_groups(
                microbatch_groups,
                global_routing_token_counts=global_routing_token_counts,
            )
            # Drop the per-microbatch loss arguments, rejected above, so both
            # paths return (arg_mbs, kwarg_mbs, target_mbs).
            return [
                (arg_mbs, kwarg_mbs, target_mbs)
                for arg_mbs, kwarg_mbs, target_mbs, _ in pp_microbatch_groups
            ]

        preprocessed_microbatch_groups: list[tuple[Any, ...]] = []
        for microbatch_group in microbatch_groups:
            # Calling convention:
            # The runtime receives one positional tuple, keyword dictionary,
            # and target per schedule microbatch.
            arg_mbs: list[tuple[torch.Tensor | tuple[torch.Tensor, ...], ...]] = []
            kwarg_mbs: list[dict[str, Any]] = []
            target_mbs: list[torch.Tensor | tuple[torch.Tensor, ...]] = []
            for microbatch in microbatch_group:
                self._forward_backward_num_flops += self.flops_estimator(
                    microbatch.as_input_dict()
                )
                input_dict = microbatch.to_input_dict(self.device, non_blocking=True)
                with (
                    sl.log_trace_span("preprocess_inputs"),
                    self.parallelism_context.activate_spmd(),
                ):
                    inputs_mb, labels_mb, extra_kwargs_mb, _ = self.model_parts[
                        0
                    ].preprocess_inputs(
                        input_dict,
                        parallelism_context=self.parallelism_context,
                        parallelism=self.config.parallelism,
                        max_num_documents=self.max_num_documents,
                        global_routing_token_counts=global_routing_token_counts,
                        **self.preprocess_inputs_kwargs,
                    )
                    self.ntokens_seen += (
                        self.config.training.num_tokens_per_microbatch_per_dp_rank
                        // self.parallelism_context.cp
                    )
                arg_mbs.append((inputs_mb,))
                kwarg_mbs.append(extra_kwargs_mb)
                target_mbs.append(labels_mb)
            preprocessed_microbatch_groups.append((arg_mbs, kwarg_mbs, target_mbs))

        return preprocessed_microbatch_groups

    def _forward_backward_body(
        self,
        microbatch_groups: list[tuple[Any, ...]],
        global_loss_token_counts: torch.Tensor,
        *,
        defer_fsdp_gradient_reduction: bool,
    ) -> LossAndMetrics:
        """Run microbatch groups through GraphRuntime."""
        assert not defer_fsdp_gradient_reduction
        accumulated_loss: torch.Tensor | None = None
        loss_metrics: list[list[dict[str, torch.Tensor]]] = []
        for inputs, model_kwargs, labels in microbatch_groups:
            loss, group_loss_metrics = self._pp_forward_backward_microbatch_group(
                inputs=inputs,
                model_kwargs=model_kwargs,
                labels=labels,
                loss_kwargs=[
                    {"global_loss_token_counts": global_loss_token_counts}
                    for _ in model_kwargs
                ],
                finalize_gradients=True,
            )
            detached_loss = loss.detach()
            if accumulated_loss is None:
                accumulated_loss = detached_loss.clone()
            else:
                accumulated_loss.add_(detached_loss)
            loss_metrics.append(group_loss_metrics)

        assert accumulated_loss is not None
        return accumulated_loss, loss_metrics

    def _pp_forward_backward_microbatch_group(
        self,
        *,
        inputs: list[tuple[torch.Tensor, ...]] | None,
        labels: list[torch.Tensor] | None,
        model_kwargs: list[dict[str, Any]],
        loss_kwargs: list[dict[str, Any]],
        finalize_gradients: bool = True,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Run one microbatch group through the graph runtime.

        The traced loss takes one set of loss arguments shared by every
        microbatch and reports no loss metrics. Preprocessing rejects
        per-microbatch loss arguments, so every microbatch carries the same
        ones.
        """
        with self.parallelism_context.activate_spmd(
            typechecking=self.config.debug.spmd_typechecking,
        ):
            losses = [] if self.pp_has_last_stage else None
            self.pp_schedule.step(
                arg_mbs=inputs,
                kwarg_mbs=model_kwargs,
                target_mbs=labels,
                losses=losses,
                loss_kwargs=loss_kwargs[0],
                return_outputs=False,
                finalize_gradients=finalize_gradients,
            )

        loss_metrics: list[dict[str, torch.Tensor]] = [{} for _ in loss_kwargs]
        if self.pp_has_last_stage:
            assert losses is not None
            detached_losses = [loss.detach() for loss in losses]
            losses.clear()
            return torch.sum(torch.stack(detached_losses)).to(self.device), loss_metrics
        return self._pp_loss_sentinel_on_non_last_stage, loss_metrics

    def _page_stashed_forward_backward_body(
        self,
        microbatch_groups: list[tuple[Any, ...]],
        global_loss_token_counts: torch.Tensor,
        *,
        defer_fsdp_gradient_reduction: bool,
    ) -> LossAndMetrics:
        """``_forward_backward_body`` under the paged stash runner.

        Wraps every microbatch group of the optimizer step rather than one
        graph: the step's schedule is the unit that shares the stash buffers,
        so it is also the unit an overflow verdict covers. Same placement as
        Megatron's PagedStashRunner around forward_backward_func.
        """
        runner = self._paged_stash_runner
        assert runner is not None
        if self.parallelism_context.pp_enabled:
            graph_runtime = self.pp_schedule
            assert isinstance(graph_runtime, GraphRuntime)
            runner.apply_pp_schedule(graph_runtime.pipeline_liveness_schedule)
        return runner(
            partial(
                self._forward_backward_body,
                microbatch_groups,
                global_loss_token_counts,
                defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
            )
        )

    def close(self) -> None:
        # A deferred overflow verdict for the final steps has no later step to
        # observe it; drain it here so the job fails instead of exiting cleanly
        # with steps that were silently skipped. Skipped when an exception is
        # already unwinding, so it cannot mask the original error.
        if self._paged_stash_runner is not None and sys.exc_info()[0] is None:
            self._paged_stash_runner.final_overflow_check()

        if self._pinned_pool_ctx is not None:
            self._pinned_pool_ctx.__exit__(None, None, None)
            self._pinned_pool_ctx = None

        super().close()

        # Free the stash buffers, now that no CUDA graph points into them, and
        # leave any later trainer in this process a fresh manager.
        if self._paged_stash_runner is not None:
            self._paged_stash_runner = None
            PagedStashManager.reset_instance()


class GraphTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        compile: GraphTrainerCompileConfig = field(
            default_factory=GraphTrainerCompileConfig
        )
        """Whole-step compile.

        GraphTrainer requires ``model.local_compile.regions`` to be empty.
        """

        def __post_init__(self) -> None:
            Trainer.Config.__post_init__(self)
            if self.training.accelerator_graph_per_microbatch_group:
                raise ValueError(
                    "Per-group CUDA graphs are not supported with GraphTrainer."
                )
            if self.training.preprocess_microbatch_groups_lazily:
                raise ValueError(
                    "training.preprocess_microbatch_groups_lazily is not supported "
                    "with GraphTrainer."
                )
            if self.comm.process_group_options and (
                self.compile.enable_fsdp_ag_rs_overlap
                or self.compile.ep_overlap.enabled
            ):
                # Both passes move collectives onto new process groups created
                # with default options, so the configured options would be
                # dropped for them.
                raise ValueError(
                    "comm.process_group_options is not supported with "
                    "compile.enable_fsdp_ag_rs_overlap or compile.ep_overlap.enabled"
                )
            if self.compile.trace_optimizer_step:
                if self.parallelism.pipeline_parallel_degree > 1:
                    raise ValueError(
                        "compile.trace_optimizer_step is not supported with pipeline "
                        "parallelism yet: the optimizer step would need its own "
                        "stage and schedule action."
                    )
                if self.sdc_replayer is not None:
                    raise ValueError(
                        "compile.trace_optimizer_step does not support SDC replay: "
                        "replay reruns a step whose graph already "
                        "applied the optimizer step."
                    )
                if self.compile.memory_policy == "sac_and_paged_stash":
                    raise ValueError(
                        "compile.trace_optimizer_step does not support "
                        "memory_policy='sac_and_paged_stash': an "
                        "overflowed step cannot be skipped after its graph applied "
                        "the optimizer step."
                    )
                if self.compile.precompile_artifact_dir:
                    raise ValueError(
                        "compile.trace_optimizer_step is not supported with "
                        "precompiled artifacts."
                    )
            if self.activation_remat is not None and (
                self.activation_remat.offloads_activations
                or self.activation_remat.quantizes_activations
            ):
                raise ValueError(
                    "Activation offloading and quantization rely on eager "
                    "saved-tensor hooks, "
                    "which GraphTrainer's traced step does not run; use its "
                    "CPU-offload graph pass instead."
                )
            # to_graph_trainer_config and the flavor builders turn these off;
            # this catches a transform applied afterwards that builds them with
            # the eager default.
            enabled = [
                fqn
                for fqn, linear_config, _, _ in self.model.traverse(Linear.Config)
                if linear_config.inplace_wgrad_accum
            ]
            if enabled:
                raise ValueError(
                    "GraphTrainer traces the backward, which cannot add a WGRAD "
                    "into weight.grad in place. Set inplace_wgrad_accum=False on "
                    f"{enabled}."
                )
            from torchtitan.models.common.attention.cp_kda import (
                ContextParallelInnerKDA,
            )

            # TODO: trace Attention Gym's state-passing KDA CP once its staged
            # kernels (state summaries, slot folds, chunk passes) are registered
            # ops with fake implementations; today they launch raw Triton kernels.
            untraceable = [
                fqn
                for fqn, _, _, _ in self.model.traverse(ContextParallelInnerKDA.Config)
            ]
            if untraceable:
                raise ValueError(
                    "GraphTrainer cannot trace ContextParallelInnerKDA, Attention "
                    "Gym's state-passing KDA context parallelism. Use "
                    f"UlyssesInnerKDA on {untraceable}."
                )
            if self.parallelism.pipeline_parallel_degree > 1:
                from torchtitan.models.common.attention.cp_attention import Ulysses

                # TODO: support once spmd_types' all_to_all uses functional
                # collectives. Its in-place c10d all_to_all traces with a
                # ProcessGroup object, which GraphPP's graph partitioning and
                # compilation cannot handle.
                ulysses = [fqn for fqn, _, _, _ in self.model.traverse(Ulysses.Config)]
                if ulysses:
                    raise ValueError(
                        "GraphPP does not support Ulysses context parallelism, "
                        f"used by {ulysses}."
                    )
            # SimpleFSDP reduces every parameter over DP x CP, which is wrong
            # for a vocab sharded over CP.
            vocab_on_cp = [
                fqn
                for config_type in (VocabParallelEmbedding.Config, Linear.Config)
                for fqn, module_config, _, _ in self.model.traverse(config_type)
                if state_shard_axis(module_config.sharding_config, "weight", dim=0)
                == MeshAxisName.CP
            ]
            if vocab_on_cp:
                raise ValueError(
                    "GraphTrainer does not support CP vocab parallelism "
                    f"(set on {vocab_on_cp})."
                )

    engine_cls = GraphTrainingEngine
    engine: GraphTrainingEngine

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        if (
            config.validator is not None
            and not config.training.disable_accelerator_graphs
        ):
            logger.warning("GraphTrainer validation runs without CUDA graphs.")
        if (
            not self.engine.parallelism_context.pp_enabled
            and self.engine.pp_schedule.num_microbatches > 1
        ):
            self.num_pp_microbatches = self.engine.pp_schedule.num_microbatches
            self.gradient_accumulation_steps = 1
