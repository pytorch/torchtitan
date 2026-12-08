# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Monarch actor adapter for the RL training batch planner."""

from __future__ import annotations

from monarch.actor import endpoint

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.observability import structured_logger as sl
from torchtitan.observability.logging import init_logger
from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.rollout.training_sample_builder import (
    TrainingSampleGroup,
    TrainingSampleSpec,
)
from torchtitan.rl.trainer.training_batch_planner import (
    TrainingBatchPlan,
    TrainingBatchPlanner,
)


class _TrainingBatchPlannerActorEndpoints:
    def __init__(
        self,
        config: TrainingBatchPlanner.Config,
        *,
        num_tokens_per_microbatch_per_dp_rank: int,
        max_context_length: int,
        num_prompts_per_train_step: int,
        dp_degree: int,
        per_sample_pad_multiple: int,
        num_mtp_layers: int,
        num_pp_microbatches: int = 1,
        output_dir: str,
        enable_structured_logging: bool,
        vision_processor: VisionProcessor.Config | None = None,
    ) -> None:
        init_logger()
        sl.init_structured_logger(
            source="rl_training_batch_planner",
            output_dir=output_dir,
            rank=0,
            enable=enable_structured_logging,
        )
        super().__init__(
            config,
            num_tokens_per_microbatch_per_dp_rank=num_tokens_per_microbatch_per_dp_rank,
            max_context_length=max_context_length,
            num_prompts_per_train_step=num_prompts_per_train_step,
            dp_degree=dp_degree,
            per_sample_pad_multiple=per_sample_pad_multiple,
            num_mtp_layers=num_mtp_layers,
            num_pp_microbatches=num_pp_microbatches,
            vision_processor=vision_processor,
        )

    @endpoint
    async def add_group(
        self, *, training_sample_group: TrainingSampleGroup[TrainingSampleSpec]
    ) -> tuple[TrainingBatchPlan | None, bool]:
        """Plain `@endpoint`, not `@concurrent_endpoint`: calls run one at a time, so groups reach
        the stateful training batch planner in arrival order. `async` because Monarch rejects
        mixing sync and async endpoints."""
        return super().add_group(training_sample_group=training_sample_group)

    @endpoint
    async def sync_log_step(self, step: int) -> None:
        """Plain `@endpoint` like `add_group`, so the step is set before the next group's spans."""
        sl.set_step(step)


class TrainingBatchPlannerActor(
    Actor, _TrainingBatchPlannerActorEndpoints, TrainingBatchPlanner
):
    """Expose a :class:`TrainingBatchPlanner` through Monarch endpoints, in its own process.

    Why not plan in the controller, whose busy event loop holds the GIL:
        on the loop thread:      blocks every rollout while it runs
        in `asyncio.to_thread`:  each GIL release waits up to 5 ms to get it back (the switch
                                 interval)

    Example:
        training_batch_planner = this_host().spawn_procs(per_host={"cpus": 1}).spawn(
            "training_batch_planner",
            TrainingBatchPlannerActor,
            TrainingBatchPlanner.Config(),
            num_prompts_per_train_step=2,
            **other_init_kwargs,  # see `_TrainingBatchPlannerActorEndpoints.__init__`
        )
        await training_batch_planner.add_group.call_one(
            training_sample_group=training_sample_group_0
        )  # -> (None, True)
        plan, _ = await training_batch_planner.add_group.call_one(
            training_sample_group=training_sample_group_1
        )  # -> (TrainingBatchPlan, True)
    """
