# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchFT for GraphTrainer: the whole-step graph with SimpleFSDP."""

from dataclasses import dataclass, field
from typing import Any

from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.experiments.graph_trainer.trainer import (
    GraphTrainer,
    GraphTrainingEngine,
)
from torchtitan.experiments.torchft.trainer import (
    FaultTolerantTrainer,
    FaultTolerantTrainingEngine,
)
from torchtitan.training_engine import ForwardBackwardResult


class FaultTolerantGraphTrainingEngine(
    FaultTolerantTrainingEngine, GraphTrainingEngine
):
    """GraphTrainer's traced step with TorchFT's Manager and components.

    FaultTolerantTrainingEngine brings the Manager, the TorchFT optimizer and
    checkpointer, and the committed step; GraphTrainingEngine the parallelize
    arguments and the traced forward/backward. SimpleFSDP reduces the
    gradients over its device mesh inside the graph, where TorchFT has no
    all-reduce hook, so forward_backward averages them over the replica groups
    after the graph, before optim_step clips them, votes and steps.
    """

    def _num_data_parallel_ranks(self) -> int:
        # The replica groups split a train step's tokens too, as in
        # FaultTolerantTrainer's gradient accumulation steps.
        num_ranks, _ = self.ft_manager.get_dp_info(
            super()._num_data_parallel_ranks(), 0
        )
        return num_ranks

    def forward_backward(self, **kwargs: Any) -> ForwardBackwardResult:
        result = super().forward_backward(**kwargs)
        self.ft_manager.allreduce_gradients(self.model_parts)
        return result


class FaultTolerantGraphTrainer(FaultTolerantTrainer):
    """FaultTolerantTrainer with GraphTrainer's engine and config checks."""

    @dataclass(kw_only=True, slots=True)
    class Config(FaultTolerantTrainer.Config):
        compile: GraphTrainerCompileConfig = field(
            default_factory=GraphTrainerCompileConfig
        )
        """Whole-step compile, as in GraphTrainer.Config."""

        def __post_init__(self) -> None:
            # GraphTrainer's checks; they read Trainer.Config fields only.
            # pyrefly: ignore [bad-argument-type]
            GraphTrainer.Config.__post_init__(self)
            # FaultTolerantTrainer.Config's own check, which its __post_init__
            # runs after Trainer.Config's.
            self._check_torchft_optim()
            # Paged stash with a per-step quorum: a deferred overflow check
            # skips the optimizer step in the overflowing group only, after
            # the other groups averaged its invalid gradients in; a blocking
            # one reruns the step, and the rerun's zero_grad starts a second
            # quorum in the same step, which costs the other groups a process
            # group timeout and can drop a recovering group's heal.
            if (
                self.fault_tolerance.enable
                and self.fault_tolerance.semi_sync_method is None
                and self.compile.memory_policy == "sac_and_paged_stash"
            ):
                raise ValueError(
                    "TorchFT with a per-step quorum does not support "
                    'memory_policy="sac_and_paged_stash": its overflow handling '
                    "either skips the step in one replica group only "
                    '(overflow_check="deferred") or reruns the step and starts '
                    'a second quorum in it (overflow_check="blocking").'
                )

    engine_cls = FaultTolerantGraphTrainingEngine
    engine: FaultTolerantGraphTrainingEngine

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        # As GraphTrainer: GraphRuntime runs the gradient accumulation steps
        # of a train step as its microbatches.
        if (
            not self.engine.parallelism_context.pp_enabled
            and self.engine.pp_schedule.num_microbatches > 1
        ):
            self.num_pp_microbatches = self.engine.pp_schedule.num_microbatches
            self.gradient_accumulation_steps = 1
