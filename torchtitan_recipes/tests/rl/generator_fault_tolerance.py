# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A CI recipe that kills generator processes mid-run, for generator fault tolerance."""

import dataclasses
import os
import signal
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch

from torchtitan.rl.controller.controller import Controller, ValidationConfig
from torchtitan.rl.controller.generator_fault_tolerance import GeneratorFaultTolerance
from torchtitan.rl.generator.types import FinishedRequest
from torchtitan.rl.generator.vllm.engine import VLLMEngine

from torchtitan_recipes.tests.rl.alphabet_sort import rl_grpo_fsdp2_gen_tp2_no_compile


# Generator 2 checks at the pull after the last step that generator 0's restart has rejoined.
_RESTART_DEADLINE_LOAD = 251


class _GeneratorKillVLLMEngine(VLLMEngine):
    """SIGKILLs TP rank 1 of generator 0 mid-rollout, of generator 1 mid-pull once generator 0's restart
    has loaded the weights, and of generator 2 at the deadline if the restart never did."""

    @dataclass(kw_only=True, slots=True)
    class Config(VLLMEngine.Config):
        pass

    def __init__(
        self,
        config: Config,
        *,
        rank: int,
        generator_name: str,
        output_dir: str,
        **kwargs: Any,
    ):
        super().__init__(
            config,
            rank=rank,
            generator_name=generator_name,
            output_dir=output_dir,
            **kwargs,
        )
        self._dies_in_step = rank == 1 and generator_name == "generator_0"
        self._dies_in_load = rank == 1 and generator_name == "generator_1"
        self._marks_restart = rank == 0 and generator_name == "generator_0_r1"
        self._checks_restart = rank == 1 and generator_name == "generator_2"
        self._restart_mark = os.path.join(output_dir, "generator_0_rejoined")
        self._num_loads = 0

    def step(self) -> list[FinishedRequest]:
        # The first load is policy version 0's, so two loads mean version 1 is in.
        if self._dies_in_step and self._num_loads >= 2:
            os.kill(os.getpid(), signal.SIGKILL)
        return super().step()

    def load_model_state_dict(
        self, fetch: Callable[[dict[str, torch.Tensor]], Iterable[str]]
    ) -> None:
        self._num_loads += 1
        rejoined = os.path.exists(self._restart_mark)
        # With two of the three generators required, generator 2 dying fails the run, which it does
        # if generator 0's restart has not rejoined by the deadline.
        if (self._dies_in_load and rejoined) or (
            self._checks_restart
            and self._num_loads == _RESTART_DEADLINE_LOAD
            and not rejoined
        ):
            os.kill(os.getpid(), signal.SIGKILL)
        super().load_model_state_dict(fetch)
        if self._marks_restart and self._num_loads == 1:
            open(self._restart_mark, "w").close()


def rl_grpo_generator_fault_tolerance() -> Controller.Config:
    """Three TP=2 generators, two of them required, of which two lose a process and restart in place."""
    config = rl_grpo_fsdp2_gen_tp2_no_compile()
    engine = config.generator.engine
    config.generator.engine = _GeneratorKillVLLMEngine.Config(
        **{
            field.name: getattr(engine, field.name)
            for field in dataclasses.fields(engine)
        }
    )
    config.generator_fault_tolerance = GeneratorFaultTolerance.Config(
        min_healthy_generators=2, max_restarts_per_generator=1
    )
    # Steps take under 1s and a restart rejoins within about 100s of its kill, so the deadline, the
    # last pull, comes more than twice that late.
    config.async_loop.num_training_steps = _RESTART_DEADLINE_LOAD - 1
    # Skip validation and save only after the last step, so the steps keep that pace.
    config.async_loop.validation = ValidationConfig(steps=0)
    config.trainer.checkpointer.interval = config.async_loop.num_training_steps
    return config
