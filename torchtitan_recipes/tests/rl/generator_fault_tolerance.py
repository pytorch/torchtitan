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


class _GeneratorKillVLLMEngine(VLLMEngine):
    """SIGKILLs TP rank 1 of generator 0 in its first engine step once policy version 1 is loaded,
    and of generator 1 while it loads policy version 2."""

    @dataclass(kw_only=True, slots=True)
    class Config(VLLMEngine.Config):
        pass

    def __init__(
        self, config: Config, *, rank: int, generator_name: str, **kwargs: Any
    ):
        super().__init__(config, rank=rank, generator_name=generator_name, **kwargs)
        self._dies_in_step = rank == 1 and generator_name == "generator_0"
        self._dies_in_load = rank == 1 and generator_name == "generator_1"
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
        if self._dies_in_load and self._num_loads == 3:
            os.kill(os.getpid(), signal.SIGKILL)
        super().load_model_state_dict(fetch)


def rl_grpo_generator_fault_tolerance() -> Controller.Config:
    """Three TP=2 generators, of which two lose a process mid-run while training goes on with one."""
    config = rl_grpo_fsdp2_gen_tp2_no_compile()
    engine = config.generator.engine
    config.generator.engine = _GeneratorKillVLLMEngine.Config(
        **{
            field.name: getattr(engine, field.name)
            for field in dataclasses.fields(engine)
        }
    )
    config.generator_fault_tolerance = GeneratorFaultTolerance.Config(
        min_healthy_generators=1
    )
    # Steps take under 1s, so 100 of them outlast Monarch reporting the dead processes, 30s after
    # they stop answering, by about a minute.
    config.async_loop.num_training_steps = 100
    # Skip validation and save only after the last step, so the steps keep that pace.
    config.async_loop.validation = ValidationConfig(steps=0)
    config.trainer.checkpointer.interval = config.async_loop.num_training_steps
    return config
