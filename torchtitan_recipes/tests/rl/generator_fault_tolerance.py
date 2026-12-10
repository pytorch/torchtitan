# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A CI recipe that injects generator failures mid-run from a schedule, for generator fault tolerance."""

import logging
import os
import shutil
import signal
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from torchtitan.config import derive
from torchtitan.rl.controller.controller import Controller, ValidationConfig
from torchtitan.rl.controller.generator_fault_tolerance import GeneratorFaultTolerance
from torchtitan.rl.generator.types import FinishedRequest
from torchtitan.rl.generator.vllm.engine import VLLMEngine

from torchtitan_recipes.tests.rl.alphabet_sort import rl_grpo_fsdp2_gen_tp2_no_compile

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True, slots=True)
class GeneratorFailure:
    """A failure of rank ``rank`` of the generator named ``generator_name``, in an engine step or at the
    start of a model state dict load."""

    generator_name: str
    rank: int
    at: Literal["step", "load"]
    after_loads: int
    """Fires once this many loads finished, the first being policy version 0's."""
    action: Literal["sigkill", "sigstop", "raise"]
    """Kill the process, freeze it, or raise inside the engine, which ends the engine loop."""


def _markers_dir(output_dir: str) -> str:
    """Where each failure marks that it fired and each generator that its engine finished a request after a load."""
    return os.path.join(output_dir, "failure_injection")


class GeneratorFailureInjector:
    """Fires the failures scheduled for one rank of one generator, each once, and marks the generator served once
    its rank 0's engine finishes a request after a load."""

    def __init__(
        self,
        failures: Sequence[GeneratorFailure],
        *,
        generator_name: str,
        rank: int,
        output_dir: str,
    ) -> None:
        # Numbered by their place in the whole schedule, which names their markers.
        self._failures = [
            (index, failure)
            for index, failure in enumerate(failures)
            if failure.generator_name == generator_name and failure.rank == rank
        ]
        self._generator_name = generator_name
        self._rank = rank
        self._markers_dir = _markers_dir(output_dir)
        os.makedirs(self._markers_dir, exist_ok=True)
        self._num_loads = 0
        self._served = False

    def before_step(self) -> None:
        self._maybe_fail("step")

    def after_step(self, finished: list[FinishedRequest]) -> None:
        if self._rank == 0 and self._num_loads and finished and not self._served:
            self._served = True
            open(
                os.path.join(self._markers_dir, f"{self._generator_name}.served"), "w"
            ).close()

    def before_load(self) -> None:
        self._maybe_fail("load")

    def after_load(self) -> None:
        self._num_loads += 1

    def _maybe_fail(self, at: str) -> None:
        for index, failure in self._failures:
            if failure.at != at or self._num_loads < failure.after_loads:
                continue
            # Marked first, since a killed process writes nothing after. A fired failure leaves this
            # engine no later step or load, so firing twice is a bug the exclusive create raises.
            open(os.path.join(self._markers_dir, f"failure_{index}.fired"), "x").close()
            logger.info(
                f"Injecting failure {index}: {failure.action} on rank {self._rank} of "
                f"{self._generator_name} at a {at} after {self._num_loads} loads"
            )
            if failure.action == "raise":
                raise RuntimeError(
                    f"Injected failure {index} of {self._generator_name}"
                )
            os.kill(
                os.getpid(),
                signal.SIGKILL if failure.action == "sigkill" else signal.SIGSTOP,
            )


class _FailureInjectingVLLMEngine(VLLMEngine):
    """A vLLM engine that fires the generator failures its config schedules."""

    @dataclass(kw_only=True, slots=True)
    class Config(VLLMEngine.Config):
        failures: tuple[GeneratorFailure, ...]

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
        self._failure_injector = GeneratorFailureInjector(
            config.failures,
            generator_name=generator_name,
            rank=rank,
            output_dir=output_dir,
        )

    def step(self) -> list[FinishedRequest]:
        self._failure_injector.before_step()
        finished = super().step()
        self._failure_injector.after_step(finished)
        return finished

    def load_model_state_dict(
        self, fetch: Callable[[dict[str, torch.Tensor]], Iterable[str]]
    ) -> None:
        self._failure_injector.before_load()
        super().load_model_state_dict(fetch)
        self._failure_injector.after_load()


class FailureInjectionController(Controller):
    """Fails the run, once training ends, if it stopped before its last step, a scheduled failure never fired, or
    the restart of a generator it took down, with restarts left, never had its engine finish a request."""

    @dataclass(kw_only=True, slots=True)
    class Config(Controller.Config):
        pass

    async def setup_async(self) -> None:
        # Markers of an earlier run in the same output folder would count as this run's.
        markers_dir = _markers_dir(self.config.dump_folder)
        if os.path.exists(markers_dir):
            shutil.rmtree(markers_dir)
        await super().setup_async()

    async def run(self) -> None:
        await super().run()
        # A nonfinite loss ends training early, and `run` still returns.
        num_steps = self.config.async_loop.num_training_steps
        if self._trainer_policy_version < num_steps:
            raise AssertionError(
                f"Training stopped after step {self._trainer_policy_version} of {num_steps}"
            )
        markers_dir = _markers_dir(self.config.dump_folder)
        failures = self.config.generator.engine.failures
        missing = [
            f"failure {index} on {failure.generator_name} never fired"
            for index, failure in enumerate(failures)
            if not os.path.exists(os.path.join(markers_dir, f"failure_{index}.fired"))
        ]
        fault_tolerance = self.config.generator_fault_tolerance
        max_restarts = (
            0 if fault_tolerance is None else fault_tolerance.max_restarts_per_generator
        )
        for failure in failures:
            restart = f"{failure.generator_name}_r1"
            if max_restarts > 0 and not os.path.exists(
                os.path.join(markers_dir, f"{restart}.served")
            ):
                missing.append(f"{restart} never finished a request")
        if missing:
            raise AssertionError(
                f"Injected generator failures did not run as scheduled: {', '.join(missing)}"
            )
        logger.info(
            f"All {len(failures)} scheduled generator failures fired, and each generator they took "
            "down finished a request again while it had restarts left"
        )


def rl_grpo_generator_fault_tolerance() -> FailureInjectionController.Config:
    """Three TP=2 generators, one of them required, that lose a TP peer's engine loop and a TP peer's
    process, the failures only GPUs show, and restart each in place."""
    config = derive(
        rl_grpo_fsdp2_gen_tp2_no_compile(), FailureInjectionController.Config
    )
    config.generator.engine = derive(
        config.generator.engine,
        _FailureInjectingVLLMEngine.Config,
        failures=(
            # Mid-rollout once policy version 1 loaded. Rank 0 then waits in the step's TP all-reduce,
            # which has no timeout, until the stop ends it.
            GeneratorFailure(
                generator_name="generator_0",
                rank=1,
                at="step",
                after_loads=2,
                action="raise",
            ),
            # Mid-pull, at the start of policy version 2's load.
            GeneratorFailure(
                generator_name="generator_1",
                rank=1,
                at="load",
                after_loads=2,
                action="sigkill",
            ),
        ),
    )
    config.generator_fault_tolerance = GeneratorFaultTolerance.Config(
        min_healthy_generators=1, max_restarts_per_generator=1
    )
    # On 8 A100s both restarts' engines finished a request before step 100, so 150 steps
    # leave room for slower runners.
    config.async_loop.num_training_steps = 150
    # Skip validation and save only after the last step, so the steps keep that pace.
    config.async_loop.validation = ValidationConfig(steps=0)
    assert config.trainer.checkpointer is not None
    config.trainer.checkpointer.interval = config.async_loop.num_training_steps
    return config
