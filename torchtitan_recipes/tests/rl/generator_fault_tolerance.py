# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A CI recipe that injects generator failures mid-run on a schedule, for generator fault tolerance."""

import logging
import os
import re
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
    """A failure of rank ``rank`` of the generator incarnation named ``generator``, in an engine step or at
    the start of a model state dict load."""

    generator: str
    rank: int
    at: Literal["step", "load"]
    after_loads: int
    """Fires once this many loads finished, the first being policy version 0's."""
    waits_for: str | None = None
    """Fires only once this generator incarnation served turns after its first load, such as another
    generator's restart."""
    action: Literal["sigkill", "sigstop", "raise"] = "sigkill"
    """Kill the process, freeze it, or raise inside the engine, which ends the engine loop in a step and
    fails the pull in a load."""


def _markers_dir(output_dir: str) -> str:
    """Where each failure marks that it fired and each generator incarnation that it served turns."""
    return os.path.join(output_dir, "failure_injection")


def _split_incarnation(generator: str) -> tuple[str, int]:
    """The generator name and restart count of an incarnation, which ``restart_generator`` names ``<name>_r<k>``."""
    match = re.fullmatch(r"(.+)_r(\d+)", generator)
    return (generator, 0) if match is None else (match[1], int(match[2]))


class GeneratorFailureInjector:
    """Fires the failures scheduled for one rank of one generator incarnation, each once per run, and marks
    the incarnation once its rank 0 steps after a load: a restart steps only once it rejoined routing."""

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
            if failure.generator == generator_name and failure.rank == rank
        ]
        self._generator_name = generator_name
        self._rank = rank
        self._markers_dir = _markers_dir(output_dir)
        os.makedirs(self._markers_dir, exist_ok=True)
        self._num_loads = 0
        self._served = False

    def before_step(self) -> None:
        if self._num_loads and not self._served and self._rank == 0:
            self._served = True
            open(
                os.path.join(self._markers_dir, f"{self._generator_name}.served"), "w"
            ).close()
        self._maybe_fail("step")

    def before_load(self) -> None:
        self._maybe_fail("load")

    def after_load(self) -> None:
        self._num_loads += 1

    def _maybe_fail(self, at: str) -> None:
        for index, failure in self._failures:
            if failure.at != at or self._num_loads < failure.after_loads:
                continue
            if failure.waits_for is not None and not os.path.exists(
                os.path.join(self._markers_dir, f"{failure.waits_for}.served")
            ):
                continue
            # An exclusive create, so a failure fires once even if its process keeps running.
            try:
                os.close(
                    os.open(
                        os.path.join(self._markers_dir, f"failure_{index}.fired"),
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    )
                )
            except FileExistsError:
                continue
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


class FailureInjectingVLLMEngine(VLLMEngine):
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
        return super().step()

    def load_model_state_dict(
        self, fetch: Callable[[dict[str, torch.Tensor]], Iterable[str]]
    ) -> None:
        self._failure_injector.before_load()
        super().load_model_state_dict(fetch)
        self._failure_injector.after_load()


class FailureInjectionController(Controller):
    """Fails the run when a scheduled generator failure never fired, or a generator it took down never
    served turns again while it had restarts left."""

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
        fault_tolerance = self.config.generator_fault_tolerance
        max_restarts = (
            0 if fault_tolerance is None else fault_tolerance.max_restarts_per_generator
        )
        markers_dir = _markers_dir(self.config.dump_folder)
        failures = self.config.generator.engine.failures
        missing = []
        for index, failure in enumerate(failures):
            if not os.path.exists(os.path.join(markers_dir, f"failure_{index}.fired")):
                missing.append(f"failure {index} on {failure.generator} never fired")
            name, restarts = _split_incarnation(failure.generator)
            restart = f"{name}_r{restarts + 1}"
            if restarts < max_restarts and not os.path.exists(
                os.path.join(markers_dir, f"{restart}.served")
            ):
                missing.append(f"{restart} never served turns")
        if missing:
            raise AssertionError(
                f"Injected generator failures did not run as scheduled: {', '.join(missing)}"
            )
        logger.info(
            f"All {len(failures)} injected generator failures fired, and each generator they took down "
            "served turns again while it had restarts left"
        )


def rl_grpo_generator_fault_tolerance() -> FailureInjectionController.Config:
    """Three TP=2 generators, two of them required, of which two lose a process and restart in place."""
    config = derive(
        rl_grpo_fsdp2_gen_tp2_no_compile(), FailureInjectionController.Config
    )
    config.generator.engine = derive(
        config.generator.engine,
        FailureInjectingVLLMEngine.Config,
        failures=(
            # Mid-rollout, once policy version 1 has loaded.
            GeneratorFailure(generator="generator_0", rank=1, at="step", after_loads=2),
            # Mid-pull, once generator 0's restart serves turns.
            GeneratorFailure(
                generator="generator_1",
                rank=1,
                at="load",
                after_loads=1,
                waits_for="generator_0_r1",
            ),
        ),
    )
    config.generator_fault_tolerance = GeneratorFaultTolerance.Config(
        min_healthy_generators=2, max_restarts_per_generator=1
    )
    # Steps take under 1s and a restart rejoins within about 100s of its kill. The second kill waits for the
    # first restart, so 250 steps leave both restarts time to serve.
    config.async_loop.num_training_steps = 250
    # Skip validation and save only after the last step, so the steps keep that pace.
    config.async_loop.validation = ValidationConfig(steps=0)
    config.trainer.checkpointer.interval = config.async_loop.num_training_steps
    return config
