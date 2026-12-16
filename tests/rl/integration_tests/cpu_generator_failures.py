# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The real RL controller, router, and Monarch processes on CPU, with a fake engine and trainer, for
injecting generator failures without GPUs."""

import logging
import os
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.distributed as dist
from monarch.actor import concurrent_endpoint

from torchtitan.config import derive
from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.actors.monarch.provisioning import (
    compute_generator_world_size,
    generator_role_names,
)
from torchtitan.rl.actors.monarch.system import MonarchActorSystem
from torchtitan.rl.actors.system import TrainerHandle
from torchtitan.rl.controller.controller import ValidationConfig
from torchtitan.rl.examples.alphabet_sort import AlphabetSortDataset
from torchtitan.rl.generator.engine import GenerationEngine
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import (
    EngineRequest,
    FinishedRequest,
    RequestMetricsInputs,
)
from torchtitan.rl.scheduling.generator_scheduler import GeneratorScheduler
from torchtitan.rl.trainer.trainer import OptimizerStepOutput, Trainer
from torchtitan.rl.transport.model_state_dict import (
    ModelStateDictTransport,
    TensorShard,
    TrainerSource,
)

from torchtitan_recipes.tests.rl.alphabet_sort import rl_grpo_fsdp2_gen_tp2_no_compile
from torchtitan_recipes.tests.rl.generator_fault_tolerance import (
    FailureInjectionController,
    GeneratorFailure,
    GeneratorFailureInjector,
)

logger = logging.getLogger(__name__)

_ASSETS = os.path.join(os.path.dirname(__file__), "..", "..", "assets")


def _model_state_dict() -> dict[str, torch.Tensor]:
    """The tiny model state dict the fake trainer pushes and each fake engine loads."""
    return {"weight": torch.zeros(1024)}


class _FakeGenerationEngine(GenerationEngine):
    """Finishes each request in one step and loads a tiny model state dict, firing the generator failures its
    config schedules."""

    @dataclass(kw_only=True, slots=True)
    class Config(GenerationEngine.Config):
        failures: tuple[GeneratorFailure, ...]

    def __init__(
        self,
        config: Config,
        *,
        parallelism: InferenceParallelismConfig,
        rank: int,
        generator_name: str,
        output_dir: str,
        **kwargs: Any,
    ):
        # vLLM starts the default process group, which the generator's collectives need.
        dist.init_process_group(backend="gloo", init_method="env://")
        self.config = config
        self._data_parallel_size = parallelism.data_parallel_degree
        self._data_parallel_rank = rank // parallelism.tensor_parallel_degree
        self._model_state_dict = _model_state_dict()
        self._prefetched_model_state_dict = _model_state_dict()
        self._requests: list[EngineRequest] = []
        self._failure_injector = GeneratorFailureInjector(
            config.failures,
            generator_name=generator_name,
            rank=rank,
            output_dir=output_dir,
        )

    @property
    def data_parallel_size(self) -> int:
        return self._data_parallel_size

    @property
    def data_parallel_rank(self) -> int:
        return self._data_parallel_rank

    @property
    def prefetched_model_state_dict(self) -> dict[str, torch.Tensor]:
        return self._prefetched_model_state_dict

    def add_requests(
        self, requests: list[EngineRequest]
    ) -> list[tuple[str, Exception]]:
        self._requests.extend(requests)
        return []

    def has_unfinished_requests(self) -> bool:
        return bool(self._requests)

    def step(self) -> list[FinishedRequest]:
        self._failure_injector.before_step()
        requests, self._requests = self._requests, []
        finished = []
        for request in requests:
            # Answer with the end of the request's own prompt, closed by its stop token.
            token_ids = [
                *request.prompt.token_ids[-2:],
                *request.sampling.stop_token_ids[:1],
            ]
            finished.append(
                FinishedRequest(
                    request_id=request.request_id,
                    token_ids=token_ids,
                    token_logprobs=[-1.0] * len(token_ids),
                    finish_reason="stop",
                    metrics_inputs=RequestMetricsInputs(
                        num_cached_tokens=None, has_stats=False
                    ),
                )
            )
        self._failure_injector.after_step(finished)
        return finished

    def load_model_state_dict(
        self, fetch: Callable[[dict[str, torch.Tensor]], Iterable[str]]
    ) -> None:
        self._failure_injector.before_load()
        list(fetch(self._model_state_dict))
        self._failure_injector.after_load()

    def shutdown(self) -> None:
        pass


class _FakeTrainerActor(Actor):
    """The trainer endpoints the controller calls, on one CPU rank: each optimizer step advances the policy
    version and each push stages the tiny model state dict through the real transport."""

    def __init__(self, config: Trainer.Config, **kwargs: Any) -> None:
        self._policy_version = 0
        self._model_state_dict = _model_state_dict()
        self._model_state_dict_transport: ModelStateDictTransport | None = None

    @concurrent_endpoint
    async def get_policy_version(self) -> int:
        return self._policy_version

    @concurrent_endpoint
    async def get_resume_state(self) -> dict[str, Any] | None:
        return None

    @concurrent_endpoint
    async def register_model_state_dict_source(
        self,
        config: ModelStateDictTransport.Config,
        *,
        generator_rank_layouts: list[dict[str, TensorShard]],
    ) -> TrainerSource:
        self._model_state_dict_transport = config.build()
        return self._model_state_dict_transport.register_trainer_source(
            self._model_state_dict,
            generator_rank_layouts=generator_rank_layouts,
            transfer_dtype=None,
            preserve_dtype_keys=frozenset(),
        )

    @concurrent_endpoint
    async def push_model_state_dict(self) -> None:
        assert self._model_state_dict_transport is not None
        self._model_state_dict_transport.stage(self._model_state_dict)

    @concurrent_endpoint
    async def forward_backward(
        self,
        microbatch_groups: list[list[Any]],
        global_loss_token_counts: torch.Tensor,
        global_routing_token_counts: torch.Tensor,
    ) -> dict[str, float]:
        return {"loss/mean": 0.0}

    @concurrent_endpoint
    async def optim_step(
        self, *, resume_state: dict[str, Any], last_step: bool = False
    ) -> OptimizerStepOutput:
        self._policy_version += 1
        return OptimizerStepOutput(policy_version=self._policy_version, metrics={})

    @concurrent_endpoint
    async def sync_log_step(self, step: int, relative_step: int | None = None) -> None:
        pass

    @concurrent_endpoint
    async def close(self) -> None:
        pass


class _MonarchActorSystemWithFakeTrainer(MonarchActorSystem):
    """The Monarch actor system with a :class:`_FakeTrainerActor` for its trainer."""

    @dataclass(kw_only=True, slots=True)
    class Config(MonarchActorSystem.Config):
        pass

    async def spawn_trainer(
        self, config: Trainer.Config, *, dp_degree: int, **kwargs: Any
    ) -> TrainerHandle:
        assert self._trainer_mesh is not None, "provision before spawning"
        self._trainer = self._trainer_mesh.spawn(
            "trainer", _FakeTrainerActor, config, **kwargs
        )
        # One trainer rank, so the whole mesh serves as every handle.
        return TrainerHandle(
            all_ranks=self._trainer, rank0=self._trainer, by_dp_rank=[self._trainer]
        )


def cpu_run_env(output_dir: str) -> dict[str, str]:
    """This process's environment, set up for a run of a recipe in this module writing to ``output_dir``: no process
    sees a GPU and nothing reaches the Hub."""
    env = dict(os.environ)
    # An invalid id for each of the 11 processes the run places on a GPU (the trainer's and the 5
    # generators' 2 each), so none of them sees one.
    env["CUDA_VISIBLE_DEVICES"] = ",".join(["-1"] * 11)
    # The dataset is a local file: cache it under the run and never reach the Hub.
    env["HF_DATASETS_CACHE"] = os.path.join(output_dir, "datasets_cache")
    env["HF_HUB_OFFLINE"] = "1"
    return env


def rl_grpo_generator_failures_cpu() -> FailureInjectionController.Config:
    """Five TP=2 CPU generators, one of them required, that lose a process, a pull, an engine loop, and a
    frozen process while training goes on with the fifth, and restart each in place."""
    config = derive(
        rl_grpo_fsdp2_gen_tp2_no_compile(), FailureInjectionController.Config
    )
    config.hf_assets_path = os.path.join(_ASSETS, "tokenizer")
    config.actor_system = _MonarchActorSystemWithFakeTrainer.Config()
    config.num_generators = 5
    config.trainer.parallelism.data_parallel_shard_degree = 1
    config.generator.engine = _FakeGenerationEngine.Config(
        failures=(
            GeneratorFailure(
                generator_name="generator_0",
                rank=1,
                at="step",
                after_loads=2,
                action="sigkill",
            ),
            # Raised on one rank, the load fails on every rank, and so does generator 1's pull.
            GeneratorFailure(
                generator_name="generator_1",
                rank=1,
                at="load",
                after_loads=2,
                action="raise",
            ),
            # Rank 0's engine loop fails its turns, which rerun on other generators.
            GeneratorFailure(
                generator_name="generator_2",
                rank=0,
                at="step",
                after_loads=3,
                action="raise",
            ),
            GeneratorFailure(
                generator_name="generator_3",
                rank=1,
                at="step",
                after_loads=3,
                action="sigstop",
            ),
        )
    )
    config.generator_scheduler = GeneratorScheduler.Config(
        min_healthy_generators=1, max_restarts_per_generator=1
    )
    config.rollouter.training_dataloader.dataset = AlphabetSortDataset.Config(
        seed=42, hf_dataset=os.path.join(_ASSETS, "alphabet_sort_test")
    )
    config.async_loop.validation = ValidationConfig(steps=0)
    # The fake trainer never reads microbatches, so the builder needs no RDMA owner.
    config.async_loop.training_batch_builder.rdma_min_tensor_bytes = None
    # Long enough for the owners to absorb Monarch's reports of the dead and frozen processes and for each restart to
    # finish a request while the run trains: in our runs both happened at least 20s before the last step.
    config.async_loop.num_training_steps = 100
    return config


def rl_grpo_random_generator_failures_cpu() -> FailureInjectionController.Config:
    """:func:`rl_grpo_generator_failures_cpu` with random failures, drawn from the seed in
    ``TORCHTITAN_RL_GENERATOR_FAILURE_SEED`` (0 by default)."""
    config = rl_grpo_generator_failures_cpu()
    scheduler_config = config.generator_scheduler
    assert scheduler_config.min_healthy_generators is not None
    per_generator_world_size = compute_generator_world_size(
        config.generator.parallelism
    )
    # A seed always gives the same failures: one on each generator the run can lose, at a random rank, point, and kind.
    seed = int(os.environ.get("TORCHTITAN_RL_GENERATOR_FAILURE_SEED", "0"))
    rng = random.Random(seed)
    failures = tuple(
        GeneratorFailure(
            generator_name=generator_name,
            rank=rng.randrange(per_generator_world_size),
            at=rng.choice(("step", "load")),
            # At most 3 like the fixed schedule, which num_training_steps is sized for.
            after_loads=rng.randint(1, 3),
            action=rng.choice(("sigkill", "sigstop", "raise")),
        )
        for generator_name in rng.sample(
            generator_role_names(config.num_generators),
            config.num_generators - scheduler_config.min_healthy_generators,
        )
    )
    logger.info(f"Random generator failures for seed {seed}: {failures}")
    config.generator.engine = replace(config.generator.engine, failures=failures)
    return config
