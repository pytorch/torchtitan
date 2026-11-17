# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import grain.python as grain
from verifiers.v1.configs.taskset import TasksetConfig as VerifiersTasksetConfig
from verifiers.v1.tasksets.harbor import HarborConfig

# TODO: import `cache_dir` from a public Verifiers module once one exports it. A Verifiers bump may move it.
from verifiers.v1.tasksets.harbor.taskset import cache_dir
from verifiers.v1.utils.loaders import load_taskset

from torchtitan.rl.examples.verifiers.worker_setup import register_local_taskset_alias
from torchtitan.rl.rollout.data import RLDataset


@dataclass(frozen=True, kw_only=True, slots=True)
class VerifiersTaskSample:
    """One task's data; the rollout worker builds the Verifiers task from it."""

    # TODO: Consider sending the task's fields as one lazily deserialized object, decoded
    # only where the task runs. The hops before it (the controller, a checkpoint of pending
    # samples) would copy bytes, not a nested dict.
    verifiers_task_data: dict[str, Any]


class VerifiersTaskDataset(RLDataset):
    """Adapt one Verifiers taskset to a resumable Grain iterator."""

    # TODO: implement this as a SourceConfig and reuse SingleDatasetConfig once
    # Rollouter supplies the core data pipeline's build context and iteration policy.

    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        verifiers_taskset: VerifiersTasksetConfig
        """Typed configuration for the Verifiers taskset to load."""

        num_tasks: int | None = None
        """Optional task cap, required when the taskset is infinite."""

        seed: int = 42
        """Seed used to produce a reproducible task order."""

        shuffle: bool = True
        """Whether to shuffle the materialized task order before repetition."""

        def __post_init__(self) -> None:
            if self.num_tasks is not None and self.num_tasks <= 0:
                raise ValueError("num_tasks must be positive")

        @property
        def paths_on_every_host(self) -> list[str]:
            # Harbor samples point into the Harbor cache (e.g. ~/.cache/harbor/local_tmax_v1/<task>);
            # every worker host needs that cache dir for grading.
            if isinstance(self.verifiers_taskset, HarborConfig):
                return [str(cache_dir(self.verifiers_taskset))]
            return []

        def to_dict(self) -> dict[str, Any]:
            return {
                "verifiers_taskset": self.verifiers_taskset.model_dump(mode="json"),
                "num_tasks": self.num_tasks,
                "seed": self.seed,
                "shuffle": self.shuffle,
            }

    def __init__(self, config: Config) -> None:
        verifiers_taskset_config = config.verifiers_taskset.model_copy(
            update={"id": register_local_taskset_alias(config.verifiers_taskset.id)}
        )
        verifiers_taskset = load_taskset(verifiers_taskset_config)
        if config.num_tasks is None and verifiers_taskset.INFINITE:
            raise ValueError(
                f"Verifiers taskset {config.verifiers_taskset.id!r} is infinite; "
                "num_tasks is required"
            )
        verifiers_taskset = (
            verifiers_taskset
            if config.num_tasks is None
            else verifiers_taskset.take(config.num_tasks)
        )
        if config.shuffle:
            verifiers_taskset = verifiers_taskset.shuffle(config.seed)
        tasks = list(verifiers_taskset)
        if not tasks:
            raise ValueError(
                f"Verifiers taskset {config.verifiers_taskset.id!r} yielded no tasks"
            )
        if config.num_tasks is not None and len(tasks) != config.num_tasks:
            raise ValueError(
                f"Verifiers taskset {config.verifiers_taskset.id!r} yielded {len(tasks)} "
                f"tasks, expected {config.num_tasks}"
            )

        samples = [
            VerifiersTaskSample(verifiers_task_data=task.data.model_dump(mode="json"))
            for task in tasks
        ]
        dataset = grain.MapDataset.source(samples)
        self._iterator = iter(dataset.repeat().to_iter_dataset())

    def __iter__(self) -> Iterator[VerifiersTaskSample]:
        return self

    def __next__(self) -> VerifiersTaskSample:
        return next(self._iterator)

    def state_dict(self) -> dict:
        return self._iterator.get_state()

    def load_state_dict(self, state_dict: dict) -> None:
        self._iterator.set_state(state_dict)
