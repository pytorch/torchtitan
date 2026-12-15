# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verifiers' Harbor taskset, declared locally so each rollout worker imports us.

A rollout worker is a spawned process, and it only imports the module behind a
locally registered taskset alias (see `_local_taskset_module` in
`torchtitan/rl/examples/verifiers/rollouter.py`). Importing this module
registers the harness alias in that process too, which Verifiers needs to
resolve the harness id.
"""

import socket
from pathlib import Path

import verifiers.v1 as vf
from verifiers.v1.tasksets.harbor import (
    HarborConfig,
    HarborData,
    HarborTask,
    HarborTaskset,
)

# TODO: import `HarborTaskConfig` from a public Verifiers module once one exports it.
#   A Verifiers bump may move it.
from verifiers.v1.tasksets.harbor.taskset import HarborTaskConfig

from torchtitan.rl.examples.verifiers.terminal_bench.harness import (
    register_harness_alias,
)

register_harness_alias()


class TerminalTasksetConfig(HarborConfig):
    """Harbor taskset config; a local class so its module is the worker's entry."""


class TerminalTask(HarborTask):
    """A Harbor task that refuses to build on a node without the `tests/` its grading reads.

    `tests/` missing, no verifier image     raises: the group fails before any sandbox starts
    `tests/` missing, a verifier image set  builds: that image carries its own /tests
    """

    def __init__(
        self, data: HarborData, config: HarborTaskConfig | None = None
    ) -> None:
        # Grading tars this directory (`HarborTask.stage_tests`). Without this check, a missing
        # `tests/` raises inside Verifiers' scoring boundary as a `TaskError`, which scores 0.0
        # after running a full agent episode.
        # TODO: drop this class once Verifiers checks `task_dir` before the agent starts.
        tests_dir = Path(data.task_dir) / "tests"
        if data.verifier_image is None and not tests_dir.is_dir():
            raise RuntimeError(
                f"{tests_dir} is missing on host {socket.gethostname()}. Every node that runs "
                "rollout workers needs the Harbor cache at the path the controller loaded it from."
            )
        super().__init__(data, config)


class TerminalTaskset(HarborTaskset, vf.Taskset[TerminalTask, TerminalTasksetConfig]):
    """Harbor taskset whose rollout workers build `TerminalTask` (via `task_type()`).

    `load()` runs on the controller and returns plain `HarborTask`s, so only rollout workers
    run the `tests/` check.
    """

    config: TerminalTasksetConfig


__all__ = ["TerminalTask", "TerminalTaskset"]
