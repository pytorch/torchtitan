# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verifiers' Harbor taskset, declared locally so each rollout worker imports us.

A rollout worker is a spawned process, and it only imports the module behind
a locally registered taskset alias (see
``_local_taskset_module`` in ``torchtitan/rl/examples/verifiers/rollouter.py``).
Importing this module registers the harness alias in that process too, which
Verifiers needs to resolve the harness id.
"""

from collections.abc import Iterator

import verifiers.v1 as vf
from verifiers.v1.tasksets.harbor import HarborConfig, HarborTask, HarborTaskset

from torchtitan.rl.examples.verifiers.terminal_bench.harness import (
    register_harness_alias,
)

register_harness_alias()


class TerminalTasksetConfig(HarborConfig):
    """Harbor taskset config; a local class so its module is the worker's entry."""


class TerminalTaskset(HarborTaskset, vf.Taskset[HarborTask, TerminalTasksetConfig]):
    """Verifiers' Harbor taskset, with Harbor's default limit for a grader that declares none.

    Example, with ignore_timeouts=False:
        [verifier] timeout_sec = 900 in task.toml   -> graded for at most 900 s
        no [verifier] timeout_sec                   -> 600 s (Verifiers' own taskset: no limit)
    """

    config: TerminalTasksetConfig

    # TODO: delete this once Verifiers applies Harbor's 600 s default itself. Today a task without
    # `[verifier] timeout_sec` gets no limit:
    # https://github.com/PrimeIntellect-ai/verifiers/blob/v0.5.0/verifiers/v1/tasksets/harbor/taskset.py#L871-L883
    def load(self) -> Iterator[HarborTask]:
        # Harbor is an optional Verifiers extra: import it only when tasks load.
        from harbor.models.task.config import VerifierConfig

        default_scoring = (
            VerifierConfig.model_fields["timeout_sec"].default
            * self.config.timeout_multiplier
        )
        for task in super().load():
            timeout = task.data.timeout
            if not self.config.ignore_timeouts and timeout.scoring is None:
                timeout = timeout.model_copy(update={"scoring": default_scoring})
            yield HarborTask(
                task.data.model_copy(update={"timeout": timeout}), self.config.task
            )


__all__ = ["TerminalTaskset"]
