# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verifiers' Harbor taskset, declared locally so the env-server worker imports us.

The env-server worker is a spawned process, and it only imports the module behind a
locally registered taskset alias (see ``_local_taskset_module`` in
``torchtitan/rl/examples/verifiers/rollouter.py``). Importing this module registers
the harness alias in that process too, which Verifiers needs to resolve the harness
id.

One thing is overridden: grading (``TerminalTask``). Terminal-Bench graders install
their test tools while grading and write reward 0 when that fails: the 0 a wrong
answer gets. Their pytest writes ``ctrf.json`` only when it runs, so a grading that
leaves no ``ctrf.json`` is graded once more.
"""

from pathlib import Path

import verifiers.v1 as vf
from verifiers.v1.errors import TaskError
from verifiers.v1.runtimes import Runtime
from verifiers.v1.tasksets.harbor import (
    HarborConfig,
    HarborEnv,
    HarborTask,
    HarborTaskset,
)
from verifiers.v1.trace import Trace

from torchtitan.rl.examples.verifiers.terminal_bench.harness import (
    register_harness_alias,
)

register_harness_alias()

_CTRF_REPORT = "/logs/verifier/ctrf.json"


class TerminalTask(HarborTask):
    """A Harbor task graded once more when its grader never reached pytest."""

    async def stage_tests(self, runtime: Runtime, wipe: bool = False) -> None:
        await super().stage_tests(runtime, wipe=wipe)
        # A report left by an earlier grading must not count as this one's.
        result = await runtime.run(["rm", "-f", _CTRF_REPORT], {})
        if result.exit_code:
            raise TaskError(f"removing {_CTRF_REPORT} failed: {result.stderr[-500:]}")

    async def run_verifier(
        self, runtime: Runtime, trace: Trace
    ) -> float | dict[str, float]:
        """Grade; if a CTRF grader's pytest never ran, stage and grade once more.

        A grader that fails the same way twice keeps its result: the agent may have
        broken the box (e.g. its package manager), which is the policy's failure.
        """
        # Every Terminal-Bench 2.1 grader writes a CTRF report; TMax graders don't. A
        # task graded with its verifier image's own /tests may have no local test.sh.
        test_sh = Path(self.data.task_dir) / "tests" / "test.sh"
        if self.data.verifier_image is not None or "--ctrf" not in test_sh.read_text():
            return await super().run_verifier(runtime, trace)
        error: TaskError | None = None
        for attempt in range(2):
            try:
                scores, error = await super().run_verifier(runtime, trace), None
            except TaskError as exc:  # no reward file
                scores, error = {}, exc
            pytest_ran = (
                await runtime.run(["test", "-s", _CTRF_REPORT], {})
            ).exit_code == 0
            if pytest_ran or attempt == 1:
                break
            await self.stage_tests(runtime)
        trace.record_metrics(
            {"grader_pytest_ran": float(pytest_ran), "grader_regraded": float(attempt)}
        )
        if error is not None:
            raise error
        return scores


class TerminalTasksetConfig(HarborConfig):
    """Harbor taskset config; a local class so its module is the worker's entry."""


class TerminalTaskset(HarborTaskset, vf.Taskset[TerminalTask, TerminalTasksetConfig]):
    """Verifiers' Harbor taskset, with tasks graded by ``TerminalTask``.

    The env server builds each task it runs as the task type declared above
    (``task_type()``); ``load()`` still yields plain ``HarborTask``s on the controller.
    """

    config: TerminalTasksetConfig


# Verifiers discovers the Harbor environment from this taskset plugin.
__all__ = ["TerminalTaskset", "HarborEnv"]
