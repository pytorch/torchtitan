# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SWE-rebench V2.1 tasks: Verifiers' Harbor task, plus partial credit and a project split.

V2.1 is a Harbor dataset with one directory per GitHub issue:

    task directory                                  used for
    task.toml       image, workdir, language,       the sandbox; `load` filters on the
                    repo, quality flags               language, flags and project
    instruction.md  the issue                       the prompt
    tests/          test.sh, test.patch,            grading: copied to /tests after the agent
                    config.json, grade.py             stops, then `bash /tests/test.sh`
    solution/       solve.sh, gold.patch            `validate` only (the gold check)

Each rollout worker imports this module through its taskset alias
(`register_local_taskset_alias`).
"""

import hashlib
import json
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from verifiers.v1.tasksets.harbor import HarborConfig, HarborTask
from verifiers.v1.tasksets.harbor.taskset import dataset_dir, parse_task

# TODO: move to v1.1.0 (revision 4), which adds 7,935 Python tasks from the first SWE-rebench.
#   Gold-check the new tasks first (`vf-validate --only-gold`, see the README).
DATASET = (
    "ibragim-badertdinov/swe-rebench-v2.1-rl"
    "@sha256:0dcba0d99e8c2bc7f1a8aefdd2e3cf8f5aae2387659d6390a06446ed5f3612b3"
)
"""The SWE-rebench V2.1 RL Harbor dataset, pinned to revision 3: 13,337 tasks in 20 languages."""

SYSTEM_PROMPT = """\
Fix the issue in the repository checked out in your working directory.
Do not look for the issue's real fix: not in the upstream repository, its forks, pull requests,
commits or release notes, and not in other branches, tags or remotes of this repository.
"""
"""The PR this task came from is public, so the prompt asks the agent not to look it up. It is
only a request: the sandbox may still reach the internet."""

ANSWER_KEY_DIR = "/swebench_matterhorn"
"""Some task images ship the task's reference solution here; setup deletes it."""

BASE_COMMIT_KEY = "swe_rebench_base_commit"
"""`trace.info` key of the commit the agent started from. V2.1 tasks don't record it."""

REPORT_PATH = "/logs/verifier/report.json"
"""Where V2.1's `tests/test.sh` writes its grader's report: one pass/fail per expected test."""

TEST_LOG_PATH = "/logs/verifier/test_output.log"
"""Where V2.1's `tests/test.sh` writes the test command's output, once the test patch applies."""

MAX_REPORT_BYTES = 64 * 1024 * 1024
"""Size limit of the report read from the sandbox. V2.1's longest list of expected tests is
19 MB."""

_VALIDATION_PROJECT_FRACTION = 0.1
"""Share of the projects held out for `partition="validation"`."""

_EXCLUDED_QUALITY_FLAGS = frozenset({"weak_f2p"})
"""Tasks with any of these V2.1 `quality_flags` are skipped. `weak_f2p`: the FAIL_TO_PASS tests
barely check the fix."""


class SWERebenchV21TasksetConfig(HarborConfig):
    """Config for one partition of SWE-rebench V2.1."""

    dataset: str = DATASET
    """Harbor Hub id of the task directories, downloaded into `~/.cache/harbor` on first use."""

    dataset_dir: Path | None = None
    """A local copy of the task directories; when set, `dataset` is not downloaded. Each rollout
    worker reads a task's `tests/` from here, so workers on other hosts need the same path."""

    partition: Literal["train", "validation"] = "train"
    """Which side of the project split to load (`is_validation_project`)."""

    languages: list[str] | None = None
    """Keep only tasks in these languages (task.toml's `language`, e.g. "python", "go", "ts").
    None keeps all 20."""

    resources: vf.TaskResources | None = None
    """CPU cores and GB of memory and disk per sandbox, the same for every task. None keeps
    task.toml's request: 6 CPUs, 24 GB of memory and 32 GB of disk on every V2.1 task."""


class SWERebenchV21Task(HarborTask):
    """Verifiers' Harbor task, with V2.1's partial-credit reward.

        setup     delete the reference solution some images ship; record the repository's commit
        agent     edits the repository in the sandbox
        scoring   copy the task's `tests/` to an empty /tests, point git back at the recorded
                  commit, run V2.1's own `test.sh` (Harbor), read its report

    `test.sh` restores the test files, applies the held-out test patch, runs the test command
    and grades its log with the task's `grade.py`: the same script `harbor run` grades with.
    """

    @property
    def key(self) -> str:
        # The V2.1 task name, e.g. ibragim-badertdinov/aio-libs__aiohttp-7889, on traces and in
        # rollout logs. The default is a hash of the task data, which changes with `resources`.
        return str(self.data.name)

    async def setup(
        self,
        runtime: vf.Runtime,
        deployment: vf.Deployment | None = None,
        *,
        trace: vf.Trace,
    ) -> None:
        await super().setup(runtime, deployment)

        removed = await runtime.run(
            [
                "sh",
                "-c",
                f"if [ -e {ANSWER_KEY_DIR} ]; then rm -rf {ANSWER_KEY_DIR} && echo removed; fi",
            ],
            {},
        )
        if removed.exit_code != 0:
            raise RuntimeError(
                f"{self.data.name}: cannot remove {ANSWER_KEY_DIR}: "
                f"{(removed.stderr or removed.stdout)[-500:]}"
            )
        trace.record_metrics({"answer_key_present": float("removed" in removed.stdout)})

        base_commit = await vf.resolve_head(runtime)
        if not base_commit:
            raise RuntimeError(
                f"{self.data.name}: no git commit in {self.data.workdir}"
            )

        # Kept on the host, where the agent can't change it.
        trace.info[BASE_COMMIT_KEY] = base_commit

    # TODO(https://github.com/PrimeIntellect-ai/verifiers/pull/3373): delete this override once
    #   Verifiers extracts its archive of `tests/` with `tar --no-same-owner`, as it does for
    #   `environment/`. The archive keeps the host's file owners, so extracting it fails in a
    #   rootless container that doesn't map them ("Cannot change ownership"). `run_verifier`
    #   must then delete REPORT_PATH itself.
    async def stage_tests(self, runtime: vf.Runtime, wipe: bool = False) -> None:
        """Copy the task's `tests/` to an empty /tests, and delete /logs/verifier.

        `test.sh` stops before grading when the test patch doesn't apply. A report already in
        /logs/verifier, e.g. one the agent wrote, would then be read as this rollout's grade.
        `wipe` is ignored: /logs/verifier is always deleted.
        """
        cleared = await runtime.run(["rm", "-rf", "/tests", "/logs/verifier"], {})
        if cleared.exit_code != 0:
            raise RuntimeError(
                f"{self.data.name}: cannot clear /tests and /logs/verifier: "
                f"{(cleared.stderr or cleared.stdout)[-500:]}"
            )

        tests_dir = Path(self.data.task_dir) / "tests"
        for path in sorted(tests_dir.rglob("*")):
            if path.is_file():
                await runtime.write(
                    f"/tests/{path.relative_to(tests_dir)}", path.read_bytes()
                )

    async def run_verifier(
        self, runtime: vf.Runtime, trace: vf.Trace
    ) -> dict[str, float]:
        """Run V2.1's `tests/test.sh` and turn its report into a partial-credit reward.

            reward = f2p * (0.5 + 0.5 * p2p)
            f2p, p2p: share of the FAIL_TO_PASS, PASS_TO_PASS tests that pass

            f2p   p2p   reward
            1.0   1.0   1.0     resolved, as V2.1 defines it
            1.0   0.5   0.75    fixed, but half of the tests that passed before now fail
            0.5   1.0   0.5     half fixed
            0.0   any   0.0     nothing fixed
            no report   0.0     the test patch didn't apply, so `test.sh` ran no test
            no report   raises  the tests ran, but grading failed: no Python >= 3.8, or
                                `grade.py` crashed

        A task without PASS_TO_PASS tests has p2p = 1.0. The trace also gets `resolved`, both
        shares and `graded` (whether there is a report) as metrics.
        """
        # `test.sh` restores the test files from git's index, which follows the agent's `git add`
        # and commits. Point git back at the commit the agent started from, so the test files
        # come from that commit. The agent's other edits stay in the working tree.
        base_commit = trace.info[BASE_COMMIT_KEY]
        reset = await runtime.run(["git", "reset", "-q", base_commit], {})
        if reset.exit_code != 0:
            raise RuntimeError(
                f"{self.data.name}: cannot reset git to {base_commit}: "
                f"{(reset.stderr or reset.stdout)[-500:]}"
            )

        # Harbor's 0/1 reward is the report's `resolved`. The call raises if `test.sh` never ran.
        await super().run_verifier(runtime, trace)

        if (await runtime.run(["test", "-f", REPORT_PATH], {})).exit_code != 0:
            # A test log without a report: the test patch applied and the tests ran.
            # TODO: an agent can cause this by deleting Python. Today the errored rollout still
            #   trains, with reward 0.0. If error rollouts stop training (pytorch/torchtitan#5986),
            #   return 0.0 here in a rollout and raise only in `validate`, or the agent dodges a
            #   low reward.
            if (await runtime.run(["test", "-f", TEST_LOG_PATH], {})).exit_code == 0:
                harbor = trace.info["scoring_diagnostics"]["harbor"]
                raise RuntimeError(
                    f"{self.data.name}: the tests ran, but grading wrote no {REPORT_PATH}. "
                    f"test.sh stdout: {harbor['stdout'][-300:]!r} "
                    f"stderr: {harbor['stderr'][-300:]!r}"
                )

            trace.record_metrics({"graded": 0.0, "resolved": 0.0})
            return {self.config.reward_key: 0.0}

        report = json.loads(await runtime.read(REPORT_PATH, max_bytes=MAX_REPORT_BYTES))
        # One entry per expected test: whether it passed.
        fail_to_pass: dict[str, bool] = report["fail_to_pass"]
        pass_to_pass: dict[str, bool] = report["pass_to_pass"]
        fail_to_pass_fraction = (
            sum(fail_to_pass.values()) / len(fail_to_pass) if fail_to_pass else 0.0
        )
        pass_to_pass_fraction = (
            sum(pass_to_pass.values()) / len(pass_to_pass) if pass_to_pass else 1.0
        )

        trace.record_metrics(
            {
                "graded": 1.0,
                "resolved": float(report["resolved"]),
                "fail_to_pass_fraction": fail_to_pass_fraction,
                "pass_to_pass_fraction": pass_to_pass_fraction,
            }
        )
        return {
            self.config.reward_key: fail_to_pass_fraction
            * (0.5 + 0.5 * pass_to_pass_fraction)
        }

    async def validate(self, runtime: vf.Runtime, *, trace: vf.Trace) -> bool:
        """Gold check for `vf-validate --only-gold`: apply V2.1's own solution, then grade it."""
        for path in sorted((Path(self.data.task_dir) / "solution").iterdir()):
            await runtime.write(f"/solution/{path.name}", path.read_bytes())

        applied = await runtime.run(["bash", "/solution/solve.sh"], {})
        if applied.exit_code != 0:
            raise RuntimeError(
                f"{self.data.name}: solution/solve.sh failed (exit {applied.exit_code}): "
                f"{(applied.stderr or applied.stdout)[-500:]}"
            )

        await self.stage_tests(runtime)
        await self.run_verifier(runtime, trace)
        return trace.metrics["resolved"] == 1.0


class SWERebenchV21Taskset(vf.Taskset[SWERebenchV21Task, SWERebenchV21TasksetConfig]):
    """One partition of SWE-rebench V2.1, as Harbor tasks."""

    def load(self) -> Iterator[SWERebenchV21Task]:
        config = self.config
        root = config.dataset_dir or dataset_dir(config)
        toml_paths = sorted(root.rglob("task.toml"))
        if not toml_paths:
            raise ValueError(f"no SWE-rebench V2.1 tasks found in {root}")

        loaded_names: set[str] = set()
        for toml_path in toml_paths:
            task_dir = toml_path.parent
            if config.tasks is not None and task_dir.name not in config.tasks:
                continue

            # Filter on task.toml alone: `parse_task` takes about 3 ms a task, 40 s for all 13,337.
            metadata = tomllib.loads(toml_path.read_text())["metadata"]
            if (
                config.languages is not None
                and metadata["language"] not in config.languages
            ):
                continue

            if _EXCLUDED_QUALITY_FLAGS & set(metadata["quality_flags"]):
                continue

            in_validation = is_validation_project(metadata["repo"])
            if in_validation != (config.partition == "validation"):
                continue

            # `Taskset.__iter__` sets each task's `idx`.
            data = parse_task(task_dir, 0, config)
            update: dict = {"system_prompt": SYSTEM_PROMPT}
            if config.resources is not None:
                update["resources"] = config.resources
            loaded_names.add(task_dir.name)
            yield SWERebenchV21Task(data.model_copy(update=update), config.task)

        # A gold check of named tasks must not skip one quietly, e.g. one of the other partition.
        if config.tasks is not None and (
            not_loaded := sorted(set(config.tasks) - loaded_names)
        ):
            raise ValueError(
                f"tasks not loaded: {not_loaded}. They are not in {root}, or "
                f"partition={config.partition!r}, languages={config.languages} or their "
                f"quality flags exclude them."
            )


def is_validation_project(repo: str) -> bool:
    """Whether `repo`'s project is held out for validation: about 1 project in 10.

    Only the project's name decides, so no project changes side when the dataset is filtered:

        "pypa/pipx", "pipxproject/pipx"   same side: V2.1 lists a renamed project under both owners
        "mvdan/sh", "amoffat/sh"          same side too: unrelated projects that share a name
        `languages=["python"]`            the Python projects stay on their side
    """
    project = repo.split("/", 1)[1].lower()
    digest = hashlib.sha256(project.encode()).digest()
    return int.from_bytes(digest[:8], "big") < _VALIDATION_PROJECT_FRACTION * 2**64


# Verifiers loads the one Taskset subclass this module exports.
__all__ = ["SWERebenchV21Taskset"]
