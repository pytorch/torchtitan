# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU checks for the SWE-rebench V2.1 Verifiers taskset."""

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("verifiers")
pytest.importorskip("harbor")

import verifiers.v1 as vf

from torchtitan.rl.examples.verifiers.swe_rebench.taskset import (
    BASE_COMMIT_KEY,
    is_validation_project,
    REPORT_PATH,
    SWERebenchV21Taskset,
    SWERebenchV21TasksetConfig,
    TEST_LOG_PATH,
)
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.state import state_cls
from verifiers.v1.trace import Trace, TraceTask


def _write_task(
    root: Path,
    name: str,
    *,
    repo: str = "owner/app",
    language: str = "python",
    quality_flags: tuple[str, ...] = (),
) -> None:
    """One task directory laid out like V2.1's Harbor export (file contents are stand-ins)."""
    task_dir = root / name
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "solution").mkdir()
    flags = ", ".join(f'"{flag}"' for flag in quality_flags)
    (task_dir / "task.toml").write_text(
        f'[task]\nname = "org/{name}"\n\n'
        f'[metadata]\nrepo = "{repo}"\nlanguage = "{language}"\nquality_flags = [{flags}]\n\n'
        '[environment]\nworkdir = "/app"\ndocker_image = "docker.io/swerebenchv2/app:1@sha256:0123"\n'
    )
    (task_dir / "instruction.md").write_text(f"Fix {name}.")
    for file_name in ("test.sh", "test.patch", "config.json", "grade.py"):
        (task_dir / "tests" / file_name).write_text(file_name)


def _names(root: Path, **options) -> set[str]:
    config = SWERebenchV21TasksetConfig(dataset_dir=root, **options)
    return {task.data.name for task in SWERebenchV21Taskset(config)}


def test_the_split_keys_on_the_project_name_alone(tmp_path) -> None:
    # 40 projects in two languages, each also listed under a former owner.
    for index in range(40):
        _write_task(tmp_path, f"py-{index}", repo=f"owner/repo-{index}")
        _write_task(tmp_path, f"old-{index}", repo=f"old-owner/Repo-{index}")
        _write_task(tmp_path, f"go-{index}", repo=f"owner/repo-{index}", language="go")
    _write_task(tmp_path, "weak", quality_flags=("weak_f2p",))

    training = _names(tmp_path, partition="train")
    validation = _names(tmp_path, partition="validation")

    def projects(names: set[str]) -> set[str]:
        return {name.rsplit("-", 1)[1] for name in names}

    assert training and validation
    assert projects(training).isdisjoint(projects(validation))
    assert "org/weak" not in training | validation
    # A language filter keeps each project on its side.
    python_validation = _names(tmp_path, partition="validation", languages=["python"])
    assert python_validation == {name for name in validation if "/go-" not in name}

    # A named task that the filters drop is an error, not a quiet skip.
    training_task = sorted(training)[0].split("/")[1]
    with pytest.raises(ValueError, match=training_task):
        _names(tmp_path, partition="validation", tasks=[training_task])


class _ScriptedSandbox:
    """A sandbox with a dict as its filesystem. `bash /tests/test.sh` writes the test log if
    `tests_ran` (the test patch applied), then `report` if it is not None."""

    def __init__(
        self,
        report: dict | None,
        *,
        tests_ran: bool,
        files: dict[str, bytes] | None = None,
    ) -> None:
        self.report = report
        self.tests_ran = tests_ran
        self.files = dict(files or {})
        self.commands: list[list[str]] = []
        self.env: dict[str, str] = {}

    async def run(self, argv: list[str], env: dict[str, str]) -> ProgramResult:
        self.commands.append(argv)
        if argv[:2] == ["rm", "-rf"]:
            self.files = {
                path: data
                for path, data in self.files.items()
                if not any(path.startswith(f"{root}/") for root in argv[2:])
            }
        elif argv == ["bash", "/tests/test.sh"]:
            self.files["/logs/verifier/reward.txt"] = b"0"
            if self.tests_ran:
                self.files[TEST_LOG_PATH] = b"1 passed"
            if self.report is not None:
                self.files[REPORT_PATH] = json.dumps(self.report).encode()
        elif argv[0] == "test":
            # `test -f <path>`, and Harbor's `test -e` of reward.json.
            return ProgramResult(
                exit_code=0 if argv[-1] in self.files else 1, stdout="", stderr=""
            )
        elif argv[0] == "sh":
            return ProgramResult(
                exit_code=0 if argv[-1] in self.files else 1, stdout="", stderr=""
            )
        return ProgramResult(exit_code=0, stdout="", stderr="")

    async def read(self, path: str, max_bytes: int) -> bytes:
        return self.files[path]

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data

    async def set_network(self, policy) -> None:
        pass


_PARTIAL_FIX = {
    "resolved": False,
    "fail_to_pass": {"test_fix": True},
    "pass_to_pass": {"test_old_a": True, "test_old_b": False},
}


def _task_and_trace(tmp_path: Path) -> tuple[vf.Task, Trace]:
    """One loaded stand-in task, and a trace whose agent started from commit `start-commit`."""
    _write_task(tmp_path, "t-1", repo="owner/app")
    # Staging copies subdirectories of `tests/` too, e.g. a `__pycache__` from a local grader run.
    (tmp_path / "t-1" / "tests" / "helpers").mkdir()
    (tmp_path / "t-1" / "tests" / "helpers" / "data.txt").write_text("data")
    partition = "validation" if is_validation_project("owner/app") else "train"
    config = SWERebenchV21TasksetConfig(dataset_dir=tmp_path, partition=partition)
    (task,) = list(SWERebenchV21Taskset(config))
    trace = Trace(
        task=TraceTask.from_task(task),
        state=state_cls(type(task))(),
        agent=vf.AgentInfo(config=vf.AgentConfig(), name="test", trainable=False),
    )
    trace.info[BASE_COMMIT_KEY] = "start-commit"
    return task, trace


@pytest.mark.parametrize(
    "report, tests_ran, planted, reward, metrics",
    [
        # The fix passes, but breaks one of the two tests that passed before.
        (
            _PARTIAL_FIX,
            True,
            False,
            0.75,
            {
                "graded": 1.0,
                "resolved": 0.0,
                "fail_to_pass_fraction": 1.0,
                "pass_to_pass_fraction": 0.5,
            },
        ),
        # The test patch didn't apply, and the agent left a "resolved" report: staging deletes it.
        (None, False, True, 0.0, {"graded": 0.0, "resolved": 0.0}),
    ],
)
def test_grading_resets_git_then_scores_the_report(
    tmp_path, report, tests_ran, planted, reward, metrics
) -> None:
    task, trace = _task_and_trace(tmp_path)
    planted_report = {
        REPORT_PATH: json.dumps({**_PARTIAL_FIX, "resolved": True}).encode()
    }
    sandbox = _ScriptedSandbox(
        report, tests_ran=tests_ran, files=planted_report if planted else None
    )

    asyncio.run(task.score(trace, sandbox))

    assert trace.reward == reward
    assert trace.metrics == metrics
    assert sandbox.files["/tests/helpers/data.txt"] == b"data"
    # The test files come from the start commit: git is reset after staging, before test.sh.
    commands = [" ".join(argv) for argv in sandbox.commands]
    reset = commands.index("git reset -q start-commit")
    assert (
        commands.index("rm -rf /tests /logs/verifier")
        < reset
        < commands.index("bash /tests/test.sh")
    )


def test_grading_fails_when_the_tests_ran_but_wrote_no_report(tmp_path) -> None:
    # E.g. `grade.py` crashed, or the image has no Python >= 3.8.
    task, trace = _task_and_trace(tmp_path)

    with pytest.raises(vf.TaskError, match="grading wrote no"):
        asyncio.run(task.score(trace, _ScriptedSandbox(None, tests_ran=True)))
