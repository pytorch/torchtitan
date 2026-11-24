# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How Terminal-Bench tasks are graded in the agent's box (TerminalTask)."""

import asyncio
import io
import tarfile
from types import SimpleNamespace

import pytest

from torchtitan.rl.examples.verifiers.terminal_bench.taskset import (
    TerminalTask,
    TerminalTaskset,
    TerminalTasksetConfig,
)
from verifiers.v1.errors import TaskError
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.tasksets.harbor import taskset as harbor_taskset

_CTRF = "/logs/verifier/ctrf.json"
_REWARD = "/logs/verifier/reward.txt"
_OK = ProgramResult(exit_code=0, stdout="", stderr="")
_TB_GRADER = "uvx pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py\n"


class _Box:
    """An agent's box as a dict of files. Each `bash /tests/test.sh` applies the next
    entry of `grades` (the files that grading run writes)."""

    def __init__(self, files: dict[str, bytes], grades: list[dict[str, bytes]]):
        self.files = dict(files)
        self.grades = list(grades)

    async def prepare_execution(self, routes):  # Verifiers 0.4.0
        pass

    async def set_network(self, policy):  # Verifiers 0.4.1
        pass

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data

    async def read(self, path: str, max_bytes: int | None = None) -> bytes:
        if path not in self.files:
            raise OSError(path)
        return self.files[path]

    async def run(self, argv: list[str], env: dict[str, str]) -> ProgramResult:
        if argv == ["bash", "/tests/test.sh"]:
            self.files.update(self.grades.pop(0))
            return _OK
        if argv[:2] == ["test", "-s"]:
            return ProgramResult(int(not self.files.get(argv[2])), "", "")
        if argv[:2] == ["rm", "-f"]:
            self.files.pop(argv[2], None)
            return _OK
        assert argv[:2] == ["sh", "-c"], argv
        command = argv[2]
        if command.startswith("test -e"):  # Verifiers probing for reward.json
            return ProgramResult(int(argv[4] not in self.files), "", "")
        # Verifiers' test staging
        for path in (_REWARD, "/logs/verifier/reward.json"):
            self.files.pop(path, None)
        with tarfile.open(fileobj=io.BytesIO(self.files["/tmp/tests.tgz"])) as tar:
            for member in tar.getmembers():
                file = tar.extractfile(member)  # None for a directory
                if file is not None:
                    self.files[f"/tests/{member.name}"] = file.read()
        return _OK


def _load_task(tmp_path, monkeypatch, test_sh: str = _TB_GRADER) -> TerminalTask:
    task_dir = tmp_path / "some-task"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "tests" / "test.sh").write_text(test_sh)
    (task_dir / "instruction.md").write_text("Do nothing.\n")
    (task_dir / "task.toml").write_text(
        'version = "1.0"\n[environment]\ndocker_image = "python:3.11-slim"\n'
        "[agent]\n[verifier]\n"
    )
    monkeypatch.setattr(harbor_taskset, "dataset_dir", lambda config: tmp_path)
    taskset = TerminalTaskset(TerminalTasksetConfig())
    (loaded,) = taskset.load()
    # Build the task the way the env server does: the declared task type, from the
    # task's JSON data. A task built any other way never grades in training.
    task_cls = TerminalTaskset.task_type()
    assert task_cls is TerminalTask
    data = task_cls.data_type().model_validate(loaded.data.model_dump(mode="json"))
    return task_cls(data, taskset.config.task)


def _grade(task: TerminalTask, box: _Box):
    trace = SimpleNamespace(metrics={}, info={})
    trace.record_metrics = trace.metrics.update
    return asyncio.run(task.solved(box, trace)), trace.metrics


def test_a_grader_that_never_reached_pytest_grades_again(tmp_path, monkeypatch):
    task = _load_task(tmp_path, monkeypatch)
    # A stale report must not count. First run: the tool install failed, so pytest
    # never ran and the script wrote 0. Second run: pytest ran and the task passes.
    box = _Box({_CTRF: b"{}"}, [{_REWARD: b"0"}, {_REWARD: b"1", _CTRF: b"{}"}])

    scores, metrics = _grade(task, box)

    assert scores == {"reward": 1.0}
    assert metrics == {"grader_pytest_ran": 1.0, "grader_regraded": 1.0}


@pytest.mark.parametrize(
    "grade", [{_REWARD: b"0"}, {}], ids=["writes_0", "writes_nothing"]
)
def test_a_grader_that_fails_twice_keeps_its_result(tmp_path, monkeypatch, grade):
    """Deterministic, e.g. the agent broke the box's package manager: no free pass."""
    task = _load_task(tmp_path, monkeypatch)
    box = _Box({}, [grade, grade])

    if not grade:
        with pytest.raises(TaskError, match="no reward.json"):
            _grade(task, box)
        return
    scores, metrics = _grade(task, box)
    assert scores == {"reward": 0.0}
    assert metrics == {"grader_pytest_ran": 0.0, "grader_regraded": 1.0}


def test_a_grader_without_ctrf_is_graded_once(tmp_path, monkeypatch):
    """TMax graders write no CTRF report; a 0 from them is not a missing pytest run."""
    task = _load_task(tmp_path, monkeypatch, test_sh="python3 -m pytest /tmp/t.py\n")
    box = _Box({}, [{_REWARD: b"0"}])  # a second grading would find no entry

    scores, metrics = _grade(task, box)

    assert scores == {"reward": 0.0}
    assert metrics == {}
