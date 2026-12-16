# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU unit tests for the MLPerf v6.1 R2E-Gym + OpenHands Verifiers integration."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("verifiers")

import verifiers.v1 as vf
from aiohttp import web

from torchtitan.rl.examples.verifiers.r2e_gym.harness import (
    _EXIT_DIR,
    _EXIT_EXISTS,
    _EXIT_MISSING,
    _EXIT_TOO_LARGE,
    _local_endpoint,
    _MAX_FILE_BYTES,
    _ToolExecutor,
    _tools_template,
    INLINE_ARGV_MAX_BYTES,
    OpenHandsCodeActHarness,
    OpenHandsCodeActHarnessConfig,
)
from torchtitan.rl.examples.verifiers.r2e_gym.taskset import (
    _ARCHIVE_BEGIN,
    _ARCHIVE_END,
    _EXIT_RESTORE_FAILED,
    grade_r2e_test_output,
    parse_log_pytest,
    R2EGymTask,
    R2EGymTaskData,
    R2EGymTaskset,
    R2EGymTasksetConfig,
)
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.client import EvalClientConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.runtimes.egress import EgressProxy


class _FakeRuntime:
    """Minimal async Runtime stand-in backed by an in-memory file dict."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files: dict[str, bytes] = dict(files or {})
        self.commands: list[list[str]] = []
        self.cwd = "/testbed"
        self.backend: Any = None

    async def read(self, path: str, max_bytes: int | None = None) -> bytes:
        data = self.files[path]
        if max_bytes is not None and len(data) > max_bytes:
            raise SandboxError(f"read {path!r}: over the {max_bytes} byte limit")
        return data

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data

    async def run(self, command: list[str], env: dict[str, str]) -> ProgramResult:
        del env
        self.commands.append(command)
        if command[:2] == ["sh", "-c"] and len(command) >= 5:
            script = command[2]
            target = command[4]
            if "base64 -d" in script and len(command) >= 6:
                if f"exit {_EXIT_EXISTS}" in script and target in self.files:
                    return ProgramResult(exit_code=_EXIT_EXISTS, stdout="", stderr="")
                self.files[target] = base64.b64decode(command[5])
                return ProgramResult(exit_code=0, stdout="", stderr="")
            if f"exit {_EXIT_EXISTS}" in script:
                return ProgramResult(
                    exit_code=_EXIT_EXISTS if target in self.files else 0,
                    stdout="",
                    stderr="",
                )
            if "cat --" in script:
                is_dir = target == "/testbed" or any(
                    file_path.startswith(target.rstrip("/") + "/")
                    for file_path in self.files
                )
                if f"exit {_EXIT_DIR}" in script and is_dir:
                    listing = "\n".join(sorted(self.files)) + "\n"
                    return ProgramResult(exit_code=_EXIT_DIR, stdout=listing, stderr="")
                if target not in self.files:
                    return ProgramResult(exit_code=_EXIT_MISSING, stdout="", stderr="")
                data = self.files[target]
                if len(data) > _MAX_FILE_BYTES:
                    return ProgramResult(
                        exit_code=_EXIT_TOO_LARGE, stdout="", stderr=""
                    )
                return ProgramResult(
                    exit_code=0,
                    stdout=data.decode("utf-8", errors="replace"),
                    stderr="",
                )

        if command and command[0] == "timeout":
            script = command[-1]
            if "cd /testbed/sub" in script:
                self.cwd = "/testbed/sub"
            marker_line = [line for line in script.splitlines() if "__OH_CWD_" in line][
                0
            ]
            marker = marker_line.split('printf "\\n', 1)[1].split("%s", 1)[0]
            return ProgramResult(
                exit_code=0,
                stdout=f"ok\n{marker}{self.cwd}{marker}\n",
                stderr="",
            )
        return ProgramResult(exit_code=0, stdout="", stderr="")


def test_parse_log_pytest_and_grade_with_ansi_colors() -> None:
    log = (
        "=========================== short test summary info ============================\n"
        "\x1b[32mPASSED\x1b[0m r2e_tests/test_a.py::test_one\n"
        "FAILED r2e_tests/test_b.py::test_two - AssertionError: boom\n"
    )
    parsed = parse_log_pytest(log)
    assert parsed == {"test_one": "PASSED", "test_two": "FAILED"}

    expected = json.dumps({"\x1b[32mtest_one\x1b[0m": "PASSED", "test_two": "PASSED"})
    assert grade_r2e_test_output(log, expected) == 0.0

    passing_log = log.replace("FAILED", "PASSED")
    assert grade_r2e_test_output(passing_log, expected) == 1.0


def test_taskset_loads_mlperf_jsonl(tmp_path: Path) -> None:
    jsonl = tmp_path / "r2e_sample.jsonl"
    rows = []
    for index in range(3):
        inst = {
            "instance_id": f"repo_task_{index}",
            "repo": "numpy",
            "repo_name": "numpy/numpy",
            "base_commit": f"deadbeef{index}",
            "docker_image": f"namanjain12/repo_final:tag_{index}",
            "problem_statement": f"Fix issue #{index}",
            "expected_output_json": json.dumps({"test_1": "PASSED"}),
            "unused_large_blob": "x" * 1000,
        }
        rows.append(
            {
                "responses_create_params": {
                    "metadata": {"instance_dict": json.dumps(inst)}
                }
            }
        )
    jsonl.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    taskset = R2EGymTaskset(R2EGymTasksetConfig(jsonl_path=str(jsonl)))
    tasks = list(taskset.load())
    assert len(tasks) == 3
    assert tasks[1].key == "repo_task_1"
    assert tasks[1].data.image == "namanjain12/repo_final:tag_1"
    assert "Fix issue #1" in (tasks[1].data.prompt or "")


def test_task_setup_hides_and_resolved_grades_and_fails_on_missing_tests() -> None:
    task = R2EGymTask(
        data=R2EGymTaskData(
            id="task_1",
            name="task_1",
            instance_id="task_1",
            expected_output_json=json.dumps({"test_1": "PASSED"}),
            image="test:latest",
            workdir="/testbed",
            prompt="Fix it",
        )
    )

    class _GradingRuntime(_FakeRuntime):
        def __init__(
            self,
            hide_exit: int = 0,
            archive_bytes: bytes = b"fake-tarball",
            restore_exit: int = 0,
        ) -> None:
            super().__init__()
            self.hide_exit = hide_exit
            self.archive_bytes = archive_bytes
            self.restore_exit = restore_exit

        async def run(self, command: list[str], env: dict[str, str]) -> ProgramResult:
            self.commands.append(command)
            script = command[2] if len(command) >= 3 else ""
            if _ARCHIVE_BEGIN in script:
                if self.hide_exit != 0:
                    return ProgramResult(
                        exit_code=self.hide_exit,
                        stdout="",
                        stderr="R2E_ERROR: missing run_tests.sh",
                    )
                payload = base64.b64encode(self.archive_bytes).decode("ascii")
                return ProgramResult(
                    exit_code=0,
                    stdout=f"{_ARCHIVE_BEGIN}\n{payload}\n{_ARCHIVE_END}\n",
                    stderr="",
                )
            if "/root/run_tests.sh" in script:
                if self.restore_exit != 0:
                    return ProgramResult(
                        exit_code=self.restore_exit,
                        stdout="",
                        stderr="R2E_ERROR: could not restore hidden tests",
                    )
                archive_path = command[5] if len(command) >= 6 else ""
                inline_b64 = command[6] if len(command) >= 7 else ""
                if len(self.archive_bytes) <= INLINE_ARGV_MAX_BYTES:
                    assert archive_path == ""
                    assert base64.b64decode(inline_b64) == self.archive_bytes
                    assert not self.files
                else:
                    assert archive_path.startswith("/tmp/.r2e_tests_")
                    assert inline_b64 == ""
                    assert self.files[archive_path] == self.archive_bytes
                return ProgramResult(
                    exit_code=0,
                    stdout=(
                        "=== short test summary info ===\n"
                        "PASSED r2e_tests/test_x.py::test_1\n"
                    ),
                    stderr="",
                )
            return await super().run(command, env)

    class _FakeTrace:
        def __init__(self, trace_id: str) -> None:
            self.id = trace_id
            self.metrics: dict[str, float] = {}

        def record_metric(self, key: str, value: float) -> None:
            self.metrics[key] = value

    async def _exercise() -> None:
        trace = _FakeTrace("trace-1")
        runtime = _GradingRuntime()
        await task.setup(trace, runtime)
        assert len(runtime.commands) == 1
        assert "trace-1" in task._hidden_tests_by_trace
        score = await task.resolved(runtime, trace)
        assert score == 1.0
        assert len(runtime.commands) == 2
        assert "trace-1" not in task._hidden_tests_by_trace

        # Archives exceeding INLINE_ARGV_MAX_BYTES fall back to runtime.write.
        large_trace = _FakeTrace("trace-large")
        large_runtime = _GradingRuntime(
            archive_bytes=b"x" * (INLINE_ARGV_MAX_BYTES + 1)
        )
        await task.setup(large_trace, large_runtime)
        assert await task.resolved(large_runtime, large_trace) == 1.0

        # Restore failure exit code raises instead of scoring 0.0.
        corrupt_trace = _FakeTrace("trace-corrupt")
        corrupt_runtime = _GradingRuntime(restore_exit=_EXIT_RESTORE_FAILED)
        await task.setup(corrupt_trace, corrupt_runtime)
        with pytest.raises(RuntimeError, match="failed to restore hidden tests"):
            await task.resolved(corrupt_runtime, corrupt_trace)

        broken_trace = _FakeTrace("trace-broken")
        with pytest.raises(RuntimeError, match="failed to hide R2E-Gym tests"):
            await task.setup(broken_trace, _GradingRuntime(hide_exit=2))

        with pytest.raises(RuntimeError, match="missing hidden tests archive"):
            await task.resolved(runtime, broken_trace)

    asyncio.run(_exercise())


def test_tool_executor_editor_and_bash_edge_cases() -> None:
    runtime = _FakeRuntime(
        {
            "/testbed/a.py": b"def f(x):\n    return x + 1\n",
            "/testbed/huge.bin": b"a" * (11 * 1024 * 1024),
        }
    )
    executor = _ToolExecutor(runtime=runtime, workspace="/testbed", cwd="/testbed")

    async def _exercise() -> None:
        # str_replace rejects empty old_str instead of raising IndexError.
        empty_err = await executor.run_editor(
            {
                "command": "str_replace",
                "path": "/testbed/a.py",
                "old_str": "",
                "new_str": "x",
            }
        )
        assert empty_err.startswith("ERROR:")

        # create does not push onto undo history; undo_edit reports no history.
        created = await executor.run_editor(
            {
                "command": "create",
                "path": "/testbed/new.py",
                "file_text": "line1\n",
            }
        )
        assert "created successfully" in created
        no_undo = await executor.run_editor(
            {"command": "undo_edit", "path": "/testbed/new.py"}
        )
        assert no_undo.startswith("ERROR: No edit history")

        # insert rejects bool insert_line and preserves blank lines.
        bool_err = await executor.run_editor(
            {
                "command": "insert",
                "path": "/testbed/new.py",
                "insert_line": True,
                "new_str": "bad",
            }
        )
        assert bool_err.startswith("ERROR:")

        inserted = await executor.run_editor(
            {
                "command": "insert",
                "path": "/testbed/new.py",
                "insert_line": 1,
                "new_str": "a\n\nb",
            }
        )
        assert "has been edited" in inserted
        assert runtime.files["/testbed/new.py"] == b"line1\na\n\nb\n"

        # Undo restores pre-insert content cleanly.
        undone = await executor.run_editor(
            {"command": "undo_edit", "path": "/testbed/new.py"}
        )
        assert "undone successfully" in undone
        assert runtime.files["/testbed/new.py"] == b"line1\n"

        # Files exceeding 10 MiB return a tool error instead of raising SandboxError.
        huge_err = await executor.run_editor(
            {"command": "view", "path": "/testbed/huge.bin"}
        )
        assert huge_err.startswith("ERROR: read ")

        # execute_bash rejects is_input="true", tolerates non-finite timeout,
        # and falls back to workspace if cwd was deleted.
        interactive = await executor.run_bash({"command": "C-c", "is_input": "true"})
        assert "No interactive process" in interactive

        non_finite = await executor.run_bash(
            {"command": "echo hi", "timeout": float("inf")}
        )
        assert "exit code 0" in non_finite
        assert "2>/dev/null || cd /testbed" in runtime.commands[-1][-1]

    asyncio.run(_exercise())


def test_tool_executor_editor_call_counts_on_real_shell(tmp_path: Path) -> None:
    """Exercise the real POSIX sh scripts for call counts, symlinks, FIFOs, and mode parity."""

    class _LocalShellRuntime:
        def __init__(self) -> None:
            self.run_calls = 0
            self.write_calls = 0

        async def run(self, command: list[str], env: dict[str, str]) -> ProgramResult:
            self.run_calls += 1
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, **env},
            )
            stdout, stderr = await process.communicate()
            return ProgramResult(
                exit_code=process.returncode or 0,
                stdout=stdout.decode("utf-8", errors="replace"),
                stderr=stderr.decode("utf-8", errors="replace"),
            )

        async def write(self, path: str, data: bytes) -> None:
            self.write_calls += 1
            # Write in place like Verifiers' Docker and subprocess backends, preserving mode.
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    runtime = _LocalShellRuntime()
    executor = _ToolExecutor(
        runtime=runtime,
        workspace=str(tmp_path),
        cwd=str(tmp_path),
    )

    async def _exercise() -> None:
        # 1. create into a new nested directory takes 1 shell call and refuses overwrite.
        nested = tmp_path / "sub" / "hello.py"
        before = runtime.run_calls
        reply = await executor.run_editor(
            {"command": "create", "path": str(nested), "file_text": "x = 1\n"}
        )
        assert "created successfully" in reply
        assert runtime.run_calls - before == 1
        assert runtime.write_calls == 0
        assert nested.read_text() == "x = 1\n"

        duplicate_reply = await executor.run_editor(
            {"command": "create", "path": str(nested), "file_text": "x = 2\n"}
        )
        assert "File already exists" in duplicate_reply

        # 2. view file and view dir each take 1 shell call.
        before = runtime.run_calls
        viewed = await executor.run_editor({"command": "view", "path": str(nested)})
        assert "x = 1" in viewed
        assert runtime.run_calls - before == 1

        before = runtime.run_calls
        listed = await executor.run_editor({"command": "view", "path": str(tmp_path)})
        assert "hello.py" in listed
        assert runtime.run_calls - before == 1

        # 3. Non-regular paths (/dev/null, FIFO) do not hang cat.
        fifo = tmp_path / "pipe.fifo"
        os.mkfifo(fifo)
        fifo_reply = await executor.run_editor({"command": "view", "path": str(fifo)})
        assert "does not exist" in fifo_reply
        devnull_reply = await executor.run_editor(
            {"command": "view", "path": "/dev/null"}
        )
        assert "does not exist" in devnull_reply

        # 4. Symlink to an 11 MiB sparse file trips stat -L -c%s without streaming cat.
        big_target = tmp_path / "big.bin"
        with open(big_target, "wb") as handle:
            handle.truncate(11 * 1024 * 1024)
        big_link = tmp_path / "big_link.bin"
        os.symlink(big_target, big_link)
        big_reply = await executor.run_editor(
            {"command": "view", "path": str(big_link)}
        )
        assert "over the 10485760 byte limit" in big_reply

        # 5. Small (<= 32 KiB) and large (> 32 KiB) edits preserve content and 0o755 mode.
        small_script = tmp_path / "run_small.sh"
        small_script.write_bytes(b"#!/bin/sh\r\necho old")
        os.chmod(small_script, 0o755)
        before = runtime.run_calls
        small_edit = await executor.run_editor(
            {
                "command": "str_replace",
                "path": str(small_script),
                "old_str": "old",
                "new_str": "new",
            }
        )
        assert "has been edited" in small_edit
        assert runtime.run_calls - before == 2
        assert runtime.write_calls == 0
        assert small_script.read_bytes() == b"#!/bin/sh\r\necho new"
        assert stat.S_IMODE(small_script.stat().st_mode) == 0o755

        big_script = tmp_path / "run_big.sh"
        big_body = "#!/bin/sh\necho old\n" + ("# padding line\n" * 3000)
        assert len(big_body.encode("utf-8")) > INLINE_ARGV_MAX_BYTES
        big_script.write_text(big_body)
        os.chmod(big_script, 0o755)
        before = runtime.run_calls
        big_edit = await executor.run_editor(
            {
                "command": "str_replace",
                "path": str(big_script),
                "old_str": "old",
                "new_str": "new",
            }
        )
        assert "has been edited" in big_edit
        assert runtime.run_calls - before == 1
        assert runtime.write_calls == 1
        assert big_script.read_text() == big_body.replace("old", "new", 1)

        # 6. create over 32 KiB writes via runtime.write and still refuses overwrite.
        big_new = tmp_path / "big_new.py"
        assert "created successfully" in await executor.run_editor(
            {"command": "create", "path": str(big_new), "file_text": big_body}
        )
        assert big_new.read_text() == big_body
        assert runtime.write_calls == 2
        assert "File already exists" in await executor.run_editor(
            {"command": "create", "path": str(big_new), "file_text": big_body}
        )

    asyncio.run(_exercise())


def test_local_endpoint_rewrites_real_egress_proxy_and_host_aliases() -> None:
    proxy = EgressProxy(policy=None)
    runtime = _FakeRuntime()
    runtime.backend = SimpleNamespace(_proxy=proxy)

    # Real Verifiers EgressProxy stores _Callback objects in _callbacks.
    linux_url = proxy.callback_url("http://127.0.0.1:45678/v1", "172.17.0.1")
    assert _local_endpoint(linux_url, runtime) == "http://127.0.0.1:45678/v1"

    macos_url = proxy.callback_url("http://127.0.0.1:45679/v1", "vf.host.internal")
    assert _local_endpoint(macos_url, runtime) == "http://127.0.0.1:45679/v1"

    assert (
        _local_endpoint("http://" "host.docker.internal:8123/v1", runtime)
        == "http://127.0.0.1:8123/v1"
    )


def test_openhands_harness_runs_all_five_tools_in_process() -> None:
    async def _scenario() -> None:
        turns_seen: list[list[dict[str, Any]]] = []
        scripted_responses: list[dict[str, Any]] = [
            # Turn 1: plain text -> harness injects OpenHands continuation prompt.
            {"role": "assistant", "content": "Let me inspect the repo."},
            # Turn 2: think + task_tracker + str_replace_editor + execute_bash.
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "think",
                            "arguments": json.dumps({"thought": "plan fix"}),
                        },
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "task_tracker",
                            "arguments": json.dumps(
                                {
                                    "command": "plan",
                                    "task_list": [
                                        {
                                            "id": "1",
                                            "title": "fix",
                                            "status": "in_progress",
                                        }
                                    ],
                                }
                            ),
                        },
                    },
                    {
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "str_replace_editor",
                            "arguments": json.dumps(
                                {
                                    "command": "str_replace",
                                    "path": "/testbed/foo.py",
                                    "old_str": "x = 1",
                                    "new_str": "x = 2",
                                    "security_risk": "MEDIUM",
                                }
                            ),
                        },
                    },
                    {
                        "id": "c4",
                        "type": "function",
                        "function": {
                            "name": "execute_bash",
                            "arguments": json.dumps(
                                {
                                    "command": "cd /testbed/sub && echo hi",
                                    "security_risk": "LOW",
                                }
                            ),
                        },
                    },
                ],
            },
            # Turn 3: undo_edit + finish.
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c5",
                        "type": "function",
                        "function": {
                            "name": "str_replace_editor",
                            "arguments": json.dumps(
                                {
                                    "command": "undo_edit",
                                    "path": "/testbed/foo.py",
                                    "security_risk": "LOW",
                                }
                            ),
                        },
                    },
                    {
                        "id": "c6",
                        "type": "function",
                        "function": {
                            "name": "finish",
                            "arguments": json.dumps({"message": "done"}),
                        },
                    },
                ],
            },
        ]

        async def _handle_chat(request: web.Request) -> web.Response:
            body = await request.json()
            turns_seen.append(body["messages"])
            turn_index = len(turns_seen) - 1
            msg = scripted_responses[turn_index]
            return web.json_response(
                {
                    "id": f"cmpl-{turn_index}",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": (
                                "tool_calls" if "tool_calls" in msg else "stop"
                            ),
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", _handle_chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        try:
            runtime = _FakeRuntime({"/testbed/foo.py": b"x = 1\n"})
            harness = OpenHandsCodeActHarness(
                OpenHandsCodeActHarnessConfig(id="openhands", command_timeout=60)
            )
            data = R2EGymTaskData(
                instance_id="demo",
                expected_output_json="{}",
                workdir="/testbed",
                system_prompt="SYS",
                prompt="USR",
            )
            ctx = ModelContext(client=EvalClientConfig(), model="test-model")
            trace = SimpleNamespace(stop_condition=None)
            result = await harness.launch(
                ctx,
                trace,
                runtime,
                "http://" + f"127.0.0.1:{port}/v1",
                "secret",
                {},
                data,
            )
            assert result.exit_code == 0
            assert len(turns_seen) == 3
            assert "finish tool" in turns_seen[1][-1]["content"]
            tool_msgs = [msg for msg in turns_seen[2] if msg["role"] == "tool"]
            assert [msg["tool_call_id"] for msg in tool_msgs] == [
                "c1",
                "c2",
                "c3",
                "c4",
            ]
            assert tool_msgs[0]["content"] == "Your thought has been logged."
            assert "Task list updated" in tool_msgs[1]["content"]
            assert "has been edited" in tool_msgs[2]["content"]
            assert (
                "[Current working directory: /testbed/sub]" in tool_msgs[3]["content"]
            )
            assert runtime.files["/testbed/foo.py"] == b"x = 1\n"
        finally:
            await runner.cleanup()

    asyncio.run(_scenario())


def test_harness_stops_immediately_on_finish_reason_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[dict[str, Any]]] = []

    class _FakeMessage:
        def __init__(self) -> None:
            self.tool_calls = None

        def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
            del exclude_none
            return {"role": "assistant", "content": "partial..."}

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(list(kwargs["messages"]))
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(finish_reason="length", message=_FakeMessage())
                ]
            )

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.chat = SimpleNamespace(completions=_FakeCompletions())

        async def close(self) -> None:
            return None

    monkeypatch.setattr(
        "torchtitan.rl.examples.verifiers.r2e_gym.harness.AsyncOpenAI",
        _FakeClient,
    )
    harness = OpenHandsCodeActHarness(OpenHandsCodeActHarnessConfig(id="test"))
    trace = SimpleNamespace(stop_condition=None)
    data = vf.TaskData(id="t1", name="t1", prompt="Fix bug", workdir="/testbed")
    result = asyncio.run(
        harness.launch(
            ctx=ModelContext(model="m", client=None),
            trace=trace,
            runtime=_FakeRuntime(),
            endpoint="http://127.0.0.1:8000/v1",
            secret="k",
            mcp_urls={},
            data=data,
        )
    )
    assert result.exit_code == 0
    assert len(calls) == 1


def test_security_risk_is_optional_and_ignored() -> None:
    """MLPerf v6.1 :685 requires security_risk to be optional and ignored if omitted."""
    params = {
        tool["function"]["name"]: tool["function"]["parameters"]
        for tool in _tools_template()
    }
    assert params["execute_bash"]["required"] == ["command"]
    assert params["str_replace_editor"]["required"] == ["command", "path"]
    for name in ("execute_bash", "str_replace_editor"):
        assert "security_risk" in params[name]["properties"]

    async def run_calls() -> None:
        executor = _ToolExecutor(
            runtime=_FakeRuntime({"/testbed/foo.py": b"x = 1\n"}),
            workspace="/testbed",
            cwd="/testbed",
        )
        view = {"command": "view", "path": "/testbed/foo.py"}
        out_omitted = await executor.run_editor(view)
        assert "x = 1" in out_omitted
        assert out_omitted == await executor.run_editor(
            {**view, "security_risk": "LOW"}
        )
        bash = {"command": "echo hi"}
        assert await executor.run_bash(bash) == await executor.run_bash(
            {**bash, "security_risk": "LOW"}
        )

    asyncio.run(run_calls())
