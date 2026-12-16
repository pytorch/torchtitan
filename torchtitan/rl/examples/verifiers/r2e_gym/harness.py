# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""In-process OpenHands CodeActAgent Verifiers harness for MLPerf R2E-Gym tasks.

Runs the 5-tool OpenHands CodeActAgent loop directly in the rollout worker process:
- model calls go straight to Verifiers' local interception server (`endpoint` + `secret`);
- bash commands and file edits execute inside the task sandbox via `runtime.run`/`read`/`write`.

Provenance: prompt templates (`prompts/*.j2`) and tool schemas (`prompts/tools.json`)
are adapted from the MLPerf Training v6.1 `qwen35_397b_grpo` reference
(`mlcommons/training` @ `e309244f7f81`, `llm_post_training/README.md`, Apache-2.0)
and its pinned upstream sources `NVIDIA-NeMo/Gym` (`610a08ab5fe9`, `0.4.0rc0`,
Apache-2.0) and `sdevare-nv/nv-OpenHands` (`0d766ad06b2b`, MIT).
"""

from __future__ import annotations

import asyncio
import base64
import copy
import functools
import json
import logging
import math
import posixpath
import shlex
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
from jinja2 import Environment, FileSystemLoader
from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from pydantic import Field
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.errors import MODEL_TRANSPORT_ERROR_EXIT_CODE, SandboxError
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses.utils.compaction import is_context_overflow
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

from torchtitan.rl.examples.verifiers.worker_setup import register_local_taskset_alias

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_DEFAULT_WORKSPACE = "/testbed"
_MAX_OUTPUT_CHARS = 30_000
_MAX_FILE_BYTES = 10 * 1024 * 1024
# Payloads up to 32 KiB (~44 KiB as base64) go inline as one shell argument, well below
# Linux's 128 KiB MAX_ARG_STRLEN even if a remote runtime re-encodes the command.
INLINE_ARGV_MAX_BYTES = 32 * 1024
# An editor call only stats, reads, or writes one file; past 60 s the runtime is stuck.
_EDITOR_SHELL_TIMEOUT_SECONDS = 60
_EXIT_MISSING = 3
_EXIT_DIR = 4
_EXIT_TOO_LARGE = 5
_EXIT_EXISTS = 6
_STAT_SIZE_EXPR = '$(stat -L -c%s -- "$1")'
_MAX_TEXT_ONLY_TURNS = 3
_SNIPPET_LINES = 4
_CWD_MARKER_PREFIX = "__OH_CWD_"
_CWD_MARKER_SUFFIX = "__"
_R2E_PATH_PREFIX = (
    "/testbed/.venv/bin:/root/.venv/bin:/root/.local/bin:/root/.cargo/bin:"
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)

_CONTINUE_MSG = (
    "Please continue working on the task on whatever approach you think is suitable.\n"
    "When you think you have solved the question, please use the finish tool and "
    "include your final answer in the message parameter of the finish tool.\n"
    "IMPORTANT: YOU SHOULD NEVER ASK FOR HUMAN HELP.\n"
)


@functools.lru_cache(maxsize=1)
def _jinja_env() -> Environment:
    return Environment(loader=FileSystemLoader(str(_PROMPTS_DIR)))


@functools.lru_cache(maxsize=1)
def _tools_template() -> list[dict[str, Any]]:
    with (_PROMPTS_DIR / "tools.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def render_openhands_system_prompt() -> str:
    """Render the MLPerf OpenHands system prompt with container security risk rules."""
    return _jinja_env().get_template("system_prompt.j2").render(cli_mode=False)


def render_openhands_user_prompt(
    problem_statement: str,
    *,
    workspace_path: str = _DEFAULT_WORKSPACE,
    base_commit: str | None = None,
    repo_language: str = "python",
) -> str:
    """Render the MLPerf OpenHands user prompt for one SWE task."""
    instance = {
        "problem_statement": problem_statement,
        "base_commit": base_commit,
        "repo_language": repo_language,
    }
    return (
        _jinja_env()
        .get_template("user_prompt.j2")
        .render(workspace_path=workspace_path, instance=instance)
    )


def build_openhands_tools(
    *,
    command_timeout: int = 60,
    workspace_path: str = _DEFAULT_WORKSPACE,
) -> list[dict[str, Any]]:
    """Build the 5 MLPerf OpenHands CodeActAgent tool schemas in reference order."""
    tools = copy.deepcopy(_tools_template())
    bash_timeout = tools[0]["function"]["parameters"]["properties"]["timeout"]
    bash_timeout["description"] = bash_timeout["description"].format(
        command_timeout=command_timeout
    )
    editor_path = tools[4]["function"]["parameters"]["properties"]["path"]
    editor_path["description"] = editor_path["description"].format(
        workspace_path=workspace_path
    )
    return tools


def _clip_output(text: str, max_chars: int = _MAX_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return (
        f"{text[:half]}\n<response clipped><NOTE>To save on context only part of this "
        f"output has been shown.</NOTE>\n{text[-half:]}"
    )


def _format_numbered_lines(content: str, start_line: int = 1) -> str:
    lines = content.splitlines()
    return "\n".join(
        f"{line_no:6d}\t{line}" for line_no, line in enumerate(lines, start=start_line)
    )


def _local_endpoint(endpoint: str, runtime: Runtime) -> str:
    """Resolve a container-facing interception URL back to host loopback.

    Verifiers passes container-routable URLs (`host.docker.internal`,
    `172.17.0.1`, or Docker's `/.vf-host/<token>` proxy path). An in-process
    harness runs on the host and connects directly to loopback.
    """
    # Verifiers 0.5.0 passes container-routable proxy URLs to Harness.launch and does
    # not yet expose the host loopback target publicly; unwrap the callback entry here.
    parsed = urlsplit(endpoint)
    if parsed.path.startswith("/.vf-host/"):
        _, _, token, *rest = parsed.path.split("/", 3)
        suffix = f"/{rest[0]}" if rest else ""
        callback = runtime.backend._proxy._callbacks[token]
        return f"{callback.scheme}://{callback.authority}{suffix}"

    if parsed.hostname in ("host.docker.internal", "172.17.0.1") and parsed.port:
        return urlunsplit(
            (parsed.scheme, f"127.0.0.1:{parsed.port}", parsed.path, "", "")
        )
    return endpoint


@dataclass
class _ToolExecutor:
    """Executes the 5 OpenHands tools against a Verifiers `Runtime`."""

    runtime: Runtime
    workspace: str = _DEFAULT_WORKSPACE
    cwd: str = _DEFAULT_WORKSPACE
    command_timeout: int = 60
    file_history: dict[str, list[str]] = field(default_factory=dict)
    task_list: list[dict[str, Any]] = field(default_factory=list)

    def _resolve_path(self, raw_path: str) -> str:
        if posixpath.isabs(raw_path):
            return posixpath.normpath(raw_path)
        return posixpath.normpath(posixpath.join(self.cwd, raw_path))

    async def _run_editor_shell(self, script: str, *args: str) -> ProgramResult:
        try:
            return await asyncio.wait_for(
                self.runtime.run(["sh", "-c", script, "_", *args], {}),
                timeout=_EDITOR_SHELL_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as error:
            raise SandboxError(
                f"editor command timed out after {_EDITOR_SHELL_TIMEOUT_SECONDS}s"
            ) from error

    async def _read_file_checked(
        self, path: str
    ) -> tuple[Literal["file", "dir", "missing"], str]:
        """Return `path`'s kind and text (or 2-level directory listing) in one shell call.

        Example:
            regular file <= 10 MiB -> ("file", "x = 1\\n")
            directory              -> ("dir", "/testbed\\n/testbed/a.py")
            missing, FIFO, device  -> ("missing", "")
            regular file > 10 MiB  -> raises SandboxError
        """
        script = (
            'if [ -d "$1" ]; then '
            'find "$1" -maxdepth 2 -not -path "*/.*" | sort; '
            f"exit {_EXIT_DIR}; "
            'elif [ ! -f "$1" ]; then '
            f"exit {_EXIT_MISSING}; "
            f'elif [ "{_STAT_SIZE_EXPR}" -gt {_MAX_FILE_BYTES} ]; then '
            f"exit {_EXIT_TOO_LARGE}; "
            'else cat -- "$1"; fi'
        )
        result = await self._run_editor_shell(script, path)

        if result.exit_code == 0:
            return "file", result.stdout
        if result.exit_code == _EXIT_MISSING:
            return "missing", ""
        if result.exit_code == _EXIT_DIR:
            return "dir", result.stdout.strip()
        if result.exit_code == _EXIT_TOO_LARGE:
            raise SandboxError(f"read {path!r}: over the {_MAX_FILE_BYTES} byte limit")
        detail = result.stderr.strip() or f"exit {result.exit_code}"
        raise SandboxError(f"read {path!r}: {detail}")

    async def _write_file(self, path: str, content: str, *, overwrite: bool) -> bool:
        """Write UTF-8 text to `path`, returning False if `overwrite=False` and it exists."""
        data = content.encode("utf-8")

        if len(data) <= INLINE_ARGV_MAX_BYTES:
            encoded = base64.b64encode(data).decode("ascii")
            guard = (
                f'if [ -e "$1" ]; then exit {_EXIT_EXISTS}; fi\n'
                if not overwrite
                else ""
            )
            script = (
                f"{guard}"
                'mkdir -p -- "$(dirname -- "$1")" '
                '&& printf %s "$2" | base64 -d > "$1"'
            )
            result = await self._run_editor_shell(script, path, encoded)
            if result.exit_code == _EXIT_EXISTS:
                return False
            if result.exit_code != 0:
                detail = result.stderr.strip() or f"exit {result.exit_code}"
                raise SandboxError(f"write {path!r}: {detail}")
            return True

        # Larger files go through runtime.write to stay below MAX_ARG_STRLEN.
        if not overwrite:
            exists = await self._run_editor_shell(
                f'if [ -e "$1" ]; then exit {_EXIT_EXISTS}; fi',
                path,
            )
            if exists.exit_code == _EXIT_EXISTS:
                return False
        await self.runtime.write(path, data)
        return True

    async def run_bash(self, args: dict[str, Any]) -> str:
        if args.get("is_input") in ("true", True):
            return (
                "No interactive process is running; each execute_bash call runs to "
                "completion. Run a fresh command instead.\n"
                f"[Current working directory: {self.cwd}]"
            )

        command = args.get("command")
        if not isinstance(command, str):
            return "ERROR: 'command' must be a string."
        if not command.strip():
            return f"No command provided. [Current working directory: {self.cwd}]"

        requested_timeout = args.get("timeout")
        timeout = self.command_timeout
        if (
            isinstance(requested_timeout, (int, float))
            and not isinstance(requested_timeout, bool)
            and math.isfinite(requested_timeout)
            and requested_timeout > 0
        ):
            timeout = max(1, min(int(requested_timeout), self.command_timeout))

        marker = f"{_CWD_MARKER_PREFIX}{uuid.uuid4().hex[:8]}{_CWD_MARKER_SUFFIX}"
        # Source the R2E-Gym virtualenv when present, preserve cwd across calls,
        # and fall back to workspace if a previous command deleted self.cwd.
        script = (
            f"export PATH={shlex.quote(_R2E_PATH_PREFIX)}:$PATH\n"
            "if [ -f /testbed/.venv/bin/activate ]; then source /testbed/.venv/bin/activate; fi\n"
            f"cd {shlex.quote(self.cwd)} 2>/dev/null "
            f"|| cd {shlex.quote(self.workspace)} || exit 1\n"
            f"{command}\n"
            "__oh_rc=$?\n"
            f'printf "\\n{marker}%s{marker}\\n" "$PWD"\n'
            "exit $__oh_rc\n"
        )
        try:
            result = await asyncio.wait_for(
                self.runtime.run(
                    [
                        "timeout",
                        "--signal=TERM",
                        "--kill-after=5",
                        str(timeout),
                        "bash",
                        "-c",
                        script,
                    ],
                    {},
                ),
                timeout=timeout + 30,
            )
        except asyncio.TimeoutError:
            return (
                f"Command timed out after {timeout} seconds.\n"
                "[The command completed with exit code -1.]\n"
                f"[Current working directory: {self.cwd}]"
            )

        combined = result.stdout
        if result.stderr and result.stderr.strip():
            stderr_clean = result.stderr.strip()
            combined = f"{combined}\n{stderr_clean}" if combined else stderr_clean

        if marker in combined:
            before, _, rest = combined.partition(marker)
            new_cwd, sep, after = rest.partition(marker)
            if sep and new_cwd.strip():
                self.cwd = new_cwd.strip()
                combined = (before + after).rstrip("\n")

        exit_code = -1 if result.exit_code == 124 else result.exit_code
        body = combined.strip()
        if result.exit_code == 124:
            suffix = f"Command timed out after {timeout} seconds."
            body = f"{body}\n{suffix}" if body else suffix
        return (
            f"{body}\n"
            f"[The command completed with exit code {exit_code}.]\n"
            f"[Current working directory: {self.cwd}]\n"
            "[Python interpreter: /testbed/.venv/bin/python]"
        )

    def run_think(self, args: dict[str, Any]) -> str:
        if "thought" not in args:
            return "ERROR: missing required parameter 'thought'."
        return "Your thought has been logged."

    def run_task_tracker(self, args: dict[str, Any]) -> str:
        command = args.get("command")
        if command == "view":
            if not self.task_list:
                return "No tasks in the task list."
            lines = [
                f"- [{item.get('status', 'todo')}] ({item.get('id', '')}) "
                f"{item.get('title', '')}"
                + (f": {item['notes']}" if item.get("notes") else "")
                for item in self.task_list
            ]
            return "Current task list:\n" + "\n".join(lines)
        if command == "plan":
            task_list = args.get("task_list")
            if not isinstance(task_list, list):
                return "ERROR: 'task_list' must be a list for command 'plan'."
            self.task_list = [item for item in task_list if isinstance(item, dict)]
            return f"Task list updated with {len(self.task_list)} item(s)."
        return f"ERROR: unsupported task_tracker command {command!r}."

    async def run_editor(self, args: dict[str, Any]) -> str:
        command = args.get("command")
        raw_path = args.get("path")
        if not isinstance(command, str) or not command:
            return (
                "ERROR: missing required parameter 'command' "
                "(must be one of view, create, str_replace, insert, undo_edit)."
            )
        if not isinstance(raw_path, str) or not raw_path.strip():
            return (
                "ERROR: missing required parameter 'path' "
                "(must be an absolute file or directory path string)."
            )
        path = self._resolve_path(raw_path)

        try:
            if command == "view":
                return await self._editor_view(path, args.get("view_range"))
            if command == "create":
                return await self._editor_create(path, args.get("file_text"))
            if command == "str_replace":
                return await self._editor_str_replace(
                    path, args.get("old_str"), args.get("new_str", "")
                )
            if command == "insert":
                return await self._editor_insert(
                    path, args.get("insert_line"), args.get("new_str")
                )
            if command == "undo_edit":
                return await self._editor_undo(path)
        except SandboxError as error:
            return f"ERROR: {error}"
        return f"ERROR: unrecognized str_replace_editor command {command!r}."

    async def _editor_view(self, path: str, view_range: Any) -> str:
        kind, text = await self._read_file_checked(path)
        if kind == "missing":
            return f"ERROR: The path {path} does not exist."
        if kind == "dir":
            if view_range is not None:
                return (
                    "ERROR: The `view_range` parameter is not allowed when `path` "
                    "points to a directory."
                )
            return (
                f"Here's the files and directories up to 2 levels deep in {path}, "
                f"excluding hidden items:\n{text}"
            )

        lines = text.splitlines()
        start_line = 1
        if view_range is not None:
            if (
                not isinstance(view_range, list)
                or len(view_range) != 2
                or not all(type(value) is int for value in view_range)
            ):
                return "ERROR: Invalid `view_range`. Expected a list of two integers."
            init_line, final_line = view_range
            if init_line < 1 or init_line > max(len(lines), 1):
                return (
                    f"ERROR: Invalid `view_range`: {view_range}. Its first element "
                    f"`{init_line}` should be within [1, {len(lines)}]."
                )
            if final_line != -1 and final_line < init_line:
                return (
                    f"ERROR: Invalid `view_range`: {view_range}. Its second element "
                    f"`{final_line}` should be >= `{init_line}` or -1."
                )
            start_line = init_line
            selected = (
                lines[init_line - 1 :]
                if final_line == -1
                else lines[init_line - 1 : final_line]
            )
            text = "\n".join(selected)
        rendered = _format_numbered_lines(text, start_line=start_line)
        return f"Here's the result of running `cat -n` on {path}:\n{rendered}"

    async def _editor_create(self, path: str, file_text: Any) -> str:
        if not isinstance(file_text, str):
            return "ERROR: Parameter `file_text` is required for command `create`."
        if not await self._write_file(path, file_text, overwrite=False):
            return (
                f"ERROR: File already exists at: {path}. Cannot overwrite files "
                "using command `create`."
            )
        return f"File created successfully at: {path}"

    async def _editor_str_replace(self, path: str, old_str: Any, new_str: Any) -> str:
        if not isinstance(old_str, str) or not old_str:
            return (
                "ERROR: Parameter `old_str` must be a non-empty string for "
                "command `str_replace`."
            )
        if new_str is None:
            new_str = ""
        if not isinstance(new_str, str):
            return "ERROR: Parameter `new_str` must be a string."

        kind, content = await self._read_file_checked(path)
        if kind != "file":
            return f"ERROR: The path {path} is not a file."

        count = content.count(old_str)
        if count == 0:
            return (
                f"ERROR: No replacement was performed, old_str did not appear "
                f"verbatim in {path}."
            )
        if count > 1:
            first_line = old_str.splitlines()[0] if old_str.splitlines() else old_str
            line_nos = [
                index + 1
                for index, line in enumerate(content.splitlines())
                if first_line in line
            ]
            return (
                f"ERROR: No replacement was performed. Multiple occurrences ({count}) "
                f"of old_str in {path} (near lines {line_nos[:10]}). Please ensure "
                "it is unique."
            )
        if old_str == new_str:
            return (
                "ERROR: No replacement was performed, old_str and new_str are "
                "identical."
            )

        new_content = content.replace(old_str, new_str, 1)
        await self._write_file(path, new_content, overwrite=True)
        self.file_history.setdefault(path, []).append(content)

        replacement_line = content.split(old_str, 1)[0].count("\n")
        start = max(0, replacement_line - _SNIPPET_LINES)
        end = replacement_line + _SNIPPET_LINES + new_str.count("\n") + 1
        snippet = "\n".join(new_content.splitlines()[start:end])
        return (
            f"The file {path} has been edited. Here's the result of running `cat -n` "
            f"on a snippet of {path}:\n"
            f"{_format_numbered_lines(snippet, start_line=start + 1)}\n"
            "Review the changes and make sure they are as expected. Edit the file "
            "again if necessary."
        )

    async def _editor_insert(self, path: str, insert_line: Any, new_str: Any) -> str:
        if type(insert_line) is not int or not isinstance(new_str, str):
            return (
                "ERROR: Parameters `insert_line` (int) and `new_str` (str) are "
                "required for command `insert`."
            )

        kind, content = await self._read_file_checked(path)
        if kind != "file":
            return f"ERROR: The path {path} is not a file."

        lines = content.splitlines()
        if insert_line < 0 or insert_line > len(lines):
            return (
                f"ERROR: Invalid `insert_line` parameter: {insert_line}. "
                f"It should be within [0, {len(lines)}]."
            )
        new_lines = new_str.split("\n")
        updated = lines[:insert_line] + new_lines + lines[insert_line:]
        new_content = "\n".join(updated) + ("\n" if content.endswith("\n") else "")
        await self._write_file(path, new_content, overwrite=True)
        self.file_history.setdefault(path, []).append(content)

        start = max(0, insert_line - _SNIPPET_LINES)
        end = insert_line + len(new_lines) + _SNIPPET_LINES
        snippet = "\n".join(updated[start:end])
        return (
            f"The file {path} has been edited. Here's the result of running `cat -n` "
            "on a snippet of the edited file:\n"
            f"{_format_numbered_lines(snippet, start_line=start + 1)}"
        )

    async def _editor_undo(self, path: str) -> str:
        history = self.file_history.get(path)
        if not history:
            return f"ERROR: No edit history found for {path}."
        previous = history.pop()
        await self._write_file(path, previous, overwrite=True)
        return (
            f"Last edit to {path} undone successfully.\n"
            f"{_format_numbered_lines(previous)}"
        )


class OpenHandsCodeActHarnessConfig(HarnessConfig):
    """Config for the in-process OpenHands CodeActAgent Verifiers harness."""

    dialect: Literal["chat_completions"] = "chat_completions"
    command_timeout: int = Field(default=60, ge=1)
    """Hard timeout (seconds) for one `execute_bash` tool call (MLPerf reference: 60)."""
    max_text_only_turns: int = Field(default=_MAX_TEXT_ONLY_TURNS, ge=1)
    """Consecutive non-tool assistant replies before ending the rollout."""
    model_call_timeout: float = Field(default=1800.0, gt=0)
    """HTTP timeout (seconds) for one model completion request to the interception server."""


class OpenHandsCodeActHarness(Harness[OpenHandsCodeActHarnessConfig]):
    """In-process OpenHands CodeActAgent implementing the 5 MLPerf SWE tools.

    Example:
        tools declared (in exact MLPerf order):
            execute_bash, think, finish, task_tracker, str_replace_editor
        loop:
            model call -> execute tool calls via `runtime` -> repeat until `finish` or stop
    """

    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = False
    SUPPORTS_RESUME = False
    NEEDS_CONTAINER = True

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ProgramResult:
        del mcp_urls
        if self.config.disabled_tools:
            raise ValueError("OpenHandsCodeActHarness does not support disabling tools")

        system_prompt, prompt = self.resolve_text_prompt(data)
        if prompt is None:
            raise ValueError("OpenHandsCodeActHarness requires a text task prompt")

        workspace_path = data.workdir or _DEFAULT_WORKSPACE
        tools = build_openhands_tools(
            command_timeout=self.config.command_timeout,
            workspace_path=workspace_path,
        )
        executor = _ToolExecutor(
            runtime=runtime,
            workspace=workspace_path,
            cwd=workspace_path,
            command_timeout=self.config.command_timeout,
        )

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        client = AsyncOpenAI(
            base_url=_local_endpoint(endpoint, runtime),
            api_key=secret,
            timeout=httpx.Timeout(self.config.model_call_timeout, connect=10.0),
            max_retries=0,
        )
        consecutive_text_turns = 0
        try:
            while True:
                if trace.stop_condition is not None:
                    return ProgramResult(exit_code=0, stdout="", stderr="")

                try:
                    completion = await client.chat.completions.create(
                        model=ctx.model,
                        messages=messages,
                        tools=tools,
                    )
                except APIStatusError as error:
                    if trace.stop_condition is not None or is_context_overflow(error):
                        return ProgramResult(exit_code=0, stdout="", stderr="")
                    return ProgramResult(
                        exit_code=MODEL_TRANSPORT_ERROR_EXIT_CODE,
                        stdout="",
                        stderr=f"model API error ({error.status_code}): {error}",
                    )
                except APIConnectionError as error:
                    if trace.stop_condition is not None:
                        return ProgramResult(exit_code=0, stdout="", stderr="")
                    return ProgramResult(
                        exit_code=MODEL_TRANSPORT_ERROR_EXIT_CODE,
                        stdout="",
                        stderr=f"model connection error: {error}",
                    )

                if not completion.choices:
                    return ProgramResult(exit_code=0, stdout="", stderr="")

                choice = completion.choices[0]
                assistant = choice.message
                messages.append(assistant.model_dump(exclude_none=True))

                if choice.finish_reason == "length":
                    return ProgramResult(exit_code=0, stdout="", stderr="")

                if not assistant.tool_calls:
                    consecutive_text_turns += 1
                    if consecutive_text_turns >= self.config.max_text_only_turns:
                        return ProgramResult(exit_code=0, stdout="", stderr="")
                    messages.append({"role": "user", "content": _CONTINUE_MSG})
                    continue

                consecutive_text_turns = 0
                finished = False
                for call in assistant.tool_calls:
                    name = call.function.name
                    try:
                        parsed_args = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError as exc:
                        output = (
                            f"ERROR: invalid JSON in tool arguments ({exc}); "
                            "resend the call with valid JSON."
                        )
                    else:
                        if not isinstance(parsed_args, dict):
                            output = (
                                "ERROR: tool arguments must be a JSON object, got "
                                f"{type(parsed_args).__name__}."
                            )
                        elif name == "finish":
                            output = "Task finished."
                            finished = True
                        elif name == "execute_bash":
                            output = await executor.run_bash(parsed_args)
                        elif name == "think":
                            output = executor.run_think(parsed_args)
                        elif name == "task_tracker":
                            output = executor.run_task_tracker(parsed_args)
                        elif name == "str_replace_editor":
                            output = await executor.run_editor(parsed_args)
                        else:
                            output = f"ERROR: unknown tool {name!r}."

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": name,
                            "content": _clip_output(output),
                        }
                    )

                if finished:
                    return ProgramResult(exit_code=0, stdout="", stderr="")
        finally:
            await client.close()


def register_harness_alias() -> str:
    """Register this module under a Verifiers harness plugin id and return it."""
    return register_local_taskset_alias(__name__)


__all__ = [
    "OpenHandsCodeActHarness",
    "OpenHandsCodeActHarnessConfig",
    "build_openhands_tools",
    "register_harness_alias",
    "render_openhands_system_prompt",
    "render_openhands_user_prompt",
]
