# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""R2E-Gym SWE taskset and grader matching MLPerf Training v6.1 (`qwen35_397b_grpo`).

Reads the qualified MLPerf JSONL files (`benchmark_r2e_gym_easy_train.jsonl`,
`benchmark_r2e_gym_easy_val.jsonl`) in exact file order. Each task:

    setup     archive and remove R2E-Gym test files from the container so the agent
              cannot read them, disable git pager, and strip git remotes
    agent     edits /testbed using the OpenHands CodeActAgent 5-tool harness
    scoring   restore hidden test files to /root, wire /root/.venv symlinks, run
              `bash /root/run_tests.sh`, parse pytest summary and match expected_output_json

Provenance: pytest log parsing (`parse_log_pytest`, `decolor_dict_keys`) is adapted
from `R2E-Gym/R2E-Gym` @ `0d94c4eb` (`src/r2egym/repo_analysis/execution_log_parser.py`,
MIT).
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import Iterator
from pathlib import Path

import verifiers.v1 as vf
from pydantic import Field
from verifiers.v1.state import State

from torchtitan.rl.examples.verifiers.r2e_gym.harness import (
    INLINE_ARGV_MAX_BYTES,
    register_harness_alias,
    render_openhands_system_prompt,
    render_openhands_user_prompt,
)

# Register the OpenHands harness alias whenever a rollout worker imports this taskset plugin.
register_harness_alias()

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m|\r")
_DECOLOR_RE = re.compile(r"\u001b\[\d+m")
_ARCHIVE_BEGIN = "__R2E_ARCHIVE_BEGIN__"
_ARCHIVE_END = "__R2E_ARCHIVE_END__"
# Reserved exit code for archive-restore failures; run_tests.sh exit 97 is remapped to 1.
_EXIT_RESTORE_FAILED = 97

# Archive test scripts/dirs into stdout as base64, then remove them and all metadata files.
# Fails with exit 2 if run_tests.sh or r2e_tests is missing so broken images become ERROR_INFRA.
_HIDE_TESTS_SCRIPT = rf"""
set -e
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT
mkdir -p "$tmpdir/payload"
if [ -f /testbed/run_tests.sh ]; then
    cp -a /testbed/run_tests.sh "$tmpdir/payload/run_tests.sh"
    rm -f /testbed/run_tests.sh
elif [ -f /root/run_tests.sh ]; then
    cp -a /root/run_tests.sh "$tmpdir/payload/run_tests.sh"
    rm -f /root/run_tests.sh
fi
for d in /r2e_tests /root/r2e_tests /testbed/r2e_tests; do
    if [ -d "$d" ] && [ ! -L "$d" ] && [ ! -d "$tmpdir/payload/r2e_tests" ]; then
        cp -a "$d" "$tmpdir/payload/r2e_tests"
    fi
done
if [ ! -f "$tmpdir/payload/run_tests.sh" ] || [ ! -d "$tmpdir/payload/r2e_tests" ]; then
    echo "R2E_ERROR: missing run_tests.sh or r2e_tests in container" >&2
    exit 2
fi
rm -rf /r2e_tests /root/r2e_tests /testbed/r2e_tests
for f in syn_issue.json expected_test_output.json execution_result.json \
         parsed_commit.json modified_files.json modified_entities.json; do
    rm -rf "/testbed/$f" "/root/$f"
done
tar -czf "$tmpdir/tests.tgz" -C "$tmpdir/payload" .
printf '%s\n' '{_ARCHIVE_BEGIN}'
base64 -w 0 "$tmpdir/tests.tgz"
printf '\n%s\n' '{_ARCHIVE_END}'
"""

# OpenHands initialize_runtime: disable git pager/binary diffs and strip remotes. Non-fatal.
_GIT_INIT_SCRIPT = r"""
set +e
cd /testbed && git config --global core.pager "" && git config --global diff.binary false && \
    for r in $(git remote 2>/dev/null); do git remote remove "$r" 2>/dev/null || true; done
exit 0
"""

# Restore /root/run_tests.sh and /root/r2e_tests, wire venv symlinks as R2E-Gym LocalRuntime does.
# When $3 (inline_b64) is non-empty, decode it directly instead of reading $2 (archive path).
_RESTORE_AND_RUN_SCRIPT = rf"""
set -e
test_timeout="$1"
archive="$2"
inline_b64="${{3:-}}"
restore_failed() {{ echo "R2E_ERROR: could not restore hidden tests" >&2; exit {_EXIT_RESTORE_FAILED}; }}
rm -rf /root/run_tests.sh /root/r2e_tests /testbed/r2e_tests
if [ -n "$inline_b64" ]; then
    printf '%s' "$inline_b64" | base64 -d | tar --no-same-owner -xzf - -C /root || restore_failed
else
    tar --no-same-owner -xzf "$archive" -C /root || restore_failed
    rm -f "$archive"
fi
if [ -d /root/r2e_tests ]; then
    ln -sfn /root/r2e_tests /testbed/r2e_tests
fi
if [ -d /testbed/.venv ]; then
    ln -sfn /testbed/.venv /root/.venv
    mkdir -p /root/.local/bin
    ln -sf /testbed/.venv/bin/python /root/.local/bin/python
    ln -sf /testbed/.venv/bin/python /root/.local/bin/python3
    find /testbed/.venv/bin -maxdepth 1 -type f -executable -exec ln -sf {{}} /root/.local/bin/ \; 2>/dev/null || true
fi
find /testbed -name '*.pyc' -delete 2>/dev/null || true
find /testbed -name '__pycache__' -exec rm -rf {{}} + 2>/dev/null || true
if [ -d /root/r2e_tests ]; then
    find /root/r2e_tests -name '*.pyc' -delete 2>/dev/null || true
    find /root/r2e_tests -name '__pycache__' -exec rm -rf {{}} + 2>/dev/null || true
fi
[ -f /root/run_tests.sh ] || restore_failed
chmod +x /root/run_tests.sh
cd /testbed
set +e
PATH="/testbed/.venv/bin:/root/.venv/bin:/root/.local/bin:/root/.cargo/bin:$PATH" \
    /usr/bin/timeout --signal=TERM --kill-after=5 "$test_timeout" /bin/bash /root/run_tests.sh 2>&1
rc=$?
[ "$rc" -ne {_EXIT_RESTORE_FAILED} ] || rc=1
exit $rc
"""


def decolor_dict_keys(results: dict[str, str]) -> dict[str, str]:
    """Strip ANSI color escape codes from parsed test names."""
    return {
        _DECOLOR_RE.sub("", test_name): status for test_name, status in results.items()
    }


def parse_log_pytest(log: str | None) -> dict[str, str]:
    """Parse pytest `short test summary info` into `{test_name: status}`.

    Example:
        "=== short test summary info ===\\nPASSED r2e_tests/t.py::test_a\\nFAILED r2e_tests/t.py::test_b - err"
        -> {"test_a": "PASSED", "test_b": "FAILED"}
    """
    if log is None or "short test summary info" not in log:
        return {}
    test_status_map: dict[str, str] = {}
    summary = log.split("short test summary info")[1].strip()
    for line in summary.split("\n"):
        if "PASSED" in line:
            test_name = ".".join(line.split("::")[1:])
            test_status_map[test_name] = "PASSED"
        elif "FAILED" in line:
            test_name = ".".join(line.split("::")[1:]).split(" - ")[0]
            test_status_map[test_name] = "FAILED"
        elif "ERROR" in line:
            parts = line.split("::")[1:]
            test_name = ".".join(parts) if parts else line
            test_name = test_name.split(" - ")[0]
            test_status_map[test_name] = "ERROR"
    return test_status_map


def grade_r2e_test_output(test_output: str, expected_output_json: str) -> float:
    """Return 1.0 iff parsed pytest statuses match R2E-Gym's `expected_output_json` exactly."""
    cleaned = _ANSI_ESCAPE_RE.sub("", test_output)
    parsed = decolor_dict_keys(parse_log_pytest(cleaned))
    expected = decolor_dict_keys(json.loads(expected_output_json))
    parsed = {
        test_name.split(" - ")[0]: parsed[test_name]
        for test_name in sorted(parsed.keys())
    }
    expected = {
        test_name.split(" - ")[0]: expected[test_name]
        for test_name in sorted(expected.keys())
    }

    if len(parsed) != len(expected) or not expected:
        return 0.0
    for key, value in parsed.items():
        if not key:
            continue
        if expected.get(key) != value:
            return 0.0
    return 1.0


def _extract_archive_bytes(stdout: str) -> bytes:
    if _ARCHIVE_BEGIN not in stdout or _ARCHIVE_END not in stdout:
        raise RuntimeError(
            "R2E-Gym setup() did not emit test-archive markers; "
            f"stdout tail: {stdout[-200:]!r}"
        )
    encoded = "".join(
        stdout.split(_ARCHIVE_BEGIN, 1)[1].split(_ARCHIVE_END, 1)[0].split()
    )
    if not encoded:
        raise RuntimeError("R2E-Gym setup() produced an empty test archive.")
    return base64.b64decode(encoded)


class R2EGymTaskData(vf.TaskData):
    """Per-task payload for one R2E-Gym task (strips unused JSONL metadata)."""

    instance_id: str
    expected_output_json: str


class R2EGymTaskConfig(vf.TaskConfig):
    """Per-task grading parameters."""

    test_timeout: int = Field(default=60, ge=1)
    """Timeout (seconds) for `bash /root/run_tests.sh` (MLPerf reference: 60)."""


class R2EGymTask(vf.Task[R2EGymTaskData, State, R2EGymTaskConfig]):
    """One MLPerf R2E-Gym SWE task."""

    NEEDS_CONTAINER = True

    def __init__(
        self, data: R2EGymTaskData, config: R2EGymTaskConfig | None = None
    ) -> None:
        super().__init__(data, config)
        # Keyed by trace.id because Verifiers shares one Task instance across a group's N rollouts.
        # TODO(https://github.com/felipemello1/verifiers/issues/7): drop the
        # entry of a rollout that fails or skips scoring once Verifiers has a
        # per-trace Task cleanup hook; in 0.5.0 only `resolved` pops it, so
        # those entries stay.
        self._hidden_tests_by_trace: dict[str, bytes] = {}

    @property
    def key(self) -> str:
        return self.data.instance_id

    async def setup(
        self,
        trace: vf.Trace,
        runtime: vf.Runtime,
    ) -> None:
        # Archive and remove R2E-Gym test files in host memory, then initialize git config.
        archived = await runtime.run(
            ["bash", "-c", _HIDE_TESTS_SCRIPT + _GIT_INIT_SCRIPT], {}
        )
        if archived.exit_code != 0:
            raise RuntimeError(
                f"{self.data.instance_id}: failed to hide R2E-Gym tests: "
                f"{(archived.stderr or archived.stdout)[-500:]}"
            )
        self._hidden_tests_by_trace[trace.id] = _extract_archive_bytes(archived.stdout)

    @vf.reward
    async def resolved(self, runtime: vf.Runtime, trace: vf.Trace) -> float:
        """Restore hidden tests, run `run_tests.sh`, and grade against `expected_output_json`."""
        hidden_tgz = self._hidden_tests_by_trace.pop(trace.id, None)
        if not hidden_tgz:
            raise RuntimeError(
                f"{self.data.instance_id}: missing hidden tests archive for trace "
                f"{trace.id}; setup() did not store it."
            )

        if len(hidden_tgz) <= INLINE_ARGV_MAX_BYTES:
            archive_path = ""
            inline_b64 = base64.b64encode(hidden_tgz).decode("ascii")
        else:
            archive_path = f"/tmp/.r2e_tests_{trace.id}.tgz"
            inline_b64 = ""
            await runtime.write(archive_path, hidden_tgz)

        test_timeout = self.config.test_timeout
        try:
            result = await asyncio.wait_for(
                runtime.run(
                    [
                        "bash",
                        "-c",
                        _RESTORE_AND_RUN_SCRIPT,
                        "_",
                        str(test_timeout),
                        archive_path,
                        inline_b64,
                    ],
                    {},
                ),
                timeout=test_timeout + 60,
            )
        except asyncio.TimeoutError:
            trace.record_metric("test_timeout", 1.0)
            return 0.0

        if result.exit_code == _EXIT_RESTORE_FAILED and "R2E_ERROR:" in result.stderr:
            raise RuntimeError(
                f"{self.data.instance_id}: failed to restore hidden tests: "
                f"{(result.stderr or result.stdout)[-500:]}"
            )

        combined = result.stdout
        if result.stderr:
            combined = f"{combined}\n{result.stderr}" if combined else result.stderr

        score = grade_r2e_test_output(combined, self.data.expected_output_json)
        trace.record_metric("test_timeout", float(result.exit_code == 124))
        return score


class R2EGymTasksetConfig(vf.TasksetConfig):
    """Config for one split of the MLPerf R2E-Gym JSONL dataset."""

    jsonl_path: str
    """Path to `benchmark_r2e_gym_easy_{train,val}.jsonl`."""

    task: R2EGymTaskConfig = Field(default_factory=R2EGymTaskConfig)
    """Per-task grading config (forwarded by VerifiersRolloutWorker)."""

    resources: vf.TaskResources = Field(
        default_factory=lambda: vf.TaskResources(cpu=4, memory=7, disk=10)
    )
    """Per-sandbox resource request."""


class R2EGymTaskset(vf.Taskset[R2EGymTask, R2EGymTasksetConfig]):
    """Loads MLPerf R2E-Gym tasks verbatim from the qualified JSONL file."""

    config: R2EGymTasksetConfig

    def load(self) -> Iterator[R2EGymTask]:
        path = Path(self.config.jsonl_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"R2E-Gym JSONL not found: {path}. "
                "Stage benchmark_r2e_gym_easy_{train,val}.jsonl first."
            )

        system_prompt = render_openhands_system_prompt()
        task_config = self.config.task

        with path.open(encoding="utf-8") as handle:
            for raw_line in handle:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                row = json.loads(raw_line)
                metadata = row["responses_create_params"]["metadata"]
                inst = json.loads(metadata["instance_dict"])
                instance_id = inst["instance_id"]

                prompt = render_openhands_user_prompt(
                    inst["problem_statement"],
                    workspace_path="/testbed",
                    base_commit=inst.get("base_commit"),
                    repo_language="python",
                )
                data = R2EGymTaskData(
                    id=instance_id,
                    name=instance_id,
                    instance_id=instance_id,
                    expected_output_json=inst["expected_output_json"],
                    image=inst["docker_image"],
                    workdir="/testbed",
                    system_prompt=system_prompt,
                    prompt=prompt,
                    resources=self.config.resources,
                )
                yield R2EGymTask(data=data, config=task_config)


__all__ = [
    "R2EGymTask",
    "R2EGymTaskConfig",
    "R2EGymTaskData",
    "R2EGymTaskset",
    "R2EGymTasksetConfig",
    "decolor_dict_keys",
    "grade_r2e_test_output",
    "parse_log_pytest",
]
