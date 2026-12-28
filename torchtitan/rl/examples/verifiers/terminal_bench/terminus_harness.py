# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["harbor=={version}"]
# ///

"""Run Harbor's Terminus-2 agent in the rollout's sandbox.

Copied from Verifiers 0.3.1's Terminus-2 program (MIT License):
https://github.com/PrimeIntellect-ai/verifiers/blob/v0.3.1/verifiers/v1/harnesses/terminus_2/program.py
It adds the ``enable_summarize`` and ``interleaved_thinking`` options of
https://github.com/PrimeIntellect-ai/verifiers/pull/2458, reads all its inputs
from the file the harness writes, decodes command output that isn't
UTF-8 instead of raising, and nests the agent's shell so that an ``exit`` behaves
as it does under ``harbor run``.

``TerminalBenchTerminusHarness`` in ``harness.py`` fills in the Harbor version
above and runs this file as a uv script, so it is never imported by TorchTitan.
Python stays below 3.15 because uv otherwise picks the newest interpreter, and
Harbor's litellm dependency pulls fastuuid, which has no 3.15 wheel and fails to
build from source there (its PyO3 supports up to 3.14).
"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

from harbor.agents.terminus_2 import Terminus2
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.trial.paths import EnvironmentPaths


class LocalEnvironment:
    default_user = None
    session_id = "verifiers"

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        _ = user
        result = await asyncio.to_thread(
            subprocess.run,
            command,
            shell=True,
            cwd=cwd,
            env={**os.environ, **(env or {})},
            capture_output=True,
            # `tmux capture-pane` can pass invalid UTF-8 through; decode as Harbor's environments do.
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        return ExecResult(
            stdout=result.stdout,
            stderr=result.stderr,
            return_code=result.returncode,
        )


async def main() -> None:
    inputs_path = Path(sys.argv[1])
    inputs = json.loads(inputs_path.read_text())
    # Deleted before the agent's shell starts: the file holds the API key.
    inputs_path.unlink()
    system_prompt = inputs["system_prompt"]
    logs_dir = Path(os.environ["TMUX_TMPDIR"])
    logs_dir.mkdir(mode=0o700, exist_ok=True)
    EnvironmentPaths.agent_dir = PurePosixPath(logs_dir)

    agent = Terminus2(
        logs_dir=logs_dir,
        model_name=inputs["model"],
        api_base=inputs["base_url"],
        llm_kwargs={"custom_llm_provider": "openai", "api_key": inputs["api_key"]},
        record_terminal_session=False,
        enable_summarize=inputs["enable_summarize"],
        interleaved_thinking=inputs["interleaved_thinking"],
    )
    if system_prompt:
        call = agent._llm.call

        async def call_with_system_prompt(*args, message_history, **kwargs):
            return await call(
                *args,
                message_history=[
                    {"role": "system", "content": system_prompt},
                    *message_history,
                ],
                **kwargs,
            )

        agent._llm.call = call_with_system_prompt
    environment = LocalEnvironment()
    await agent.setup(environment)
    # Start a nested bash shell, as `harbor run`'s terminal recording does, so an agent's `exit`
    # closes only this shell. Closing the tmux session would make Terminus-2 exit 1 and end the rollout.
    await agent._session.send_keys(keys=["bash", "Enter"], min_timeout_sec=1.0)
    await agent._session.send_keys(keys=["clear", "Enter"])
    await agent.run(inputs["task"], environment, AgentContext())


if __name__ == "__main__":
    asyncio.run(main())
