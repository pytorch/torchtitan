# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end RL runs on CPU that inject generator failures."""

import subprocess
import sys
from pathlib import Path

import pytest

from tests.rl.integration_tests.cpu_generator_failures import cpu_run_env

_REPO = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "config",
    ["rl_grpo_generator_failures_cpu", "rl_grpo_random_generator_failures_cpu"],
)
def test_training_goes_on_through_each_injected_generator_failure(
    config: str, tmp_path: Path
) -> None:
    """Each injected failure fires and training finishes: the fixed schedule's process death, failed pull, engine loop
    crash, and frozen process, or the seed's random failures."""
    log = tmp_path / "run.log"
    with log.open("w") as out:
        try:
            returncode = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torchtitan.rl.train",
                    "--module",
                    "tests.rl.integration_tests.cpu_generator_failures",
                    "--config",
                    config,
                    "--output-dir",
                    str(tmp_path),
                ],
                cwd=_REPO,
                env=cpu_run_env(str(tmp_path)),
                stdout=out,
                stderr=subprocess.STDOUT,
                # About 6x a local run, so a hang fails with its log here instead of at the job's 60min timeout.
                timeout=900,
            ).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    assert returncode == 0, log.read_text()[-20000:]
