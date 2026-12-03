# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end RL runs on CPU that inject generator failures."""

import subprocess
import sys
from pathlib import Path

from tests.rl.integration_tests.cpu_generator_failures import cpu_run_env

_REPO = Path(__file__).resolve().parents[3]


def test_training_goes_on_through_each_injected_generator_failure(
    tmp_path: Path,
) -> None:
    """A process death, a failed pull, an engine loop crash and a frozen process each take one generator out."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torchtitan.rl.train",
            "--module",
            "tests.rl.integration_tests.cpu_generator_failures",
            "--config",
            "rl_grpo_generator_failures_cpu",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=_REPO,
        env=cpu_run_env(str(tmp_path)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout[-20000:]
    assert sorted(path.name for path in (tmp_path / "failure_injection").iterdir()) == [
        "failure_0.fired",
        "failure_1.fired",
        "failure_2.fired",
        "failure_3.fired",
        "generator_0.served",
        "generator_0_r1.served",
        "generator_1.served",
        "generator_1_r1.served",
        "generator_2.served",
        "generator_2_r1.served",
    ]
