# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys

import pytest

from scripts.rl import generator_chaos

from tests.rl.integration_tests.cpu_generator_failures import (
    rl_grpo_generator_failures_cpu,
)


def test_a_seed_that_times_out_fails_the_sweep_and_the_next_seed_still_runs(
    tmp_path, monkeypatch, capsys
):
    """Each seed's run gets random failures, seed 0's times out, seed 1 still runs, and the sweep fails."""
    seeds = []
    fixed_failures = rl_grpo_generator_failures_cpu().generator.engine.failures

    def run(cmd, *, env, timeout):
        seeds.append(env["TORCHTITAN_RL_CHAOS_SEED"])
        # The config the seed's run builds: random failures on the 4 generators the run can lose.
        monkeypatch.setenv("TORCHTITAN_RL_CHAOS_SEED", env["TORCHTITAN_RL_CHAOS_SEED"])
        failures = generator_chaos.rl_generator_chaos_config().generator.engine.failures
        assert failures != fixed_failures
        assert len({failure.generator_name for failure in failures}) == 4
        if env["TORCHTITAN_RL_CHAOS_SEED"] == "0":
            raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(generator_chaos.subprocess, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["generator_chaos", "--seeds", "0", "1", "--output-dir", str(tmp_path)],
    )

    with pytest.raises(SystemExit) as excinfo:
        generator_chaos.main()

    assert excinfo.value.code == 1
    assert seeds == ["0", "1"]
    output = capsys.readouterr().out
    assert "Seed 0: timed out after 1200s" in output
    assert "Failed seeds: [0]" in output
