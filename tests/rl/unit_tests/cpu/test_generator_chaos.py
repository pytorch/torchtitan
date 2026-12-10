# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys

import pytest

from scripts.rl import generator_chaos


def test_a_seed_that_times_out_fails_the_sweep_and_the_next_seed_still_runs(
    tmp_path, monkeypatch, capsys
):
    """Seed 0's run never ends, so it times out, seed 1 still runs and the sweep fails."""
    seeds = []

    def run(cmd, *, env, timeout):
        seeds.append(env["TORCHTITAN_RL_CHAOS_SEED"])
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
