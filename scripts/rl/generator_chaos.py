#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run a generator fault tolerance recipe once per seed with random generator failures, a local chaos test.
Example, from the checkout root: python -m scripts.rl.generator_chaos --seeds 0 1 2 --output-dir /tmp/chaos"""

import argparse
import dataclasses
import logging
import os
import random
import subprocess
import sys

from tests.rl.integration_tests.cpu_generator_failures import (
    cpu_run_env,
    rl_grpo_generator_failures_cpu,
)

from torchtitan.rl.actors.monarch.provisioning import (
    compute_generator_world_size,
    generator_role_names,
)
from torchtitan.rl.controller.controller import Controller
from torchtitan_recipes.tests.rl.generator_fault_tolerance import GeneratorFailure

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[GENERATOR_CHAOS]"
# About 8x a CPU seed.
_SEED_TIMEOUT_S = 1200


def rl_generator_chaos_config() -> Controller.Config:
    """The CPU failure test's recipe with the random generator failures of the runner's seed."""
    config = rl_grpo_generator_failures_cpu()
    scheduler_config = config.generator_scheduler
    assert scheduler_config.min_healthy_generators is not None
    per_generator_world_size = compute_generator_world_size(
        config.generator.parallelism
    )
    # A seed always gives the same failures: one on each generator the run can lose, at a random rank, point, and kind.
    rng = random.Random(int(os.environ["TORCHTITAN_RL_CHAOS_SEED"]))
    failures = tuple(
        GeneratorFailure(
            generator_name=generator_name,
            rank=rng.randrange(per_generator_world_size),
            at=rng.choice(("step", "load")),
            after_loads=rng.randint(1, 3),
            action=rng.choice(("sigkill", "sigstop", "raise")),
        )
        for generator_name in rng.sample(
            generator_role_names(config.num_generators),
            config.num_generators - scheduler_config.min_healthy_generators,
        )
    )
    logger.info(f"Random generator failures: {failures}")
    config.generator.engine = dataclasses.replace(
        config.generator.engine, failures=failures
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a generator fault tolerance recipe once per seed with random generator failures.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        required=True,
        help="One run per seed. A seed always gives the same failures.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Each run writes to <output-dir>/seed_<seed>.",
    )
    args = parser.parse_args()

    output_dirs = {
        seed: os.path.join(args.output_dir, f"seed_{seed}") for seed in args.seeds
    }
    failed_seeds = []
    for seed, output_dir in output_dirs.items():
        env = cpu_run_env(output_dir)
        env["TORCHTITAN_RL_CHAOS_SEED"] = str(seed)
        cmd = [
            sys.executable,
            "-m",
            "torchtitan.rl.train",
            "--module",
            "scripts.rl.generator_chaos",
            "--config",
            "rl_generator_chaos_config",
            "--output-dir",
            output_dir,
        ]
        print(f"{_LOG_PREFIX} Seed {seed}: running {' '.join(cmd)}", flush=True)
        try:
            returncode = subprocess.run(
                cmd, env=env, timeout=_SEED_TIMEOUT_S
            ).returncode
        except subprocess.TimeoutExpired:
            print(
                f"{_LOG_PREFIX} Seed {seed}: timed out after {_SEED_TIMEOUT_S}s",
                flush=True,
            )
            failed_seeds.append(seed)
            continue
        print(f"{_LOG_PREFIX} Seed {seed}: exit code {returncode}", flush=True)
        if returncode != 0:
            failed_seeds.append(seed)

    if failed_seeds:
        print(f"{_LOG_PREFIX} Failed seeds: {failed_seeds}")
        sys.exit(1)
    print(f"{_LOG_PREFIX} All {len(output_dirs)} seeds passed")


if __name__ == "__main__":
    main()
