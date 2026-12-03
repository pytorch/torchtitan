#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Run a generator fault tolerance recipe once per seed, each with a random schedule of generator failures,
as a local chaos test of generator fault tolerance. A run fails if a failure never fires, if fewer generators
than its minimum stay healthy, or if a failed generator never serves turns again while it has restarts left.

Example usages, from the checkout root:

1. Three seeds of the CPU recipe, which needs no GPU:
   python -m scripts.rl.generator_chaos --seeds 0 1 2 --output-dir /tmp/generator_chaos

2. One seed of the 8-GPU recipe:
   python -m scripts.rl.generator_chaos --seeds 0 --output-dir /tmp/generator_chaos --gpu
"""

import argparse
import dataclasses
import importlib
import logging
import os
import random
import subprocess
import sys

from tests.rl.integration_tests.cpu_generator_failures import cpu_run_env

from torchtitan.rl.actors.monarch.provisioning import generator_role_names
from torchtitan.rl.controller.controller import Controller
from torchtitan_recipes.tests.rl.generator_fault_tolerance import GeneratorFailure

logger = logging.getLogger(__name__)

LOG_PREFIX = "[GENERATOR_CHAOS]"

_CPU_RECIPE = (
    "tests.rl.integration_tests.cpu_generator_failures",
    "rl_grpo_generator_failures_cpu",
)
_GPU_RECIPE = (
    "torchtitan_recipes.tests.rl.generator_fault_tolerance",
    "rl_grpo_generator_fault_tolerance",
)


def random_generator_failures(
    seed: int,
    *,
    num_generators: int,
    ranks_per_generator: int,
    max_restarts_per_generator: int,
) -> tuple[GeneratorFailure, ...]:
    """A random failure for each restart of each generator, in an order the seed fixes. Each failure after the
    first waits for the previous one's restart to serve turns, so one generator is down at a time."""
    rng = random.Random(seed)
    names = generator_role_names(num_generators)
    order = names * max_restarts_per_generator
    rng.shuffle(order)
    restarts = dict.fromkeys(names, 0)
    failures = []
    waits_for = None
    for name in order:
        generator = name if restarts[name] == 0 else f"{name}_r{restarts[name]}"
        restarts[name] += 1
        failures.append(
            GeneratorFailure(
                generator=generator,
                rank=rng.randrange(ranks_per_generator),
                at=rng.choice(("step", "load")),
                after_loads=rng.randint(1, 3),
                waits_for=waits_for,
                action=rng.choice(("sigkill", "sigstop", "raise")),
            )
        )
        waits_for = f"{name}_r{restarts[name]}"
    return tuple(failures)


def rl_generator_chaos_config() -> Controller.Config:
    """The recipe the runner names in its environment, with the random generator failures of its seed."""
    module = importlib.import_module(os.environ["TORCHTITAN_RL_CHAOS_MODULE"])
    config = getattr(module, os.environ["TORCHTITAN_RL_CHAOS_CONFIG"])()
    parallelism = config.generator.parallelism
    failures = random_generator_failures(
        int(os.environ["TORCHTITAN_RL_CHAOS_SEED"]),
        num_generators=config.num_generators,
        ranks_per_generator=parallelism.data_parallel_degree
        * parallelism.tensor_parallel_degree,
        max_restarts_per_generator=config.generator_fault_tolerance.max_restarts_per_generator,
    )
    logger.info(f"Random generator failures: {failures}")
    # The recipe sizes its steps for its own failures on its hardware: give each failure at least as many.
    engine = config.generator.engine
    config.async_loop.num_training_steps = max(
        config.async_loop.num_training_steps,
        config.async_loop.num_training_steps * len(failures) // len(engine.failures),
    )
    config.generator.engine = dataclasses.replace(engine, failures=failures)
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
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Run the 8-GPU recipe instead of the CPU one.",
    )
    args = parser.parse_args()

    module, config = _GPU_RECIPE if args.gpu else _CPU_RECIPE
    failed_seeds = []
    for seed in args.seeds:
        output_dir = os.path.join(args.output_dir, f"seed_{seed}")
        env = dict(os.environ) if args.gpu else cpu_run_env(output_dir)
        env["TORCHTITAN_RL_CHAOS_MODULE"] = module
        env["TORCHTITAN_RL_CHAOS_CONFIG"] = config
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
        print(f"{LOG_PREFIX} Seed {seed}: running {' '.join(cmd)}", flush=True)
        returncode = subprocess.run(cmd, env=env).returncode
        print(f"{LOG_PREFIX} Seed {seed}: exit code {returncode}", flush=True)
        if returncode != 0:
            failed_seeds.append(seed)

    if failed_seeds:
        print(f"{LOG_PREFIX} Failed seeds: {failed_seeds}")
        sys.exit(1)
    print(f"{LOG_PREFIX} All {len(args.seeds)} seeds passed")


if __name__ == "__main__":
    main()
