# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone offline ExecutionPlan inspection and strategy-listing CLI."""

import argparse
import json

from torchtitan.distributed.execution_plan.ir import list_registered_strategies


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect registered execution_plan optimization strategies."
    )
    parser.add_argument(
        "--list-strategies",
        action="store_true",
        help="Print all registered Rust SeedGenerators, MoveOperators, and SubproblemSolvers.",
    )
    args = parser.parse_args()
    if args.list_strategies:
        seeds, moves, solvers = list_registered_strategies()
        print(
            json.dumps(
                {
                    "seeds": seeds,
                    "moves": moves,
                    "solvers": solvers,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
