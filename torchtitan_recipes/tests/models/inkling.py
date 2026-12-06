# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Small native Inkling models using the bundled tokenizer and C4 fixture."""

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.trainer import Trainer

from torchtitan_recipes.models.inkling import inkling_recipe


def _debug_recipe(
    flavor: str, *, seq_len: int, parallelism: ParallelismConfig | None
) -> Trainer.Config:
    config = inkling_recipe(
        flavor,
        hf_assets_path="./tests/assets/tokenizer",
        dataset="c4_test",
        steps=10,
        warmup_steps=2,
        seq_len=seq_len,
        parallelism=parallelism,
    )
    config.metrics.log_freq = 1
    return config


def inkling_debug_small(
    *, seq_len: int = 16, parallelism: ParallelismConfig | None = None
) -> Trainer.Config:
    return _debug_recipe("debug-small", seq_len=seq_len, parallelism=parallelism)


def inkling_debug_mini(
    *, seq_len: int = 16, parallelism: ParallelismConfig | None = None
) -> Trainer.Config:
    return _debug_recipe("debug-mini", seq_len=seq_len, parallelism=parallelism)
