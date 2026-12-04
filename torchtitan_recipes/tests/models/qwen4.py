# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reduced Qwen4-MoE fixtures.

Qwen4-MoE reuses the Flash-Next decoder, so the reduced fixtures are the
Flash-Next debug configurations under the Qwen4 name.
"""

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.trainer import Trainer

from torchtitan_recipes.tests.models.qwen3_8_flash_next import (
    qwen38_flash_next_debugmodel,
    qwen38_flash_next_debugmodel_mm,
)


def qwen4_debugmodel(
    *,
    seq_len: int = 64,
    parallelism: ParallelismConfig | None = None,
) -> Trainer.Config:
    """Text-only debug run for the Qwen4-MoE decoder."""
    return qwen38_flash_next_debugmodel(seq_len=seq_len, parallelism=parallelism)


def qwen4_debugmodel_mm() -> Trainer.Config:
    """Image-text debug run (EP2) for the Qwen4-MoE decoder."""
    return qwen38_flash_next_debugmodel_mm()
