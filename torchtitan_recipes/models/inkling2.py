# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Full-parameter language-model training with the native Inkling 2 Mini."""

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.trainer import Trainer

from torchtitan_recipes import inkling2


def inkling2_mini(
    *,
    hf_assets_path: str = "./assets/hf/Inkling-2-Mini",
    initial_load_path: str | None = None,
    seq_len: int = 1024,
    parallelism: ParallelismConfig | None = None,
) -> Trainer.Config:
    """Pretrain the recurrent Mini on C4, or fine-tune from canonical HF text weights."""
    return inkling2.build_training_config(
        "2-mini",
        hf_assets_path=hf_assets_path,
        initial_load_path=initial_load_path,
        seq_len=seq_len,
        parallelism=parallelism,
    )
