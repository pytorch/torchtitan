# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GraphTrainer Kimi K3 model flavors."""

from dataclasses import fields

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.kimi_k3 import (
    build_model_config as build_kimi_k3_model_config,
    KimiK3MultimodalModel,
)

from ..common_utils import disable_inplace_wgrad_accum
from .model import GraphTrainerKimiK3Model, GraphTrainerKimiK3MultimodalModel


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
) -> GraphTrainerKimiK3Model.Config:
    base = build_kimi_k3_model_config(
        flavor, parallelism=parallelism, seq_len=seq_len, attn_backend=attn_backend
    )
    model_cls = (
        GraphTrainerKimiK3MultimodalModel
        if isinstance(base, KimiK3MultimodalModel.Config)
        else GraphTrainerKimiK3Model
    )
    config = model_cls.Config(**{f.name: getattr(base, f.name) for f in fields(base)})
    # GraphTrainer traces the backward.
    disable_inplace_wgrad_accum(config)
    return config
