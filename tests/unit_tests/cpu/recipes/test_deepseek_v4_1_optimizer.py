# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re

import pytest
import torch

from torchtitan.components.optim import DistMuon
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.deepseek_v4_1 import build_model_config
from torchtitan_recipes.tests.models.deepseek_v4_1 import deepseek_v4_1_optimizer

# Matrix-shaped parameters the report does not update with Muon: lookup tables
# and the LM head (Sinkhorn-balanced in the report), attention sinks, and
# Engram's RMSNorm gains.
_NON_MUON_MATRICES = re.compile(
    r"^(?:tok_embeddings|image_embeddings|lm_head)\.weight$"
    r"|\.engram\.(?:embed\.weight|[qk]_weight)$"
    r"|\.attn_sink\.weight$"
)


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_mm"])
def test_every_matrix_weight_goes_to_muon(flavor):
    """Guards the optimizer split against new parameters: a matrix weight the
    Muon layouts miss would silently fall through to AdamW with decay."""
    model_config = build_model_config(
        flavor, parallelism=ParallelismConfig(), seq_len=128
    )
    with torch.device("meta"):
        model = model_config.build()
    optimizers = deepseek_v4_1_optimizer(
        model_config, parallelism=ParallelismConfig(), lr=8e-4
    ).optimizers
    claimed = {}
    for optimizer in optimizers:
        pattern = re.compile(optimizer.pattern)
        for name, _ in model.named_parameters():
            if name not in claimed and pattern.search(name):
                claimed[name] = optimizer
    params = dict(model.named_parameters())
    assert claimed.keys() == params.keys()

    muon = optimizers[0]
    assert isinstance(muon, DistMuon.Config)
    muon_names = {n for n, o in claimed.items() if o is muon}
    expected = {
        n for n, p in params.items() if p.ndim >= 2 and not _NON_MUON_MATRICES.search(n)
    }
    assert muon_names == expected == muon.compute_sharding_by_fqn.keys()
