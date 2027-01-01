# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re

import torch

from torchtitan.components.optim import DistMuon
from torchtitan_recipes.tests.models.deepseek_v4_1 import (
    deepseek_v4_1_debugmodel_fsdp2_ep2,
)

# Matrix-shaped parameters the report does not update with Muon: lookup tables
# and the LM head (Sinkhorn-balanced in the report), attention sinks, and
# Engram's RMSNorm gains.
_NON_MUON_MATRICES = re.compile(
    r"^(?:tok_embeddings|lm_head)\.weight$"
    r"|\.engram\.(?:embed\.weight|[qk]_weight)$"
    r"|\.attn_sink\.weight$"
)


def test_every_matrix_weight_goes_to_muon():
    """Guards the optimizer split against new parameters: a matrix weight the
    Muon layouts miss would silently fall through to AdamW with decay."""
    config = deepseek_v4_1_debugmodel_fsdp2_ep2()
    with torch.device("meta"):
        model = config.model.build()
    claimed = {}
    for optimizer in config.optim.optimizer.optimizers:
        pattern = re.compile(optimizer.pattern)
        for name, _ in model.named_parameters():
            if name not in claimed and pattern.search(name):
                claimed[name] = optimizer
    params = dict(model.named_parameters())
    assert claimed.keys() == params.keys()

    muon = config.optim.optimizer.optimizers[0]
    assert isinstance(muon, DistMuon.Config)
    muon_names = {n for n, o in claimed.items() if o is muon}
    expected = {
        n for n, p in params.items() if p.ndim >= 2 and not _NON_MUON_MATRICES.search(n)
    }
    assert muon_names == expected == muon.compute_sharding_by_fqn.keys()
