# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re
from collections import Counter

import pytest
import torch
from torch.distributed.tensor import Shard

from torchtitan.components.optim import DistMuon
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel
from torchtitan_recipes.tests.models.kimi_k3_1 import kimi_k3_1_debugmodel


@pytest.mark.parametrize(
    "fsdp,ep,config_factory,combine_buckets",
    [
        (3, 1, kimi_k3_debugmodel, True),
        (4, 1, kimi_k3_debugmodel, False),
        (6, 2, kimi_k3_debugmodel, False),
        (16, 1, kimi_k3_debugmodel, False),
        (3, 1, kimi_k3_1_debugmodel, False),
    ],
    ids=["uneven", "even", "ep", "expert_row_sharding", "kimi_k3_1"],
)
def test_dist_muon_groups_uneven_local_expert_work(
    fsdp, ep, config_factory, combine_buckets
) -> None:
    config = config_factory(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=fsdp, expert_parallel_degree=ep
        )
    )
    muon = config.optim.optimizer.optimizers[0]
    assert isinstance(muon, DistMuon.Config)

    with torch.device("meta"):
        model = config.model.build()
    muon_fqns = Counter(
        name for name, _ in model.named_parameters() if re.search(muon.pattern, name)
    )
    assert muon_fqns == Counter(
        name for bucket in muon.bucket_configs for name in bucket.patterns
    )

    dense = "layers.0.feed_forward.w2.weight"
    expert = "layers.1.feed_forward.routed_experts.w13.weight"
    attention = "layers.1.attention.output_proj.weight"
    first_bucket = muon.bucket_configs[0]
    assert dense in first_bucket.patterns
    expert_bucket = next(
        bucket for bucket in muon.bucket_configs if expert in bucket.patterns
    )
    if combine_buckets:
        assert expert_bucket is first_bucket
        assert attention in expert_bucket.patterns
        assert muon.compute_sharding_by_fqn[expert].shardings_by_mesh_axis[
            "dp_shard"
        ] == Shard(0)
    else:
        assert expert_bucket is not first_bucket
        assert all(".routed_experts." in name for name in expert_bucket.patterns)
