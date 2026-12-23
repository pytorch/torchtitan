# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    DistMuon,
)
from torchtitan.distributed.flex_shard._optimizer_reshard_runtime import (
    _BucketedRedistributionRuntime,
)
from torchtitan.distributed.flex_shard.dist_muon import (
    _adjust_muon_learning_rate,
)

_FQN = "layers.0.weight"


class TestDistMuonTargetRms(unittest.TestCase):
    def test_adjust_muon_learning_rate_target_rms(self):
        self.assertAlmostEqual(
            _adjust_muon_learning_rate(1.0, "match_rms_adamw", (4, 16)),
            0.2 * math.sqrt(16),
        )
        self.assertAlmostEqual(
            _adjust_muon_learning_rate(1.0, "match_rms_adamw", (4, 16), 0.18),
            0.18 * math.sqrt(16),
        )
        # target_rms only affects match_rms_adamw.
        self.assertAlmostEqual(
            _adjust_muon_learning_rate(0.5, "original", (4, 16), 0.18),
            0.5 * math.sqrt(1.0),
        )
        self.assertAlmostEqual(
            _adjust_muon_learning_rate(1.0, "spectral_unclamped", (4, 16), 0.18),
            math.sqrt(4 / 16),
        )

    def test_validate_groups_target_rms(self):
        optimizer = object.__new__(DistMuon)
        optimizer.param_groups = [
            {
                "params": [],
                "lr": 0.1,
                "weight_decay": 0.1,
                "momentum": 0.95,
                "nesterov": True,
                "ns_coefficients": (3.4445, -4.7750, 2.0315),
                "eps": 1e-7,
                "ns_steps": 2,
                "adjust_lr_fn": "match_rms_adamw",
                "target_rms": 0.18,
            }
        ]
        optimizer._validate_groups()

        for invalid_target_rms in (0.0, -0.18, float("nan"), float("inf")):
            optimizer.param_groups[0]["target_rms"] = invalid_target_rms
            with self.assertRaisesRegex(ValueError, "unsupported DistMuon group"):
                optimizer._validate_groups()

    def test_load_legacy_state_dict_without_target_rms(self):
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
        try:
            mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard",))
            parameter = torch.nn.Parameter(
                DTensor.from_local(
                    torch.empty(6, 4),
                    mesh,
                    (Shard(0),),
                    shape=torch.Size((12, 4)),
                    stride=(4, 1),
                )
            )
            with patch.object(_BucketedRedistributionRuntime, "reserve_buffers"):
                optimizer = DistMuon(
                    [{"params": [parameter], "param_names": [_FQN]}],
                    compute_sharding_by_fqn={
                        _FQN: ComputeLayout(
                            {"dp_shard": BlockShard(dim=0, block_sizes=(4,))},
                            compute_dtype=torch.bfloat16,
                        )
                    },
                    bucket_configs=[BucketConfig(patterns=(_FQN,))],
                    ns_steps=2,
                    target_rms=0.18,
                )
            state_dict = optimizer.state_dict()
            del state_dict["param_groups"][0]["target_rms"]

            with patch.object(_BucketedRedistributionRuntime, "reserve_buffers"):
                optimizer.load_state_dict(state_dict)

            self.assertEqual(optimizer.param_groups[0]["target_rms"], 0.18)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
