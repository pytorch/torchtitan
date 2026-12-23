# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

from torchtitan.distributed.flex_shard.dist_muon import (
    DistMuon,
    _adjust_muon_learning_rate,
)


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


if __name__ == "__main__":
    unittest.main()
