# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import MagicMock, patch

import torch
from torch.distributed.tensor import DTensor

from torchtitan.components.optim.optimizer import DistMuon as ConfigurableDistMuon
from torchtitan.distributed.flex_shard import MuonKernels, PYTORCH_MUON_KERNELS
from torchtitan.distributed.flex_shard.dist_muon import DistMuon
from torchtitan.distributed.flex_shard.kernels.cuda.triton import (
    cuda_triton_muon_kernels,
)


class TestDistMuonStorageValidation(unittest.TestCase):
    def _create_mock_dtensor(self, device: torch.device | MagicMock | str) -> MagicMock:
        mock_dtensor = MagicMock(spec=DTensor)
        local_tensor = MagicMock(spec=torch.Tensor)
        if isinstance(device, str):
            local_tensor.device = torch.device(device)
        else:
            local_tensor.device = device
        mock_dtensor.to_local.return_value = local_tensor
        return mock_dtensor

    def test_single_cpu_device_accepted(self):
        optimizer = object.__new__(DistMuon)
        optimizer.param_groups = [
            {
                "params": [
                    self._create_mock_dtensor("cpu"),
                    self._create_mock_dtensor("cpu"),
                ],
                "param_names": ["layer1.weight", "layer2.weight"],
            }
        ]
        validated_device = optimizer._validate_parameter_storage()
        self.assertEqual(validated_device, torch.device("cpu"))

    def test_dist_muon_config_rejects_invalid_kernels_type(self):
        with self.assertRaisesRegex(ValueError, "MuonKernels"):
            ConfigurableDistMuon.Config(
                pattern=".*",
                compute_sharding_by_fqn={},
                bucket_configs=[],
                kernels="triton",  # type: ignore[arg-type]
            )

    def test_dist_muon_init_rejects_invalid_kernels_type(self):
        with self.assertRaisesRegex(TypeError, "MuonKernels"):
            DistMuon(
                [{"params": [torch.zeros(2, 2)], "param_names": ["w"]}],
                compute_sharding_by_fqn={},
                bucket_configs=[],
                kernels="triton",  # type: ignore[arg-type]
            )

    def test_kernels_validated_before_initialize_plan(self):
        def reject_all(_params):
            raise ValueError("unsupported backend")

        bad_kernels = MuonKernels(name="bad", check_supported=reject_all)
        with (
            patch(
                "torchtitan.distributed.flex_shard.dist_muon._initialize_dist_muon"
            ) as mock_init,
            self.assertRaisesRegex(ValueError, "unsupported backend"),
        ):
            DistMuon(
                [{"params": [torch.zeros(2, 2)], "param_names": ["w"]}],
                compute_sharding_by_fqn={},
                bucket_configs=[],
                kernels=bad_kernels,
            )
        mock_init.assert_not_called()

    def test_cuda_triton_check_supported_rejects_cpu_and_fp16(self):
        self.assertEqual(PYTORCH_MUON_KERNELS.name, "pytorch")
        triton_kernels = cuda_triton_muon_kernels()
        with self.assertRaisesRegex(ValueError, "CUDA FP32 or BF16"):
            triton_kernels.check_supported([torch.zeros(2, 2, dtype=torch.float32)])
        fp16_cuda_like = MagicMock(spec=torch.Tensor)
        fp16_cuda_like.device = torch.device("cuda", 0)
        fp16_cuda_like.dtype = torch.float16
        with self.assertRaisesRegex(ValueError, "CUDA FP32 or BF16"):
            triton_kernels.check_supported([fp16_cuda_like])


if __name__ == "__main__":
    unittest.main()
