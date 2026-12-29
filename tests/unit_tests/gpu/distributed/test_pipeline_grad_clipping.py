# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from itertools import product

import pytest
import torch
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.distributed.storage_sharding import FullyShardConfig

pytestmark = pytest.mark.multi_gpu


class TestPipelineGradClipping(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @with_comms
    def test_stage_without_gradients(self) -> None:
        dtypes = (torch.float32, torch.bfloat16, torch.float64)
        for dtype, active_rank in product(dtypes, (0, 1, None)):
            with self.subTest(dtype=dtype, active_rank=active_rank):
                param = torch.nn.Parameter(
                    torch.zeros(2, device=self.device_type, dtype=dtype)
                )
                if active_rank == self.rank:
                    param.grad = param.new_tensor([3.0, 4.0])

                norm = FullyShardConfig().clip_grad_norm_(
                    [param],
                    2.5,
                    foreach=True,
                    edp_mesh=None,
                    pp_mesh=self.build_device_mesh(),
                )

                norm_dtype = torch.float64 if dtype == torch.float64 else torch.float32
                expected = 0.0 if active_rank is None else 5.0
                torch.testing.assert_close(
                    norm,
                    torch.tensor(expected, device=self.device_type, dtype=norm_dtype),
                    rtol=0,
                    atol=0,
                )
                if self.rank == active_rank:
                    clip_coef = torch.clamp(2.5 / (norm + 1e-6), max=1.0)
                    expected_grad = param.new_tensor([3.0, 4.0]) * clip_coef
                    torch.testing.assert_close(
                        param.grad, expected_grad, rtol=0, atol=0
                    )
                else:
                    self.assertIsNone(param.grad)
