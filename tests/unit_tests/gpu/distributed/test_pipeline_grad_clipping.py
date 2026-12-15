# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from importlib.util import find_spec
from itertools import product

import pytest
import torch
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.distributed.storage_sharding import FlexShardConfig, FullyShardConfig

pytestmark = pytest.mark.multi_gpu


class TestPipelineGradClipping(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    def _make_param(
        self,
        config: FlexShardConfig | FullyShardConfig,
        mesh: DeviceMesh,
        grad: torch.Tensor,
        active: bool,
    ) -> torch.nn.Parameter:
        param = torch.nn.Parameter(torch.zeros_like(grad), requires_grad=active)
        if active:
            param.grad = grad.clone()
            if isinstance(config, FlexShardConfig):
                # pyrefly: ignore [missing-import]
                from flex_shard.flex_shard.sharded_param import set_sharding_info

                set_sharding_info(param, (), param.shape, param.stride(), mesh["dp"])
        return param

    def _test_pipeline_grad_clipping(
        self, config: FlexShardConfig | FullyShardConfig
    ) -> None:
        mesh = init_device_mesh(
            self.device_type, (self.world_size, 1), mesh_dim_names=("pp", "dp")
        )
        dtypes = (torch.float32, torch.bfloat16, torch.float64)
        for dtype, order, num_active in product(dtypes, (2.0, float("inf")), (0, 1, 2)):
            with self.subTest(dtype=dtype, order=order, num_active=num_active):
                active = self.rank < num_active
                values = [1e20] if dtype == torch.float64 else [3.0, 4.0]
                grad = torch.tensor(values, device=self.device_type, dtype=dtype)
                param = self._make_param(config, mesh, grad, active)
                norm = config.clip_grad_norm_(
                    [param],
                    2.0,
                    norm_type=order,
                    foreach=True,
                    edp_mesh=None,
                    pp_mesh=mesh["pp"],
                )

                expected = (
                    torch.linalg.vector_norm(grad.double().repeat(num_active), order)
                    if num_active
                    else grad.new_zeros((), dtype=torch.float64)
                )
                self.assertEqual(norm, expected, exact_device=True, rtol=0, atol=0)
                if active:
                    reference = torch.nn.Parameter(torch.zeros_like(param))
                    reference.grad = grad.clone()
                    torch.nn.utils.clip_grads_with_norm_(
                        [reference], 2.0, expected, foreach=True
                    )
                    self.assertEqual(
                        param.grad, reference.grad, exact_device=True, rtol=0, atol=0
                    )
                else:
                    self.assertIsNone(param.grad)

        # Each square fits in double, but their sum overflows. A NaN on
        # just one stage must also fail on both stages before clipping.
        for value, order in (
            (1e154, 2.0),
            (float("nan") if self.rank else 3.0, float("inf")),
        ):
            grad = torch.tensor([value], device=self.device_type, dtype=torch.float64)
            param = self._make_param(config, mesh, grad, True)
            if order == 2.0:
                local_norm = config.clip_grad_norm_(
                    [param], float("inf"), foreach=True, edp_mesh=None, pp_mesh=None
                )
                self.assertEqual(local_norm, grad[0], exact_device=True)
            with pytest.raises(RuntimeError, match="non-finite"):
                config.clip_grad_norm_(
                    [param],
                    2.0,
                    norm_type=order,
                    error_if_nonfinite=True,
                    foreach=True,
                    edp_mesh=None,
                    pp_mesh=mesh["pp"],
                )
            self.assertEqual(param.grad, grad, exact_device=True, rtol=0, atol=0)

    @with_comms
    def test_fsdp_pipeline_grad_clipping(self) -> None:
        self._test_pipeline_grad_clipping(FullyShardConfig())

    @pytest.mark.skipif(
        find_spec("flex_shard") is None,
        reason="FlexShard is not installed",
    )
    @with_comms
    def test_flex_shard_pipeline_grad_clipping(self) -> None:
        self._test_pipeline_grad_clipping(FlexShardConfig())
