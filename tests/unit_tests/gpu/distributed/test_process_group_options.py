# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import distribute_module
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.distributed.fsdp import resolve_fsdp_mesh
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.process_group_options import NCCLProcessGroupOptions


pytestmark = pytest.mark.multi_gpu


@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
class TestProcessGroupOptions(DTensorTestBase):
    """comm.process_group_options reach the real NCCL groups FSDP shards over.
    The CPU tests use the fake backend, which ignores options, so only this
    test fails if the options stop reaching the communicators."""

    @property
    def world_size(self):
        return 2

    @property
    def device_type(self):
        return "cuda"

    def _min_max_ctas(self, group: dist.ProcessGroup) -> tuple[int, int]:
        config = group._get_backend(
            torch.device(self.device_type, self.rank)
        ).options.config
        return config.min_ctas, config.max_ctas

    @with_comms(eager_init=True)
    def test_options_reach_fsdp_shard_groups(self):
        options = NCCLProcessGroupOptions(min_ctas=12, max_ctas=12)
        degrees = dict(
            dp_replicate=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )

        # Without CP: the dp_shard axis gets the options, through
        # DeviceMesh's per-axis backend override.
        parallelism_context = ParallelismContext(
            dp_shard=2, cp=1, process_group_options={"dp_shard": options}, **degrees
        )
        dp_shard_group = parallelism_context.get_mesh("dp_shard").get_group()
        self.assertEqual(self._min_max_ctas(dp_shard_group), (12, 12))
        self.assertNotEqual(
            self._min_max_ctas(parallelism_context.get_mesh("dp").get_group()),
            (12, 12),
        )

        # Under CP: fully_shard shards over the dp_shard_cp group that
        # build_mesh() created with the options.
        parallelism_context = ParallelismContext(
            dp_shard=1, cp=2, process_group_options={"dp_shard_cp": options}, **degrees
        )
        storage_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        assert dp_mesh_dims is not None
        module = distribute_module(
            nn.Linear(8, 8, device=self.device_type), storage_mesh
        )
        fully_shard(module, mesh=storage_mesh, dp_mesh_dims=dp_mesh_dims)
        fsdp_param_group = module._get_fsdp_state()._fsdp_param_group
        assert fsdp_param_group is not None
        self.assertEqual(
            self._min_max_ctas(fsdp_param_group.mesh_info.shard_process_group),
            (12, 12),
        )
        self.assertNotEqual(
            self._min_max_ctas(parallelism_context.get_mesh("cp").get_group()),
            (12, 12),
        )


if __name__ == "__main__":
    unittest.main()
