# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard

from torchtitan.distributed import activation_store


def test_parameter_storages_includes_frozen_dtensor() -> None:
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = dist.init_device_mesh("cpu", (1,))
        local = torch.ones(8, 4)
        weight = DTensor.from_local(local, mesh, [Shard(0)])
        table = torch.nn.Embedding.from_pretrained(weight, freeze=True)

        expected = local.untyped_storage().data_ptr()
        assert activation_store._parameter_storages(table) == {expected}
    finally:
        dist.destroy_process_group()
