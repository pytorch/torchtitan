# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, DTensor, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.inkling2 import build_model_config
from torchtitan.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter


def test_hf_io_accepts_expert_shards_but_rejects_disjoint_gate_and_up_rows():
    config = build_model_config("debug-small", parallelism=ParallelismConfig())
    adapter = Inkling2StateDictAdapter(config, None)
    key = "layers.0.feed_forward.routed_experts.w13.weight"
    weight = torch.arange(2 * 2 * 8 * 4).view(2, 2, 8, 4)
    dist.init_process_group("fake", store=FakeStore(), rank=1, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        expert = distribute_tensor(weight, mesh, [Shard(0)], src_data_rank=None)
        exported = adapter.to_hf({key: expert})
        hf_weight = exported["model.layers.0.mlp.experts.gate_up_proj"]
        assert isinstance(hf_weight, DTensor)
        torch.testing.assert_close(hf_weight.to_local(), weight[1:].flatten(1, 2))
        restored = adapter.from_hf(exported)[key]
        assert isinstance(restored, DTensor)
        assert restored.placements == expert.placements
        torch.testing.assert_close(restored.to_local(), expert.to_local())
        features = distribute_tensor(weight, mesh, [Shard(2)], src_data_rank=None)
        with pytest.raises(ValueError, match="feature-sharded W13"):
            adapter.to_hf({key: features})
    finally:
        dist.destroy_process_group()
