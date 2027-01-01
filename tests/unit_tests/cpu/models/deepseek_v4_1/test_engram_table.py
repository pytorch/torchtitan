# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import shutil
import tempfile

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, DTensor, Replicate, Shard
from torch.distributed.tensor.debug import CommDebugMode
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.deepseek_v4_1 import build_model_config
from torchtitan.models.deepseek_v4_1.state_dict_adapter import (
    DeepSeekV41StateDictAdapter,
)


class TestEngramTable(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 4

    @property
    def device_type(self) -> str:
        return "cpu"

    @property
    def backend(self) -> str:
        return "gloo"

    @with_comms
    def test_padded_row_owned_tables_round_trip_through_hf(self):
        """Owners export only hashed rows and reload them without gathering.

        The debug tables pad 864 and 1054 hashed rows to 1024 and 2048 rows, so
        one owner holds a partial shard and, at DP=4, one holds padding only.
        """
        config = build_model_config("debugmodel", parallelism=ParallelismConfig())
        adapter = DeepSeekV41StateDictAdapter(config)
        path = [tempfile.mkdtemp() if self.rank == 0 else None]
        dist.broadcast_object_list(path, src=0)
        try:
            for mesh_shape, placements in (
                ((4,), (Shard(0),)),
                ((2, 2), (Shard(0), Shard(1))),
                ((2, 2), (Shard(0), Replicate())),
            ):
                mesh = init_device_mesh("cpu", mesh_shape)
                state, expected = {}, {}
                for layer_id in config.engram_layer_ids:
                    engram = config.layers[layer_id].engram
                    assert engram is not None
                    rows, dim = engram.embed.num_embeddings, engram.embed.embedding_dim
                    full = torch.arange(rows * dim, dtype=torch.float32).view(rows, dim)
                    key = f"layers.{layer_id}.engram.embed.weight"
                    state[key] = distribute_tensor(full, mesh, placements)
                    padded = full.clone()
                    padded[engram.num_hash_rows :] = 0
                    expected[key] = distribute_tensor(padded, mesh, placements)
                with CommDebugMode() as communication:
                    hf = adapter.to_hf(state)
                    restored = adapter.from_hf(dict(hf))
                self.assertEqual(communication.get_total_counts(), 0)
                for key, fragment in hf.items():
                    self.assertNotIsInstance(fragment, DTensor)
                    engram = config.layers[int(key.split(".")[1])].engram
                    assert engram is not None
                    self.assertEqual(fragment.global_shape[0], engram.num_hash_rows)
                for key, value in expected.items():
                    self.assertEqual(restored[key].placements, placements)
                    self.assertEqual(
                        restored[key].to_local(), value.to_local(), atol=0, rtol=0
                    )

                checkpoint = (
                    f"{path[0]}/{'x'.join(map(str, mesh_shape))}-{placements[-1]}"
                )
                dcp.save(
                    hf,
                    storage_writer=dcp.HuggingFaceStorageWriter(
                        checkpoint, save_distributed=True, enable_consolidation=True
                    ),
                )
                destination = adapter.to_hf(
                    {key: torch.zeros_like(value) for key, value in state.items()}
                )
                dcp.load(
                    destination,
                    storage_reader=adapter.get_hf_storage_reader(checkpoint),
                )
                restored = adapter.from_hf(destination)
                for key, value in expected.items():
                    self.assertEqual(
                        restored[key].to_local(), value.to_local(), atol=0, rtol=0
                    )
        finally:
            dist.barrier()
            if self.rank == 0:
                assert path[0] is not None
                shutil.rmtree(path[0])
