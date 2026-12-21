# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from unittest.mock import patch

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchtitan.config.configs import DebugConfig
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.deepseek_v4.moe import DeepSeekV4Router


_DP_WORLD = 2
_HASH_TABLE_VOCAB_SIZE = 1024


def _hash_table_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=_DP_WORLD
    )
    try:
        context = ParallelismContext(
            dp_replicate=1,
            dp_shard=_DP_WORLD,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=_DP_WORLD,
            enable_sequence_parallel=False,
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context.build_mesh()
        # FSDP CPU offloading requires dp_shard in distinct_seed_mesh_axes, so
        # the two ranks receive different RNG streams before model init.
        distinct_seed_mesh_axes = ["dp_shard"]
        dist_utils.set_determinism(
            context,
            torch.device("cpu"),
            DebugConfig(seed=0, distinct_seed_mesh_axes=distinct_seed_mesh_axes),
            distinct_seed_mesh_axes=distinct_seed_mesh_axes,
        )
        router_config = DeepSeekV4Router.Config(
            num_experts=4,
            gate=HiMidLoLinear.Config(in_features=8, out_features=4),
            score_func=Sigmoid.Config(),
            top_k=2,
            vocab_size=_HASH_TABLE_VOCAB_SIZE,
            n_hash_layers=1,
            layer_id=0,
        )
        with context.activate_spmd(), torch.device("meta"):
            router = router_config.build()
        router.to_empty(device="cpu")
        with context.activate_spmd(), torch.no_grad():
            router.init_states(buffer_device=torch.device("cpu"))

        tables = [None] * _DP_WORLD
        dist.all_gather_object(tables, router.tid2eid.clone())
        for table in tables[1:]:
            assert torch.equal(tables[0], table)
    finally:
        dist.destroy_process_group()


class TestDeepSeekV4HashRouterSync(unittest.TestCase):
    def test_hash_table_is_replicated_across_dp_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _hash_table_worker,
                args=(f"file://{tmp}/init",),
                nprocs=_DP_WORLD,
                join=True,
            )


class TestDeepSeekV4Router(unittest.TestCase):
    def test_hash_router_explicitly_shards_input_ids_across_tp(self):
        router = DeepSeekV4Router.Config(
            num_experts=4,
            gate=HiMidLoLinear.Config(in_features=4, out_features=4),
            score_func=Sigmoid.Config(),
            top_k=1,
            vocab_size=8,
            n_hash_layers=1,
            layer_id=0,
        ).build()
        scores_TE = torch.randn(4, 4)
        input_ids_T = torch.arange(4)
        tp_group = object()

        with (
            patch(
                "torchtitan.models.deepseek_v4.moe.spmd_sparse_mesh",
                return_value=object(),
            ),
            patch(
                "torchtitan.models.deepseek_v4.moe.spmd_mesh_group",
                return_value=tp_group,
            ),
            patch(
                "torchtitan.models.deepseek_v4.moe.spmd.redistribute",
                side_effect=lambda tensor, *_args, **_kwargs: tensor,
            ) as redistribute,
        ):
            actual_expert_ids_T1 = router._select_experts(
                scores_TE,
                input_ids_T=input_ids_T,
            )

        torch.testing.assert_close(
            actual_expert_ids_T1,
            router.tid2eid[input_ids_T],
        )
        redistribute.assert_called_once_with(
            input_ids_T,
            tp_group,
            src=spmd.R,
            dst=spmd.S(0),
            backward_options={"op_dtype": input_ids_T.dtype},
        )


if __name__ == "__main__":
    unittest.main()
