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
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.deepseek_v4 import build_model_config
from torchtitan.models.deepseek_v4.moe import DeepSeekV4Router


def _init_hash_routers_worker(rank: int, tmp: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp}/init", rank=rank, world_size=2
    )
    try:
        ctx = ParallelismContext(
            dp_replicate=1,
            dp_shard=2,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=2,
            enable_sequence_parallel=False,
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            ctx.build_mesh()
        axes = ["pp", "dp_shard"]
        dist_utils.set_determinism(
            ctx,
            torch.device("cpu"),
            DebugConfig(seed=0, distinct_seed_mesh_axes=axes),
            distinct_seed_mesh_axes=axes,
        )
        cfg = build_model_config(
            "debugmodel",
            seq_len=256,
            parallelism=ParallelismConfig(data_parallel_shard_degree=2),
        )
        with ctx.activate_spmd(), torch.device("meta"):
            model = cfg.build()
        model.to_empty(device="cpu")
        with ctx.activate_spmd(), torch.no_grad():
            model.init_weights(buffer_device=torch.device("cpu"))
        tables = {
            name: buffer.clone()
            for name, buffer in model.named_buffers()
            if name.endswith("tid2eid")
        }
        torch.save(tables, f"{tmp}/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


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

    def test_hash_routing_table_is_replicated_across_dp_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_init_hash_routers_worker, args=(tmp,), nprocs=2)
            tables = [
                torch.load(f"{tmp}/rank{rank}.pt", weights_only=False)
                for rank in range(2)
            ]
        self.assertTrue(tables[0])
        for name, rank0_table in tables[0].items():
            self.assertEqual(rank0_table.shape, tables[1][name].shape)
            self.assertGreater(rank0_table.unique().numel(), 1)
            torch.testing.assert_close(rank0_table, tables[1][name])


if __name__ == "__main__":
    unittest.main()
