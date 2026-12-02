# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.tensor import Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.inkling import build_model_config

pytestmark = pytest.mark.multi_gpu


class TestInklingExpertParallel(DTensorTestBase):
    @property
    def world_size(self):
        return 2

    @with_comms
    def test_full_parameter_step_on_local_expert_shards(self):
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=2, expert_parallel_degree=2
        )
        context = ParallelismContext(
            dp_replicate=1,
            dp_shard=2,
            cp=1,
            tp=1,
            pp=1,
            ep=2,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )
        context.build_mesh()
        with context.activate_spmd():
            config = build_model_config(
                "debug-mini", parallelism=parallelism, seq_len=16
            )
            with torch.device("meta"):
                model = config.build()
            model.parallelize(
                parallelism_context=context,
                precision=PrecisionConfig(),
                parallelism=parallelism,
                local_compile=config.local_compile,
                activation_remat=None,
                dump_folder="",
            )
            torch.manual_seed(42)
            model.to_empty(device=self.device_type)
            model.init_states()
            block = model.layers["0"]
            moe = block.feed_forward
            params = [
                block.attention.wq.weight,
                moe.router.gate.weight,
                model.message_query,
            ]
            for weight in (
                moe.routed_experts.w13.weight,
                moe.routed_experts.w2.weight,
            ):
                ep_axis = weight.device_mesh.mesh_dim_names.index("ep")
                self.assertEqual(weight.placements[ep_axis], Shard(0))
                self.assertEqual(weight.to_local().size(0), moe.num_experts // 2)
                params.append(weight)
            before = [p.to_local().detach().clone() for p in params]
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=1e-3, weight_decay=0.0, foreach=True
            )
            positions = torch.arange(16, device=self.device_type)
            tokens = positions + self.rank * 16
            logits = model(tokens, positions=positions)
            F.cross_entropy(logits.float(), tokens + 1).backward()
            for p in params:
                grad = p.grad.to_local()
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.norm().item(), 0)
            optimizer.step()
            for orig, p in zip(before, params, strict=True):
                self.assertFalse(torch.equal(orig, p.to_local()))
