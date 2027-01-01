# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import pytest
import spmd_types as spmd
import torch
import torch.nn as nn
from spmd_types.checker import typecheck
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.spmd_types import set_current_spmd_mesh
from torchtitan.models.common import HiMidLoLinear, Sigmoid
from torchtitan.models.common.decoder_sharding import (
    dense_activation_placement,
    dense_param_placement,
    token_id_placement,
)
from torchtitan.models.common.moe import (
    MoE,
    QuantileBalancedTopKRouter,
    register_moe_quantile_balancing_hook,
)
from torchtitan.models.common.moe.sharding import _tokens_per_expert_placement
from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher


@pytest.mark.multi_gpu
@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
class TestQuantileBalancingDistributed(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @property
    def device_type(self) -> str:
        return "cuda"

    @with_comms
    def test_distributed_quantile_balancing(self) -> None:
        device = torch.device(self.device_type, self.rank)
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size,
            cp=1,
            tp=1,
            pp=1,
            ep=self.world_size,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )
        parallelism_context.build_mesh()
        dense_mesh = parallelism_context.spmd_dense_mesh()

        model = nn.Module()
        moe_layers = []
        for layer_idx in range(2):
            router = QuantileBalancedTopKRouter.Config(
                num_experts=4,
                top_k=2,
                gate=HiMidLoLinear.Config(
                    in_features=4,
                    out_features=4,
                    bias=False,
                ),
                score_func=Sigmoid.Config(),
                num_bins=10,
            ).build()
            moe = MoE.__new__(MoE)
            nn.Module.__init__(moe)
            moe.router = router
            moe.freeze_expert_bias = False
            moe.register_buffer("expert_bias_E", torch.zeros(4))
            model.add_module(f"moe_{layer_idx}", moe)
            moe_layers.append(moe)
        model.to(device)

        score_rows_LRE = torch.tensor(
            [
                [
                    [0.92, 0.68, 0.31, 0.07],
                    [0.07, 0.31, 0.92, 0.68],
                ],
                [
                    [0.68, 0.92, 0.07, 0.31],
                    [0.31, 0.07, 0.68, 0.92],
                ],
            ],
            device=device,
        )
        local_bias_LRE = torch.tensor(
            [
                [
                    [-0.55, -0.15, 0.25, 0.45],
                    [0.45, 0.25, -0.55, -0.15],
                ],
                [
                    [-0.15, -0.55, 0.45, 0.25],
                    [0.25, 0.45, -0.15, -0.55],
                ],
            ],
            device=device,
        )
        expected_global_bias_LE = torch.tensor(
            [
                [-0.2, 0.2, -0.2, 0.2],
                [0.2, -0.2, 0.2, -0.2],
            ],
            device=device,
        )
        histograms = []
        for layer_idx, moe in enumerate(moe_layers):
            router = moe.router
            local_scores_TE = score_rows_LRE[layer_idx, self.rank].expand(4, -1)
            input_TD = torch.logit(local_scores_TE)
            padding_mask_T = torch.tensor(
                [False, False, False, True],
                device=device,
            )
            with torch.no_grad():
                router.gate.weight.copy_(torch.eye(4, device=device))
            with set_current_spmd_mesh(dense_mesh), typecheck(local=False):
                spmd.assert_type(
                    input_TD,
                    dense_activation_placement(tp=spmd.R, cp=spmd.S(0)),
                )
                spmd.assert_type(
                    router.gate.weight,
                    dense_param_placement(tp=spmd.R),
                )
                spmd.assert_type(
                    router.tokens_per_expert_E,
                    _tokens_per_expert_placement(),
                )
                spmd.assert_type(
                    moe.expert_bias_E,
                    dense_param_placement(tp=spmd.R),
                )
                spmd.assert_type(
                    padding_mask_T,
                    token_id_placement(),
                )
                topk_scores_TK, topk_expert_ids_TK, routing_map_TE = router(
                    input_TD,
                    moe.expert_bias_E,
                    padding_mask_T=padding_mask_T,
                )

            self.assertTrue(topk_expert_ids_TK.is_contiguous())
            dispatcher = LocalTokenDispatcher.Config(
                num_experts=4,
                top_k=2,
            ).build()
            routed_input_RD, _, _ = dispatcher.dispatch(
                input_TD,
                topk_scores_TK,
                topk_expert_ids_TK,
                routing_map_TE,
                padding_mask_T=None,
            )
            self.assertEqual(routed_input_RD.shape, (8, 4))

            histogram_EB = router.quantile_balancer.required_bias_histogram_EB
            histograms.append(histogram_EB)
            torch.testing.assert_close(
                routing_map_TE.sum(dim=-1),
                torch.full((4,), 2, dtype=torch.int64, device=device),
            )
            torch.testing.assert_close(
                histogram_EB.sum(dim=-1),
                torch.full((4,), 3, dtype=torch.int64, device=device),
            )
            torch.testing.assert_close(
                router.quantile_balancer.estimate_expert_bias(
                    histogram_EB,
                    moe.expert_bias_E,
                ),
                local_bias_LRE[layer_idx, self.rank],
            )
            self.assertFalse(
                torch.allclose(
                    local_bias_LRE[layer_idx, self.rank],
                    expected_global_bias_LE[layer_idx],
                )
            )

        optimizers = OptimizersContainer.Config(
            optimizers=[
                AdamW.Config(
                    pattern=r".*",
                    lr=0.0,
                    weight_decay=0.0,
                    fused=False,
                )
            ],
        ).build(model_parts=[model])
        register_moe_quantile_balancing_hook(
            optimizers,
            [model],
            parallelism_context,
        )

        optimizers.step()

        for layer_idx, (moe, histogram_EB) in enumerate(
            zip(moe_layers, histograms, strict=True)
        ):
            torch.testing.assert_close(
                moe.expert_bias_E,
                expected_global_bias_LE[layer_idx],
            )
            self.assertEqual(histogram_EB.count_nonzero().item(), 0)
            self.assertEqual(moe.router.tokens_per_expert_E.count_nonzero().item(), 0)

        # A large histogram takes the two-stage path. The target (64 * 16 / 512)
        # ends block 0 for even experts and falls halfway through bin 50 for
        # odd experts. Neither rank alone sees the global distribution.
        moe = MoE.__new__(MoE)
        nn.Module.__init__(moe)
        moe.router = QuantileBalancedTopKRouter.Config(
            num_experts=512,
            top_k=16,
            gate=HiMidLoLinear.Config(in_features=4, out_features=512, bias=False),
            score_func=Sigmoid.Config(),
            num_bins=1000,
        ).build()
        moe.freeze_expert_bias = False
        moe.register_buffer("expert_bias_E", torch.zeros(512))
        moe.to(device)
        balancer = moe.router.quantile_balancer
        histogram_EB = balancer.required_bias_histogram_EB
        if self.rank == 0:
            histogram_EB[:, 49] = 1
            histogram_EB[:, 999] = 31
        else:
            histogram_EB[::2, 49] = 1
            histogram_EB[::2, 999] = 31
            histogram_EB[1::2, 50] = 2
            histogram_EB[1::2, 999] = 30
        full_EB = histogram_EB.clone()
        torch.distributed.all_reduce(full_EB)
        expected_E = balancer.estimate_expert_bias(full_EB, moe.expert_bias_E)
        optimizer = torch.optim.SGD(moe.parameters(), lr=0.0)
        register_moe_quantile_balancing_hook(optimizer, [moe], parallelism_context)
        optimizer.step()
        torch.testing.assert_close(moe.expert_bias_E, expected_E, rtol=0, atol=0)
        optimizer.step()  # Empty step must keep the previous bias.
        torch.testing.assert_close(moe.expert_bias_E, expected_E, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
