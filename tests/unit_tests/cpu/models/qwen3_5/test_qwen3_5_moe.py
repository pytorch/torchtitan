# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import ANY, call, patch

import spmd_types as spmd
import torch
import torch.nn.functional as F

import torchtitan.models.common.linear.linear as linear_module
from torchtitan.models.common.linear import Linear, RowParallelLinear
from torchtitan.models.qwen3_5.moe import SigmoidGatedFeedForward


class TestSigmoidGatedFeedForward(unittest.TestCase):
    def test_shared_input_is_gathered_once_for_both_projections(self):
        x_TD = torch.randn(4, 4)
        tp_group = object()

        for (
            sp_enabled,
            expected_names,
            expected_redistributions,
            expected_fused_gathers,
        ) in (
            (
                False,
                ["tp_gather", "linear", "linear", "linear"],
                [
                    call(
                        x_TD,
                        tp_group,
                        src=spmd.I,
                        dst=spmd.R,
                        backward_options={"op_dtype": x_TD.dtype},
                    )
                ],
                0,
            ),
            (
                True,
                ["input_projections", "linear"],
                [
                    call(
                        ANY,
                        tp_group,
                        src=spmd.R,
                        dst=spmd.S(0),
                        backward_options={"op_dtype": x_TD.dtype},
                    ),
                ],
                1,
            ),
        ):
            w2_config = (
                RowParallelLinear.Config(in_features=8, out_features=4)
                if sp_enabled
                else Linear.Config(in_features=8, out_features=4)
            )
            shared_expert = SigmoidGatedFeedForward.Config(
                w13=Linear.Config(in_features=4, out_features=8, num_linears=2),
                w2=w2_config,
                gate=Linear.Config(in_features=4, out_features=1),
            ).build()
            with (
                self.subTest(sp_enabled=sp_enabled),
                patch(
                    "torchtitan.models.qwen3_5.moe.spmd_sparse_mesh",
                    return_value=object(),
                ),
                patch(
                    "torchtitan.models.qwen3_5.moe.spmd_dense_sp_enabled",
                    return_value=sp_enabled,
                ),
                patch(
                    "torchtitan.models.qwen3_5.moe.spmd_mesh_group",
                    return_value=tp_group,
                ),
                patch.object(
                    linear_module, "spmd_dense_sp_enabled", return_value=sp_enabled
                ),
                patch.object(linear_module, "spmd_mesh_group", return_value=tp_group),
                patch.object(linear_module, "uses_symm_mem", return_value=False),
                patch.object(
                    linear_module.AllGatherMatmul,
                    "apply",
                    side_effect=lambda x, _group, _symm, _inplace, _bias, *weights: (
                        tuple(F.linear(x, w.flatten(0, -2)) for w in weights)
                    ),
                ) as all_gather_matmul,
                patch.object(
                    linear_module.MatmulReduceScatter,
                    "apply",
                    side_effect=lambda x, _group, _symm, _inplace, bias, w: F.linear(
                        x, w, bias
                    ),
                ),
                patch(
                    "torchtitan.models.qwen3_5.moe.spmd.redistribute",
                    side_effect=lambda tensor, *_args, **_kwargs: tensor,
                ) as redistribute,
                patch(
                    "torch_remat.region",
                    side_effect=lambda function, *_args, **_kwargs: function,
                ) as region,
            ):
                output_TD = shared_expert(x_TD)

            self.assertEqual(output_TD.shape, x_TD.shape)
            self.assertEqual(
                [region_call.args[1] for region_call in region.call_args_list],
                expected_names,
            )
            self.assertEqual(redistribute.call_args_list, expected_redistributions)
            self.assertEqual(all_gather_matmul.call_count, expected_fused_gathers)


if __name__ == "__main__":
    unittest.main()
