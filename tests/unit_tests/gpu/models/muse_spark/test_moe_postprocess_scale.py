# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.nn.functional as F

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.moe.moe import _ep_output_postprocess
from torchtitan.models.muse_spark.model import MuseSparkRMSNormWithInputScale


class TestEPOutputPostprocess(unittest.TestCase):
    def tearDown(self) -> None:
        LocalCompileConfig(regions=[]).apply()
        torch._dynamo.reset()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_postprocess_and_score_scale_matches_fp64_and_masks_nans(
        self,
    ) -> None:
        """Compiled postprocess + score_scale stays within eager's fp64 error and blocks NaN padding."""
        torch.manual_seed(0)
        dim = 256
        valid_rows = 48
        capacity = 64

        with torch.device("meta"):
            postprocess_eager = MuseSparkRMSNormWithInputScale.Config(
                normalized_shape=dim, eps=1e-6
            ).build()
            postprocess_compiled = MuseSparkRMSNormWithInputScale.Config(
                normalized_shape=dim, eps=1e-6
            ).build()
        for postprocess in (postprocess_eager, postprocess_compiled):
            postprocess.to(torch.bfloat16)
            postprocess.to_empty(device="cuda")
            postprocess.init_states(buffer_device=torch.device("cuda"))
        with torch.no_grad():
            for param in postprocess_eager.parameters():
                param.normal_(1.0, 0.05)
        postprocess_compiled.load_state_dict(postprocess_eager.state_dict())

        routed_base = torch.randn(capacity, dim, device="cuda", dtype=torch.bfloat16)
        scores_base = torch.rand(capacity, device="cuda", dtype=torch.float32)
        grad_out = torch.randn(capacity, dim, device="cuda", dtype=torch.bfloat16)
        offsets_E = torch.tensor([20, valid_rows], device="cuda", dtype=torch.int32)

        # fp64 reference (gain_center=1.0 -> effective_weight = 1 + weight).
        weight_fp64 = postprocess_eager.weight.detach().double().requires_grad_(True)
        rows_fp64 = routed_base[:valid_rows].detach().double().requires_grad_(True)
        scores_fp64 = scores_base[:valid_rows].detach().double().requires_grad_(True)
        out_fp64 = F.rms_norm(
            (1.0 + weight_fp64) * rows_fp64, (dim,), None, 1e-6
        ) * scores_fp64.reshape(-1, 1)
        grads_fp64 = torch.autograd.grad(
            out_fp64,
            (rows_fp64, scores_fp64, weight_fp64),
            grad_out[:valid_rows].double(),
        )

        # Case 1: unmasked (DeepEP / blocking HybridEP).
        rows_eager = routed_base[:valid_rows].clone().requires_grad_(True)
        scores_eager = scores_base[:valid_rows].clone().requires_grad_(True)
        LocalCompileConfig(regions=[]).apply()
        out_eager = _ep_output_postprocess(
            postprocess_eager, rows_eager, offsets_E=None, scores_R=scores_eager
        )
        grads_eager = torch.autograd.grad(
            out_eager,
            (rows_eager, scores_eager, postprocess_eager.weight),
            grad_out[:valid_rows],
        )

        rows_compiled = routed_base[:valid_rows].clone().requires_grad_(True)
        scores_compiled = scores_base[:valid_rows].clone().requires_grad_(True)
        LocalCompileConfig(
            regions=[
                "moe_ep_output_postprocess",
                "muse_spark_input_scaled_rmsnorm",
            ]
        ).apply()
        out_compiled = _ep_output_postprocess(
            postprocess_compiled,
            rows_compiled,
            offsets_E=None,
            scores_R=scores_compiled,
        )
        grads_compiled = torch.autograd.grad(
            out_compiled,
            (rows_compiled, scores_compiled, postprocess_compiled.weight),
            grad_out[:valid_rows],
        )

        # Compiled rounds to bf16 once, eager twice, so its error vs fp64 should not be
        # larger. The slack covers a different summation order in the compiled kernels;
        # the weight grad sums over all rows, so it gets twice as much.
        results = zip(
            (out_compiled, *grads_compiled),
            (out_eager, *grads_eager),
            (out_fp64, *grads_fp64),
            (1e-3, 1e-3, 1e-3, 2e-3),
            strict=True,
        )
        for compiled, eager, fp64, slack in results:
            self.assertLessEqual(
                (compiled.double() - fp64).abs().max().item(),
                (eager.double() - fp64).abs().max().item() + slack,
            )

        # Case 2: non-blocking HybridEP with NaNs in unwritten capacity rows.
        rows_padded = routed_base.clone()
        scores_padded = scores_base.clone()
        grad_out_padded = grad_out.clone()
        rows_padded[valid_rows:] = float("nan")
        scores_padded[valid_rows:] = float("nan")
        grad_out_padded[valid_rows:] = float("nan")
        rows_padded.requires_grad_(True)
        scores_padded.requires_grad_(True)

        out_padded = _ep_output_postprocess(
            postprocess_compiled,
            rows_padded,
            offsets_E=offsets_E,
            scores_R=scores_padded,
        )
        grad_rows_padded, grad_scores_padded, grad_weight_padded = torch.autograd.grad(
            out_padded,
            (rows_padded, scores_padded, postprocess_compiled.weight),
            grad_out_padded,
        )

        self.assertTrue(torch.isfinite(out_padded).all())
        torch.testing.assert_close(
            out_padded[:valid_rows], out_compiled, rtol=0, atol=0
        )
        self.assertTrue((out_padded[valid_rows:] == 0).all())
        self.assertTrue(torch.isfinite(grad_rows_padded).all())
        self.assertTrue(torch.isfinite(grad_scores_padded).all())
        self.assertTrue(torch.isfinite(grad_weight_padded).all())
        self.assertTrue((grad_rows_padded[valid_rows:] == 0).all())
        self.assertTrue((grad_scores_padded[valid_rows:] == 0).all())


if __name__ == "__main__":
    unittest.main()
