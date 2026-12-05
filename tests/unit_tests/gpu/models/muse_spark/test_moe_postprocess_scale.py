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
            post_ref = MuseSparkRMSNormWithInputScale.Config(
                normalized_shape=dim, eps=1e-6
            ).build()
            post_cmp = MuseSparkRMSNormWithInputScale.Config(
                normalized_shape=dim, eps=1e-6
            ).build()
        for post in (post_ref, post_cmp):
            post.to(torch.bfloat16)
            post.to_empty(device="cuda")
            post.init_states(buffer_device=torch.device("cuda"))
        with torch.no_grad():
            for param in post_ref.parameters():
                param.normal_(1.0, 0.05)
        post_cmp.load_state_dict(post_ref.state_dict())

        routed_base = torch.randn(capacity, dim, device="cuda", dtype=torch.bfloat16)
        scores_base = torch.rand(capacity, device="cuda", dtype=torch.float32)
        grad_out = torch.randn(capacity, dim, device="cuda", dtype=torch.bfloat16)
        offsets_E = torch.tensor([20, valid_rows], device="cuda", dtype=torch.int32)

        # True fp64 reference (gain_center=1.0 -> effective_weight = 1 + weight).
        w64 = post_ref.weight.detach().double().requires_grad_(True)
        x64 = routed_base[:valid_rows].detach().double().requires_grad_(True)
        s64 = scores_base[:valid_rows].detach().double().requires_grad_(True)
        out64 = F.rms_norm((1.0 + w64) * x64, (dim,), None, 1e-6) * s64.reshape(-1, 1)
        out64.backward(grad_out[:valid_rows].double())

        # Case 1: unmasked (DeepEP / blocking HybridEP).
        x_ref = routed_base[:valid_rows].clone().requires_grad_(True)
        s_ref = scores_base[:valid_rows].clone().requires_grad_(True)
        LocalCompileConfig(regions=[]).apply()
        out_ref = _ep_output_postprocess(
            post_ref, x_ref, offsets_E=None, scores_R=s_ref
        )
        out_ref.backward(grad_out[:valid_rows])

        x_cmp = routed_base[:valid_rows].clone().requires_grad_(True)
        s_cmp = scores_base[:valid_rows].clone().requires_grad_(True)
        LocalCompileConfig(
            regions=[
                "moe_ep_output_postprocess",
                "muse_spark_input_scaled_rmsnorm",
            ]
        ).apply()
        out_cmp = _ep_output_postprocess(
            post_cmp, x_cmp, offsets_E=None, scores_R=s_cmp
        )
        out_cmp.backward(grad_out[:valid_rows])

        # Compiled fusion eliminates an intermediate bf16 cast, keeping error vs fp64
        # at or below eager's rounding bound.
        self.assertLessEqual(
            (out_cmp.double() - out64).abs().max().item(),
            (out_ref.double() - out64).abs().max().item() + 1e-3,
        )
        assert (
            x_cmp.grad is not None
            and x_ref.grad is not None
            and x64.grad is not None
            and s_cmp.grad is not None
            and s_ref.grad is not None
            and s64.grad is not None
        )
        self.assertLessEqual(
            (x_cmp.grad.double() - x64.grad).abs().max().item(),
            (x_ref.grad.double() - x64.grad).abs().max().item() + 1e-3,
        )
        self.assertLessEqual(
            (s_cmp.grad.double() - s64.grad).abs().max().item(),
            (s_ref.grad.double() - s64.grad).abs().max().item() + 1e-3,
        )
        self.assertLessEqual(
            (post_cmp.weight.grad.double() - w64.grad).abs().max().item(),
            (post_ref.weight.grad.double() - w64.grad).abs().max().item() + 2e-3,
        )

        # Case 2: non-blocking HybridEP with NaNs in unwritten capacity rows.
        post_cmp.zero_grad(set_to_none=True)
        x_pad = routed_base.clone()
        s_pad = scores_base.clone()
        g_pad = grad_out.clone()
        x_pad[valid_rows:] = float("nan")
        s_pad[valid_rows:] = float("nan")
        g_pad[valid_rows:] = float("nan")
        x_pad.requires_grad_(True)
        s_pad.requires_grad_(True)

        out_pad = _ep_output_postprocess(
            post_cmp, x_pad, offsets_E=offsets_E, scores_R=s_pad
        )
        out_pad.backward(g_pad)

        self.assertTrue(torch.isfinite(out_pad).all())
        torch.testing.assert_close(out_pad[:valid_rows], out_cmp, rtol=0, atol=0)
        self.assertTrue((out_pad[valid_rows:] == 0).all())
        assert x_pad.grad is not None and s_pad.grad is not None
        self.assertTrue(torch.isfinite(x_pad.grad).all())
        self.assertTrue(torch.isfinite(s_pad.grad).all())
        self.assertTrue((x_pad.grad[valid_rows:] == 0).all())
        self.assertTrue((s_pad.grad[valid_rows:] == 0).all())
        for p_cmp in post_cmp.parameters():
            self.assertTrue(torch.isfinite(p_cmp.grad).all())


if __name__ == "__main__":
    unittest.main()
