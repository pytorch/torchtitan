# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.flux.layers import _cat_attn_and_gelu, _modulate_norm, apply_rope


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestFluxLocalCompile(unittest.TestCase):
    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_regions_match_eager_fwd_and_bwd(self):
        torch.manual_seed(42)
        q = torch.randn(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
        pe = torch.randn(2, 64, 1, 64, 2, 2, device="cuda", dtype=torch.float32)
        gq = torch.randn_like(q)
        gk = torch.randn_like(k)

        def run_rope():
            ql = q.detach().clone().requires_grad_()
            kl = k.detach().clone().requires_grad_()
            qo, ko = apply_rope(ql, kl, pe)
            dq, dk = torch.autograd.grad((qo, ko), (ql, kl), (gq, gk))
            return qo, ko, dq, dk

        LocalCompileConfig().apply()
        eager_rope = run_rope()
        LocalCompileConfig(regions=["flux_rope"]).apply()
        for got, expected in zip(run_rope(), eager_rope, strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

        x = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16)
        scale = torch.randn(2, 1, 256, device="cuda", dtype=torch.bfloat16)
        shift = torch.randn(2, 1, 256, device="cuda", dtype=torch.bfloat16)
        gx = torch.randn_like(x)

        def run_adaln(dtype: torch.dtype):
            xl = x.to(dtype).detach().clone().requires_grad_()
            sl = scale.to(dtype).detach().clone().requires_grad_()
            shl = shift.to(dtype).detach().clone().requires_grad_()
            out = _modulate_norm(xl, scale=sl, shift=shl, eps=1e-6)
            dx, ds, dsh = torch.autograd.grad(out, (xl, sl, shl), gx.to(dtype))
            return out, dx, ds, dsh

        LocalCompileConfig().apply()
        ref_fp32 = run_adaln(torch.float32)
        eager_adaln = run_adaln(torch.bfloat16)
        LocalCompileConfig(regions=["flux_adaln"]).apply()
        compiled_fp32 = run_adaln(torch.float32)
        for got, expected in zip(compiled_fp32, ref_fp32, strict=True):
            torch.testing.assert_close(got, expected)
        compiled_adaln = run_adaln(torch.bfloat16)
        # Fused AdaLN skips the intermediate bf16 round after layer_norm, so
        # its error against the fp32 reference does not exceed eager bf16.
        for comp, eager, ref in zip(compiled_adaln, eager_adaln, ref_fp32, strict=True):
            comp_err = (comp.float() - ref).abs().max().item()
            eager_err = (eager.float() - ref).abs().max().item()
            self.assertLessEqual(comp_err, eager_err + 1e-3)

        attn = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16)
        mlp = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16)
        gcat = torch.randn(2, 64, 768, device="cuda", dtype=torch.bfloat16)

        def run_cat():
            al = attn.detach().clone().requires_grad_()
            ml = mlp.detach().clone().requires_grad_()
            out = _cat_attn_and_gelu(al, ml, approximate="tanh")
            da, dm = torch.autograd.grad(out, (al, ml), gcat)
            return out, da, dm

        LocalCompileConfig().apply()
        eager_cat = run_cat()
        LocalCompileConfig(regions=["flux_single_cat_gelu"]).apply()
        for got, expected in zip(run_cat(), eager_cat, strict=True):
            torch.testing.assert_close(got, expected)

    def test_batch_invariant_regions(self):
        torch.manual_seed(42)
        LocalCompileConfig(regions=["flux_rope", "flux_single_cat_gelu"]).apply()

        q = torch.randn(4, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(4, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
        pe = torch.randn(4, 64, 1, 64, 2, 2, device="cuda", dtype=torch.float32)
        gq = torch.randn_like(q)
        gk = torch.randn_like(k)

        def run_rope(qi, ki, pei, gqi, gki):
            ql = qi.detach().clone().requires_grad_()
            kl = ki.detach().clone().requires_grad_()
            qo, ko = apply_rope(ql, kl, pei)
            dq, dk = torch.autograd.grad((qo, ko), (ql, kl), (gqi, gki))
            return qo, ko, dq, dk

        full_r = run_rope(q, k, pe, gq, gk)
        parts_r = [
            run_rope(*xs)
            for xs in zip(
                q.chunk(2),
                k.chunk(2),
                pe.chunk(2),
                gq.chunk(2),
                gk.chunk(2),
                strict=True,
            )
        ]
        for whole, p0, p1 in zip(full_r, parts_r[0], parts_r[1], strict=True):
            self.assertTrue(torch.equal(whole, torch.cat((p0, p1))))

        attn = torch.randn(4, 64, 256, device="cuda", dtype=torch.bfloat16)
        mlp = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16)
        gcat = torch.randn(4, 64, 768, device="cuda", dtype=torch.bfloat16)

        def run_cat(ai, mi, gi):
            al = ai.detach().clone().requires_grad_()
            ml = mi.detach().clone().requires_grad_()
            out = _cat_attn_and_gelu(al, ml, approximate="tanh")
            da, dm = torch.autograd.grad(out, (al, ml), gi)
            return out, da, dm

        full_c = run_cat(attn, mlp, gcat)
        parts_c = [
            run_cat(*xs)
            for xs in zip(attn.chunk(2), mlp.chunk(2), gcat.chunk(2), strict=True)
        ]
        for whole, p0, p1 in zip(full_c, parts_c[0], parts_c[1], strict=True):
            self.assertTrue(torch.equal(whole, torch.cat((p0, p1))))


if __name__ == "__main__":
    unittest.main()
