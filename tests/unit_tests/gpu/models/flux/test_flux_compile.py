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

    def test_rope_is_bitwise_equal_to_eager(self):
        torch.manual_seed(42)
        query = torch.randn(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
        key = torch.randn(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
        pe = torch.randn(2, 64, 1, 64, 2, 2, device="cuda", dtype=torch.float32)
        grad_query = torch.randn_like(query)
        grad_key = torch.randn_like(key)

        def run_rope():
            query_leaf = query.detach().clone().requires_grad_()
            key_leaf = key.detach().clone().requires_grad_()
            q_out, k_out = apply_rope(query_leaf, key_leaf, pe)
            dq, dk = torch.autograd.grad(
                (q_out, k_out), (query_leaf, key_leaf), (grad_query, grad_key)
            )
            return q_out, k_out, dq, dk

        LocalCompileConfig().apply()
        eager_rope = run_rope()

        LocalCompileConfig(regions=["flux_rope"]).apply()
        compiled_rope = run_rope()

        for got, expected in zip(compiled_rope, eager_rope, strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_adaln_error_vs_fp32_is_not_above_eager(self):
        torch.manual_seed(42)
        x = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16)
        scale = torch.randn(2, 1, 256, device="cuda", dtype=torch.bfloat16)
        shift = torch.randn(2, 1, 256, device="cuda", dtype=torch.bfloat16)
        grad_x = torch.randn_like(x)

        def run_adaln(dtype: torch.dtype):
            x_leaf = x.to(dtype).detach().clone().requires_grad_()
            scale_leaf = scale.to(dtype).detach().clone().requires_grad_()
            shift_leaf = shift.to(dtype).detach().clone().requires_grad_()
            out = _modulate_norm(x_leaf, scale=scale_leaf, shift=shift_leaf)
            dx, dscale, dshift = torch.autograd.grad(
                out, (x_leaf, scale_leaf, shift_leaf), grad_x.to(dtype)
            )
            return out, dx, dscale, dshift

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

    def test_cat_gelu_matches_eager(self):
        torch.manual_seed(42)
        attn = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16)
        mlp = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16)
        grad_cat = torch.randn(2, 64, 768, device="cuda", dtype=torch.bfloat16)

        def run_cat():
            attn_leaf = attn.detach().clone().requires_grad_()
            mlp_leaf = mlp.detach().clone().requires_grad_()
            out = _cat_attn_and_gelu(attn_leaf, mlp_leaf)
            dattn, dmlp = torch.autograd.grad(out, (attn_leaf, mlp_leaf), grad_cat)
            return out, dattn, dmlp

        LocalCompileConfig().apply()
        eager_cat = run_cat()

        LocalCompileConfig(regions=["flux_single_cat_gelu"]).apply()
        compiled_cat = run_cat()

        for got, expected in zip(compiled_cat, eager_cat, strict=True):
            torch.testing.assert_close(got, expected)

    def test_batch_invariant_regions(self):
        torch.manual_seed(42)
        LocalCompileConfig(regions=["flux_rope", "flux_single_cat_gelu"]).apply()

        query = torch.randn(4, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
        key = torch.randn(4, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
        pe = torch.randn(4, 64, 1, 64, 2, 2, device="cuda", dtype=torch.float32)
        grad_query = torch.randn_like(query)
        grad_key = torch.randn_like(key)

        def run_rope(q_in, k_in, pe_in, gq_in, gk_in):
            query_leaf = q_in.detach().clone().requires_grad_()
            key_leaf = k_in.detach().clone().requires_grad_()
            q_out, k_out = apply_rope(query_leaf, key_leaf, pe_in)
            dq, dk = torch.autograd.grad(
                (q_out, k_out), (query_leaf, key_leaf), (gq_in, gk_in)
            )
            return q_out, k_out, dq, dk

        rope_full = run_rope(query, key, pe, grad_query, grad_key)
        rope_halves = [
            run_rope(*halves)
            for halves in zip(
                query.chunk(2),
                key.chunk(2),
                pe.chunk(2),
                grad_query.chunk(2),
                grad_key.chunk(2),
                strict=True,
            )
        ]

        for whole, first, second in zip(
            rope_full, rope_halves[0], rope_halves[1], strict=True
        ):
            torch.testing.assert_close(
                whole, torch.cat((first, second)), rtol=0, atol=0
            )

        attn = torch.randn(4, 64, 256, device="cuda", dtype=torch.bfloat16)
        mlp = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16)
        grad_cat = torch.randn(4, 64, 768, device="cuda", dtype=torch.bfloat16)

        def run_cat(attn_in, mlp_in, grad_in):
            attn_leaf = attn_in.detach().clone().requires_grad_()
            mlp_leaf = mlp_in.detach().clone().requires_grad_()
            out = _cat_attn_and_gelu(attn_leaf, mlp_leaf)
            dattn, dmlp = torch.autograd.grad(out, (attn_leaf, mlp_leaf), grad_in)
            return out, dattn, dmlp

        cat_full = run_cat(attn, mlp, grad_cat)
        cat_halves = [
            run_cat(*halves)
            for halves in zip(
                attn.chunk(2), mlp.chunk(2), grad_cat.chunk(2), strict=True
            )
        ]

        for whole, first, second in zip(
            cat_full, cat_halves[0], cat_halves[1], strict=True
        ):
            torch.testing.assert_close(
                whole, torch.cat((first, second)), rtol=0, atol=0
            )


if __name__ == "__main__":
    unittest.main()
