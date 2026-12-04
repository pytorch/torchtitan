# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import spmd_types as spmd
import torch
from spmd_types.checker import typecheck

from torchtitan.ops.permute import inverse_permutation, permute_rows


class TestPermuteRows(unittest.TestCase):
    def test_matches_index_select_fwd_and_bwd(self) -> None:
        torch.manual_seed(0)
        perm = torch.tensor([7, 3, 5, 0, 6, 1, 4, 2])
        inv = inverse_permutation(perm)
        for pass_inv in (inv, None):
            x_ref = torch.randn(8, 4, 6, requires_grad=True)
            x_opt = x_ref.detach().clone().requires_grad_(True)
            dy = torch.randn_like(x_ref)

            y_ref = x_ref.index_select(0, perm)
            y_ref.backward(dy)
            y_opt = permute_rows(x_opt, perm, inverse_perm_R=pass_inv)
            y_opt.backward(dy)

            self.assertTrue(torch.equal(y_ref, y_opt))
            assert x_ref.grad is not None and x_opt.grad is not None
            self.assertTrue(torch.equal(x_ref.grad, x_opt.grad))

    def test_spmd_typecheck_matches_index_select(self) -> None:
        dp = spmd.MeshAxis.of(2, 4)
        cp = spmd.MeshAxis.of(2, 2)
        tp = spmd.MeshAxis.of(2, 1)
        perm = torch.tensor([3, 1, 2, 0])
        inv = inverse_permutation(perm)

        with spmd.set_current_mesh({"dp": dp, "cp": cp, "tp": tp}, local_axes=(dp,)):
            spmd.assert_type(perm, {dp: spmd.V, cp: spmd.R, tp: spmd.R})
            spmd.assert_type(inv, {dp: spmd.V, cp: spmd.R, tp: spmd.R})

            for req_grad in (True, False):
                x_ref = torch.randn(4, 2, 6, requires_grad=req_grad)
                x_opt = torch.randn(4, 2, 6, requires_grad=req_grad)
                spmd.assert_type(x_ref, {dp: spmd.V, cp: spmd.S(1), tp: spmd.R})
                spmd.assert_type(x_opt, {dp: spmd.V, cp: spmd.S(1), tp: spmd.R})
                with typecheck(strict_mode="strict", local=False):
                    y_ref = x_ref.index_select(0, perm)
                    y_opt = permute_rows(x_opt, perm, inverse_perm_R=inv)
                self.assertEqual(spmd.get_local_type(y_opt), spmd.get_local_type(y_ref))
                self.assertEqual(
                    spmd.get_partition_spec(y_opt), spmd.get_partition_spec(y_ref)
                )

            x_bad = torch.randn(4, 2, 6, requires_grad=True)
            spmd.assert_type(x_bad, {dp: spmd.V, cp: spmd.S(0), tp: spmd.R})
            with self.assertRaises(spmd.SpmdTypeError):
                with typecheck(strict_mode="strict", local=False):
                    x_bad.index_select(0, perm)
            with self.assertRaises(spmd.SpmdTypeError):
                with typecheck(strict_mode="strict", local=False):
                    permute_rows(x_bad, perm, inverse_perm_R=inv)


if __name__ == "__main__":
    unittest.main()
