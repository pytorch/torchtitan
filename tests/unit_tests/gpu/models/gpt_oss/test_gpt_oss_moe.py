# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestGptOssGroupedBias(unittest.TestCase):
    def test_expanded_bias_and_bias_grad_match_reference(self):
        """The forward gathers each row's expert bias; the bf16 bias grad is
        each expert's row-grad sum, rounded once.

        Catches a backward that sums an expert's rows in bf16 (e.g. CUDA
        ``index_add_`` atomics): with thousands of rows per expert it drops
        most of them, and the result depends on the EP degree.
        """
        torch.manual_seed(0)
        # Uneven counts, an empty expert, and tail padding rows.
        counts_E = torch.tensor(
            [3000, 12000, 0, 9000, 500, 20000, 7000, 13036], device="cuda"
        )
        offsets_E = torch.cumsum(counts_E, dim=0, dtype=torch.int32)
        num_routed_rows = int(offsets_E[-1])
        num_rows = num_routed_rows + 1000
        bias_EO = torch.randn(
            8, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        # A nonzero mean makes each expert's sum large.
        grad_RO = (torch.randn(num_rows, 256, device="cuda") + 0.3).bfloat16()

        bias_RO = GptOssGroupedLinear._expand_grouped_bias(bias_EO, offsets_E, num_rows)
        bias_RO.backward(grad_RO)

        expert_R = torch.repeat_interleave(torch.arange(8, device="cuda"), counts_E)
        self.assertTrue(torch.equal(bias_RO[:num_routed_rows], bias_EO[expert_R]))
        self.assertEqual(bias_RO[num_routed_rows:].count_nonzero().item(), 0)
        expected_EO = torch.stack(
            [
                rows_RO.sum(0)
                for rows_RO in grad_RO[:num_routed_rows]
                .double()
                .split(counts_E.tolist())
            ]
        )
        torch.testing.assert_close(bias_EO.grad, expected_EO.bfloat16())


if __name__ == "__main__":
    unittest.main()
