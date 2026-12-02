# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Numerics of the MXFP8 collective matmuls against an unsharded MXFP8Linear.

Both kernels: plain collectives + ``scaled_mm``, and PyTorch's fused
symmetric-memory MXFP8 ops when this PyTorch build has them. Developer-run:
needs 2 SM100+ GPUs.
"""

import unittest

import torch
import torch.distributed._symmetric_memory as symm_mem
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.tools.utils import has_cuda_capability

try:
    from torchtitan.quantization.mxfp8.linear import (
        _MXFP8LinearFunction,
        MXFP8AllGatherMatmul,
        MXFP8MatmulReduceScatter,
    )
    from torchtitan.quantization.mxfp8.tensor import _quantize_mxfp8_weight
except ImportError:
    _MXFP8LinearFunction = None


def _operand_tensors(w: torch.Tensor) -> tuple[torch.Tensor, ...]:
    ops = _quantize_mxfp8_weight(w)
    return (
        ops.weight_qdata_fprop_KN,
        ops.weight_scale_fprop_swizzled,
        ops.weight_qdata_dgrad_NK,
        ops.weight_scale_dgrad_swizzled,
    )


# MXFP8 support in the fused ops (pytorch/pytorch#205970).
_HAS_FUSED_MXFP8 = hasattr(symm_mem, "_check_mxfp8_operand")


@unittest.skipIf(
    _MXFP8LinearFunction is None or not has_cuda_capability(10, 0),
    "MXFP8 requires torchao and SM100+",
)
class TestMXFP8CollectiveMatmul(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    # The parts with a cross-rank reduction or a differently tiled GEMM are
    # compared at bf16 noise; WGRAD sees identical operands and must be exact.
    TOL = 2e-2

    def _kernels(self) -> list[bool]:
        return [False, True] if _HAS_FUSED_MXFP8 else [False]

    def _reference(self, x, w, bias, dy):
        """Unsharded MXFP8 forward and backward."""
        xr = x.clone().requires_grad_()
        wr = w.clone().requires_grad_()
        br = None if bias is None else bias.clone().requires_grad_()
        ops = _quantize_mxfp8_weight(w)
        y = _MXFP8LinearFunction.apply(
            xr,
            wr,
            ops.weight_qdata_fprop_KN,
            ops.weight_scale_fprop_swizzled,
            ops.weight_qdata_dgrad_NK,
            ops.weight_scale_dgrad_swizzled,
            br,
            "bf16",
            False,
        )
        y.backward(dy)
        return y, xr.grad, wr.grad, None if br is None else br.grad

    @with_comms
    @parametrize("has_bias", [False, True])
    @parametrize("saved_format", ["bf16", "mxfp8"])
    def test_all_gather_matmul_matches_unsharded(self, has_bias, saved_format):
        """Column-parallel: x sharded over tokens, w over output features.
        Forward saves no tensor with the gathered sequence (the memory this
        path exists for)."""
        W, rank = self.world_size, self.rank
        group = torch.distributed.group.WORLD
        # 256 rows per rank: the fused MXFP8 ops need multiples of 128.
        M, N, K = 256 * W, 64 * W, 128
        torch.manual_seed(0)
        dev, dt = self.device_type, torch.bfloat16
        # Scaled so the outputs are O(1), where TOL is a few bf16 ulps.
        x = torch.randn(M, K, device=dev, dtype=dt) / 4
        w = torch.randn(N, K, device=dev, dtype=dt) / 4
        bias = torch.randn(N, device=dev, dtype=dt) if has_bias else None
        dy = torch.randn(M, N, device=dev, dtype=dt) / 4
        ref_y, ref_dx, ref_dw, ref_db = self._reference(x, w, bias, dy)

        for use_symm_mem in self._kernels():
            with self.subTest(use_symm_mem=use_symm_mem):
                xs = x.chunk(W, 0)[rank].clone().requires_grad_()
                ws = w.chunk(W, 0)[rank].clone().requires_grad_()
                bs = None
                if bias is not None:
                    bs = bias.chunk(W)[rank].clone().requires_grad_()
                saved_rows = []
                with torch.autograd.graph.saved_tensors_hooks(
                    lambda t: saved_rows.append(t.shape[0]) or t, lambda t: t
                ):
                    (y,) = MXFP8AllGatherMatmul.apply(
                        xs,
                        group,
                        use_symm_mem,
                        False,
                        saved_format,
                        *_operand_tensors(ws.detach()),
                        bs,
                        ws,
                    )
                self.assertNotIn(M, saved_rows)
                y.backward(dy.chunk(W, -1)[rank].contiguous())

                torch.testing.assert_close(
                    y, ref_y.chunk(W, -1)[rank], atol=self.TOL, rtol=self.TOL
                )
                torch.testing.assert_close(
                    xs.grad, ref_dx.chunk(W, 0)[rank], atol=self.TOL, rtol=self.TOL
                )
                self.assertEqual(ws.grad, ref_dw.chunk(W, 0)[rank], atol=0, rtol=0)
                if has_bias:
                    self.assertEqual(bs.grad, ref_db.chunk(W)[rank], atol=0, rtol=0)

    @with_comms
    @parametrize("has_bias", [False, True])
    @parametrize("saved_format", ["bf16", "mxfp8"])
    def test_matmul_reduce_scatter_matches_unsharded(self, has_bias, saved_format):
        """Row-parallel: x and w sharded over input features, y over tokens;
        the bias is added once."""
        W, rank = self.world_size, self.rank
        group = torch.distributed.group.WORLD
        # 256 rows per rank after the scatter: the fused MXFP8 ops need 128.
        M, N, K = 256 * W, 64, 128 * W
        torch.manual_seed(0)
        dev, dt = self.device_type, torch.bfloat16
        x = torch.randn(M, K, device=dev, dtype=dt) / 4
        w = torch.randn(N, K, device=dev, dtype=dt) / 4
        bias = torch.randn(N, device=dev, dtype=dt) if has_bias else None
        dy = torch.randn(M, N, device=dev, dtype=dt) / 4
        ref_y, ref_dx, ref_dw, ref_db = self._reference(x, w, bias, dy)

        for use_symm_mem in self._kernels():
            with self.subTest(use_symm_mem=use_symm_mem):
                xs = x.chunk(W, -1)[rank].contiguous().requires_grad_()
                ws = w.chunk(W, -1)[rank].contiguous().requires_grad_()
                bs = None if bias is None else bias.clone().requires_grad_()
                y = MXFP8MatmulReduceScatter.apply(
                    xs,
                    group,
                    use_symm_mem,
                    False,
                    saved_format,
                    *_operand_tensors(ws.detach()),
                    bs,
                    ws,
                )
                y.backward(dy.chunk(W, 0)[rank].contiguous())

                torch.testing.assert_close(
                    y, ref_y.chunk(W, 0)[rank], atol=self.TOL, rtol=self.TOL
                )
                torch.testing.assert_close(
                    xs.grad, ref_dx.chunk(W, -1)[rank], atol=self.TOL, rtol=self.TOL
                )
                self.assertEqual(ws.grad, ref_dw.chunk(W, -1)[rank], atol=0, rtol=0)
                if has_bias:
                    torch.testing.assert_close(
                        bs.grad, ref_db, atol=self.TOL, rtol=self.TOL
                    )


instantiate_parametrized_tests(TestMXFP8CollectiveMatmul)


if __name__ == "__main__":
    from torch.testing._internal.common_utils import run_tests

    run_tests()
