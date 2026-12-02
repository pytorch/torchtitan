# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Numerical parity for the sequence-parallel collective matmuls.

These test the autograd functions in
``torchtitan/models/common/linear/collective_matmul.py`` directly, against a
single-device reference built from the unsharded weights, with both the fused
symmetric-memory kernels and the plain collectives. No model, no DTensor -- just
the collective + GEMM math and its gradients, under SPMD type checking.

Start here when adding a new primitive: if a shard-vs-replica mismatch or a
transposed gradient slips in, it shows up as a large error on exactly one of the
tensors below, which localizes the bug immediately.
"""

import unittest
from unittest.mock import patch

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import torch.nn.functional as F
from spmd_types.checker import typecheck
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.distributed.spmd_types import set_current_spmd_mesh

from torchtitan.models.common.linear import collective_matmul
from torchtitan.models.common.linear.collective_matmul import (
    AllGatherMatmul,
    MatmulReduceScatter,
    uses_symm_mem,
)


@unittest.skipUnless(
    torch.cuda.device_count() >= 2, "symmetric memory requires two CUDA devices"
)
class TestCollectiveMatmul(DTensorTestBase):
    """Forward and backward parity against an unsharded reference."""

    @property
    def world_size(self) -> int:
        return 2

    # bf16 accumulates over K, so parity is checked at the dtype's noise floor
    # rather than exactly. The terms that involve no cross-rank reduction come
    # out bit-exact and are asserted as such.
    TOL = 2e-2

    def _mesh_and_group(self):
        mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("tp",)
        )
        return mesh, mesh.get_group("tp")

    @with_comms
    def test_kernel_choice_agrees_across_group(self):
        """All ranks pick the same kernel even if only one cannot map its peers'
        memory; otherwise one rank would wait in a fused kernel while the others
        run plain collectives.

        The workspace already exists from the first check, so the healthy rank
        returns without a rendezvous and the failure is raised before any
        cross-rank wait. A rank failing inside the first rendezvous is not
        covered: its peers wait in PyTorch's barrier (see the TODO in
        ``_group_can_use_symm_mem``)."""
        _, group = self._mesh_and_group()

        def choices():
            collective_matmul._USES_SYMM_MEM.pop(group, None)
            choices = [None] * self.world_size
            dist.all_gather_object(choices, uses_symm_mem(group), group=group)
            return choices

        self.assertEqual(len(set(choices())), 1)

        real_get_workspace = symm_mem.get_symm_mem_workspace

        def fail_on_last_rank(group_name, min_size):
            if dist.get_rank(group) == self.world_size - 1:
                raise RuntimeError("cannot map peer memory")
            return real_get_workspace(group_name, min_size)

        with patch.object(
            symm_mem, "get_symm_mem_workspace", side_effect=fail_on_last_rank
        ):
            self.assertEqual(choices(), [False] * self.world_size)

    @with_comms
    def test_all_gather_matmul_matches_unsharded(self):
        """Column-parallel: x sharded over tokens; a stacked weight and its bias
        sharded over output features without sharding the stack axis."""
        W = self.world_size
        M, N, K = 8 * W, 32, 32
        dev = self.device_type
        mesh, group = self._mesh_and_group()
        torch.manual_seed(0)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        weight = torch.randn(2, N, K, device=dev, dtype=torch.bfloat16)
        bias = torch.randn(2, N, device=dev, dtype=torch.bfloat16)
        grad_y = torch.randn(M, 2, N, device=dev, dtype=torch.bfloat16)

        reference_x = x.clone().requires_grad_()
        reference_weight = weight.clone().requires_grad_()
        reference_bias = bias.clone().requires_grad_()
        F.linear(
            reference_x, reference_weight.flatten(0, -2), reference_bias.flatten()
        ).unflatten(-1, (2, N)).backward(grad_y)
        reference_y = F.linear(x, weight.flatten(0, -2), bias.flatten()).unflatten(
            -1, (2, N)
        )

        for use_symm_mem in (True, False):
            with self.subTest(use_symm_mem=use_symm_mem):
                x_shard = x.chunk(W, 0)[self.rank].clone().requires_grad_()
                weight_shard = weight.chunk(W, 1)[self.rank].clone().requires_grad_()
                bias_shard = bias.chunk(W, 1)[self.rank].clone().requires_grad_()
                saved_shapes = []

                def record_saved(tensor):
                    saved_shapes.append(tuple(tensor.shape))
                    return tensor

                with (
                    set_current_spmd_mesh(mesh),
                    typecheck(local=False),
                    torch.autograd.graph.saved_tensors_hooks(record_saved, lambda t: t),
                ):
                    spmd.assert_type(x_shard, {group: spmd.S(0)})
                    spmd.assert_type(weight_shard, {group: spmd.S(1)})
                    spmd.assert_type(bias_shard, {group: spmd.S(1)})
                    (y_flat,) = AllGatherMatmul.apply(
                        x_shard,
                        group,
                        use_symm_mem,
                        (False,),
                        bias_shard,
                        weight_shard,
                    )
                # Forward keeps only this rank's sequence shard of x for the
                # weight gradient, never the gathered [M, K] input.
                self.assertIn((M // W, K), saved_shapes)
                self.assertNotIn((M, K), saved_shapes)
                y_shard = y_flat.unflatten(-1, weight_shard.shape[:-1])
                y_shard.backward(grad_y.chunk(W, 2)[self.rank])

                torch.testing.assert_close(
                    y_shard,
                    reference_y.chunk(W, 2)[self.rank],
                    atol=self.TOL,
                    rtol=self.TOL,
                )
                # dgrad goes through a reduce-scatter, so only close, not exact
                torch.testing.assert_close(
                    x_shard.grad,
                    reference_x.grad.chunk(W, 0)[self.rank],
                    atol=2 * self.TOL,
                    rtol=2 * self.TOL,
                )
                # wgrad and dbias involve no cross-rank reduction -> exact
                self.assertEqual(
                    weight_shard.grad,
                    reference_weight.grad.chunk(W, 1)[self.rank],
                    atol=0,
                    rtol=0,
                )
                self.assertEqual(
                    bias_shard.grad,
                    reference_bias.grad.chunk(W, 1)[self.rank],
                    atol=0,
                    rtol=0,
                )

    @with_comms
    def test_all_gather_matmul_applies_several_projections(self):
        """One gather feeds a column-sharded and a replicated projection, and
        the input gradient sums both."""
        W = self.world_size
        M, K, N0, N1 = 8 * W, 32, 64, 16
        dev = self.device_type
        mesh, group = self._mesh_and_group()
        torch.manual_seed(0)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w0 = torch.randn(N0, K, device=dev, dtype=torch.bfloat16)
        w1 = torch.randn(N1, K, device=dev, dtype=torch.bfloat16)
        dy0 = torch.randn(M, N0, device=dev, dtype=torch.bfloat16)
        dy1 = torch.randn(M, N1, device=dev, dtype=torch.bfloat16)

        # fp32 reference: the summed dgrad otherwise differs by more than bf16
        # noise from the fused order of accumulation.
        reference_x = x.float().requires_grad_()
        reference_w0 = w0.float().requires_grad_()
        reference_w1 = w1.float().requires_grad_()
        (
            (F.linear(reference_x, reference_w0) * dy0.float()).sum()
            + (F.linear(reference_x, reference_w1) * dy1.float()).sum()
        ).backward()

        for use_symm_mem in (True, False):
            with self.subTest(use_symm_mem=use_symm_mem):
                x_shard = x.chunk(W, 0)[self.rank].clone().requires_grad_()
                w0_shard = w0.chunk(W, 0)[self.rank].clone().requires_grad_()
                w1_replica = w1.clone().requires_grad_()
                with set_current_spmd_mesh(mesh), typecheck(local=False):
                    spmd.assert_type(x_shard, {group: spmd.S(0)})
                    spmd.assert_type(w0_shard, {group: spmd.S(0)})
                    spmd.assert_type(w1_replica, {group: spmd.R})
                    y0, y1 = AllGatherMatmul.apply(
                        x_shard,
                        group,
                        use_symm_mem,
                        (False, False),
                        None,
                        w0_shard,
                        w1_replica,
                    )
                    self.assertIs(spmd.get_axis_local_type(y0, group), spmd.V)
                    self.assertIs(spmd.get_axis_local_type(y1, group), spmd.R)
                # The replicated output's gradient is partial over TP: each
                # rank holds 1/W of it (exact in bf16 for a power-of-two W).
                torch.autograd.backward((y0, y1), (dy0.chunk(W, 1)[self.rank], dy1 / W))
                torch.distributed.all_reduce(w1_replica.grad, group=group)

                torch.testing.assert_close(
                    y0,
                    F.linear(x, w0).chunk(W, 1)[self.rank],
                    atol=self.TOL,
                    rtol=self.TOL,
                )
                torch.testing.assert_close(
                    y1, F.linear(x, w1), atol=self.TOL, rtol=self.TOL
                )
                reference_dx = reference_x.grad.chunk(W, 0)[self.rank]
                torch.testing.assert_close(
                    x_shard.grad.float(),
                    reference_dx,
                    atol=self.TOL * reference_dx.abs().max().item(),
                    rtol=0,
                )
                torch.testing.assert_close(
                    w0_shard.grad.float(),
                    reference_w0.grad.chunk(W, 0)[self.rank],
                    atol=self.TOL,
                    rtol=self.TOL,
                )
                torch.testing.assert_close(
                    w1_replica.grad.float(),
                    reference_w1.grad,
                    atol=self.TOL,
                    rtol=self.TOL,
                )

    @with_comms
    def test_matmul_reduce_scatter_matches_unsharded(self):
        """Row-parallel: x and w sharded over in-features (K); an invariant bias
        lands once, not once per rank."""
        W = self.world_size
        M, N, K = 8 * W, 64, 32
        dev = self.device_type
        mesh, group = self._mesh_and_group()
        torch.manual_seed(1)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
        b = torch.randn(N, device=dev, dtype=torch.bfloat16)
        dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
        reference_x = x.clone().requires_grad_()
        reference_w = w.clone().requires_grad_()
        reference_b = b.clone().requires_grad_()
        F.linear(reference_x, reference_w, reference_b).backward(dy)
        reference_y = F.linear(x, w, b).chunk(W, 0)[self.rank]

        for use_symm_mem in (True, False):
            with self.subTest(use_symm_mem=use_symm_mem):
                x_shard = x.chunk(W, 1)[self.rank].contiguous().requires_grad_()
                w_shard = w.chunk(W, 1)[self.rank].contiguous().requires_grad_()
                b_replica = b.clone().requires_grad_()
                with set_current_spmd_mesh(mesh), typecheck(local=False):
                    spmd.assert_type(x_shard, {group: spmd.S(1)})
                    spmd.assert_type(w_shard, {group: spmd.S(1)})
                    spmd.assert_type(b_replica, {group: spmd.I})
                    y = MatmulReduceScatter.apply(
                        x_shard, group, use_symm_mem, False, b_replica, w_shard
                    )
                y.backward(dy.chunk(W, 0)[self.rank])

                # Each rank's partial output is rounded to bf16 before the
                # reduction, so the error scales with the output's magnitude,
                # not each entry's. A bias applied W times instead of once
                # would be off by (W-1)*b, far outside this tolerance.
                torch.testing.assert_close(
                    y,
                    reference_y,
                    atol=self.TOL * reference_y.abs().max().item(),
                    rtol=0,
                )
                # the gradients are local products of the gathered dy -> exact
                self.assertEqual(
                    x_shard.grad,
                    reference_x.grad.chunk(W, 1)[self.rank],
                    atol=0,
                    rtol=0,
                )
                self.assertEqual(
                    w_shard.grad,
                    reference_w.grad.chunk(W, 1)[self.rank],
                    atol=0,
                    rtol=0,
                )
                self.assertEqual(b_replica.grad, reference_b.grad, atol=0, rtol=0)

    @with_comms
    def test_inplace_wgrad_accumulates_into_running_grad(self):
        """With in-place WGRAD accumulation, a second backward adds into the
        running fp32 gradient instead of producing a separate WGRAD."""
        W = self.world_size
        M, N, K = 8 * W, 64, 32
        dev = self.device_type
        _, group = self._mesh_and_group()
        torch.manual_seed(2)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
        dys = [torch.randn(M, N, device=dev, dtype=torch.bfloat16) for _ in range(2)]
        reference = sum(dy.float().t() @ x.float() for dy in dys)

        for use_symm_mem in (True, False):
            with self.subTest(use_symm_mem=use_symm_mem):
                column_w = w.chunk(W, 0)[self.rank].clone().requires_grad_()
                column_w.grad_dtype = torch.float32
                row_w = w.chunk(W, 1)[self.rank].contiguous().requires_grad_()
                row_w.grad_dtype = torch.float32
                for dy in dys:
                    (y,) = AllGatherMatmul.apply(
                        x.chunk(W, 0)[self.rank],
                        group,
                        use_symm_mem,
                        (True,),
                        None,
                        column_w,
                    )
                    y.backward(dy.chunk(W, 1)[self.rank])
                    y = MatmulReduceScatter.apply(
                        x.chunk(W, 1)[self.rank].contiguous(),
                        group,
                        use_symm_mem,
                        True,
                        None,
                        row_w,
                    )
                    y.backward(dy.chunk(W, 0)[self.rank])
                self.assertEqual(column_w.grad.dtype, torch.float32)
                self.assertEqual(row_w.grad.dtype, torch.float32)
                torch.testing.assert_close(
                    column_w.grad,
                    reference.chunk(W, 0)[self.rank],
                    atol=self.TOL,
                    rtol=self.TOL,
                )
                torch.testing.assert_close(
                    row_w.grad,
                    reference.chunk(W, 1)[self.rank],
                    atol=self.TOL,
                    rtol=self.TOL,
                )


if __name__ == "__main__":
    from torch.testing._internal.common_utils import run_tests

    run_tests()
