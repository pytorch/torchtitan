# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import collections
import contextlib
import unittest
from unittest.mock import patch

import torch

import torchtitan.models.common.moe.token_dispatcher as token_dispatcher
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher


_compiled_calls: collections.Counter[str] = collections.Counter()


class _EagerBackendLocalCompileConfig(LocalCompileConfig):
    """Compile enabled regions with the eager backend and count their calls."""

    @staticmethod
    def _compile(reference, **compile_kwargs):
        compile_kwargs["backend"] = "eager"
        compiled = torch.compile(reference, **compile_kwargs)

        def counted(*args, **kwargs):
            _compiled_calls[reference.__name__] += 1
            return compiled(*args, **kwargs)

        return counted


@contextlib.contextmanager
def _compiled_regions():
    torch._dynamo.reset()
    _compiled_calls.clear()
    _EagerBackendLocalCompileConfig(regions=["moe_dispatch_combine"]).apply()
    try:
        yield
    finally:
        LocalCompileConfig().apply()
        torch._dynamo.reset()


class TestArgsortExpertIds(unittest.TestCase):
    def test_narrow_key_argsort_matches_int64_argsort(self):
        # Each side of the uint8 and int16 thresholds, with the largest id present:
        # an off-by-one in a threshold would wrap that id and change the order.
        torch.manual_seed(0)
        for num_experts in (256, 257, 2**15, 2**15 + 1):
            dispatcher = LocalTokenDispatcher.Config(
                num_experts=num_experts, top_k=1
            ).build()
            ids_TK = torch.randint(0, num_experts, (4096, 1))
            ids_TK[0] = num_experts - 1
            routed_ND, _, _ = dispatcher._local_reorder(
                torch.arange(4096)[:, None], ids_TK
            )
            self.assertTrue(
                torch.equal(
                    routed_ND[:, 0], torch.argsort(ids_TK.view(-1), stable=True)
                )
            )

    def test_pairwise_rank_and_argsort_branches_match_stable_argsort(self):
        # Compiled, N <= 2048 runs pairwise rank and larger N runs argsort; both
        # must preserve stable sort order even with duplicate expert ids.
        torch.manual_seed(0)
        sort_routes = token_dispatcher._sort_routes_and_gather.__wrapped__
        x_TD = torch.randn(37, 8)
        ids_TK = torch.randint(0, 5, (37, 4))
        eager_routed, eager_row, eager_routes = sort_routes(x_TD, ids_TK, torch.uint8)
        self.assertEqual(eager_routes.numel(), 0)

        for max_pairwise in (token_dispatcher._MAX_PAIRWISE_RANK_ROUTES, -1):
            with self.subTest(max_pairwise=max_pairwise):
                torch._dynamo.reset()
                with patch.object(
                    token_dispatcher, "_MAX_PAIRWISE_RANK_ROUTES", max_pairwise
                ):
                    routed, row, routes = torch.compile(sort_routes, backend="eager")(
                        x_TD, ids_TK, torch.uint8
                    )
                torch.testing.assert_close(routed, eager_routed, rtol=0, atol=0)
                torch.testing.assert_close(row, eager_row, rtol=0, atol=0)
                self.assertEqual(routes.numel(), ids_TK.numel())


class TestCombine(unittest.TestCase):
    def test_combine_sums_in_router_order_before_rounding(self):
        dispatcher = LocalTokenDispatcher.Config(num_experts=3, top_k=3).build()
        ids_TK = torch.tensor([[2, 0, 1], [1, 2, 0]])
        x_TD = torch.ones(2, 1, dtype=torch.bfloat16)
        scores_TK = x_TD.new_tensor([[0.25, 0.25, 0.5], [0.375, 0.5, 0.125]])
        routing_map_TE = torch.ones(2, 3, dtype=torch.bool)
        _, _, metadata = dispatcher.dispatch(x_TD, scores_TK, ids_TK, routing_map_TE)

        # Each pair gives one expert's outputs for tokens 0 and 1.
        # Summing in expert order loses token 0's 0.5. For token 1, BF16
        # rounds 0.375 * 171 to 64, which cancels 0.5 * -128.
        rows_ND = x_TD.new_tensor([[-(2**27), 0], [1, 171], [2**27, -128]]).view(
            -1, 1
        )
        actual = dispatcher.combine(rows_ND, metadata, x_TD)
        expected = x_TD.new_tensor([[0.5], [0.125]])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_combine_gradients_in_eager_and_compiled(self):
        torch.manual_seed(0)
        dispatcher = LocalTokenDispatcher.Config(num_experts=4, top_k=2).build()
        ids_TK = torch.tensor([[2, 0], [0, 1], [2, 1]])
        routing_map_TE = torch.nn.functional.one_hot(ids_TK, 4).any(dim=1)
        scores_TK = torch.rand(3, 2, requires_grad=True)
        x_TD = torch.randn(3, 16, dtype=torch.bfloat16, requires_grad=True)
        grad_TD = torch.randn_like(x_TD)

        # Each expert scales its input by its id + 1.
        rows_TKD = x_TD[:, None, :] * (ids_TK[:, :, None] + 1)
        expected = (rows_TKD * scores_TK[:, :, None]).sum(1).to(x_TD.dtype)
        expected_grads = torch.autograd.grad(expected, (x_TD, scores_TK), grad_TD)

        compiled = torch.compile(
            dispatcher.combine, backend="aot_eager", fullgraph=True
        )
        for combine in (dispatcher.combine, compiled):
            routed_ND, counts_E, metadata = dispatcher.dispatch(
                x_TD, scores_TK, ids_TK, routing_map_TE
            )
            scales_N = torch.arange(1, 5).repeat_interleave(counts_E)
            actual = combine(routed_ND * scales_N[:, None], metadata, x_TD)
            grads = torch.autograd.grad(actual, (x_TD, scores_TK), grad_TD)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(grads, expected_grads, rtol=0, atol=0)

        with _compiled_regions():
            routed_ND, counts_E, metadata = dispatcher.dispatch(
                x_TD, scores_TK, ids_TK, routing_map_TE
            )
            scales_N = torch.arange(1, 5).repeat_interleave(counts_E)
            actual = dispatcher.combine(routed_ND * scales_N[:, None], metadata, x_TD)
            grads = torch.autograd.grad(actual, (x_TD, scores_TK), grad_TD)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(grads, expected_grads, rtol=0, atol=0)
            self.assertGreater(_compiled_calls["_sort_routes_for_autograd"], 0)
            self.assertGreater(_compiled_calls["_gather_weighted_sum"], 0)
            self.assertGreater(_compiled_calls["_gather_weighted_sum_backward"], 0)
            self.assertGreater(_compiled_calls["_sum_routes_per_token"], 0)

    def test_compiled_inference_matches_training_and_fp64_reference(self):
        torch.manual_seed(0)
        dispatcher = LocalTokenDispatcher.Config(num_experts=16, top_k=4).build()
        x_TD = torch.randn(37, 32, dtype=torch.bfloat16, requires_grad=True)
        scores_TK = torch.rand(37, 4, dtype=torch.float32, requires_grad=True)
        ids_TK = torch.stack([torch.randperm(16)[:4] for _ in range(37)])
        routing_map_TE = torch.nn.functional.one_hot(ids_TK, 16).any(dim=1)
        grad_TD = torch.randn_like(x_TD)

        # FP64 reference over the same BF16 expert outputs in router order.
        expert_rows_bf16 = x_TD.detach()[:, None, :] * (ids_TK[:, :, None] + 1)
        x64 = x_TD.detach().double().requires_grad_(True)
        s64 = scores_TK.detach().double().requires_grad_(True)
        rows_TKD = x64[:, None, :] * (ids_TK[:, :, None] + 1)
        ref_out = (
            (expert_rows_bf16.double() * s64[:, :, None]).sum(dim=1).to(x_TD.dtype)
        )
        (ref_dx,) = torch.autograd.grad(
            (rows_TKD * s64[:, :, None]).sum(dim=1), (x64,), grad_TD.double()
        )
        (ref_ds,) = torch.autograd.grad(
            (expert_rows_bf16.double() * s64[:, :, None]).sum(dim=1),
            (s64,),
            grad_TD.double(),
        )

        with _compiled_regions():
            with torch.no_grad():
                routed_ng, counts_ng, meta_ng = dispatcher.dispatch(
                    x_TD, scores_TK, ids_TK, routing_map_TE
                )
                scales_ng = torch.arange(1, 17).repeat_interleave(counts_ng)
                out_ng = dispatcher.combine(
                    routed_ng * scales_ng[:, None], meta_ng, x_TD
                )
            self.assertGreater(_compiled_calls["_sort_routes_and_gather"], 0)

            routed_tr, counts_tr, meta_tr = dispatcher.dispatch(
                x_TD, scores_TK, ids_TK, routing_map_TE
            )
            scales_tr = torch.arange(1, 17).repeat_interleave(counts_tr)
            out_tr = dispatcher.combine(routed_tr * scales_tr[:, None], meta_tr, x_TD)
            dx_tr, ds_tr = torch.autograd.grad(out_tr, (x_TD, scores_TK), grad_TD)

        torch.testing.assert_close(out_ng, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(out_tr, out_ng, rtol=0, atol=0)
        torch.testing.assert_close(dx_tr.double(), ref_dx, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(ds_tr.double(), ref_ds, rtol=1e-4, atol=1e-4)

    def test_compiled_narrow_expert_ids_and_fp64_scores(self):
        # Regression: narrow uint8/int16 expert IDs must not overflow in pairwise
        # rank, and float64 scores/grads must not truncate to float32 in combine.
        dispatcher = LocalTokenDispatcher.Config(num_experts=16, top_k=2).build()
        x_TD = torch.arange(50 * 8, dtype=torch.float32).view(50, 8).to(torch.bfloat16)
        ids_u8 = torch.zeros(50, 2, dtype=torch.uint8)
        ids_u8[0, 0] = 3
        scores_f64 = torch.tensor(
            [[1.0 + 1e-10, -1.0]] * 50, dtype=torch.float64, requires_grad=True
        )
        routing_map_TE = torch.nn.functional.one_hot(ids_u8.long(), 16).any(dim=1)
        expected_routes = torch.argsort(ids_u8.long().reshape(-1), stable=True)

        with _compiled_regions():
            routed_ND, _, meta = dispatcher.dispatch(
                x_TD, scores_f64, ids_u8, routing_map_TE
            )
            torch.testing.assert_close(
                meta.route_indices_experts_sorted_N, expected_routes, rtol=0, atol=0
            )
            torch.testing.assert_close(
                routed_ND, x_TD[expected_routes // 2], rtol=0, atol=0
            )

            routed_ones = torch.ones_like(routed_ND)
            out_TD = dispatcher.combine(routed_ones, meta, x_TD.to(torch.float64))
            expected_out = torch.full((50, 8), (1.0 + 1e-10) - 1.0, dtype=torch.float64)
            torch.testing.assert_close(out_TD, expected_out, rtol=0, atol=0)

            grad_out_f64 = torch.tensor(
                [[1.0 + 1e-10, -1.0] + [0.0] * 6] * 50, dtype=torch.float64
            )
            (grad_scores_f64,) = torch.autograd.grad(
                out_TD, (scores_f64,), grad_out_f64
            )
            expected_grad_scores = torch.full(
                (50, 2), (1.0 + 1e-10) - 1.0, dtype=torch.float64
            )
            torch.testing.assert_close(
                grad_scores_f64, expected_grad_scores, rtol=0, atol=0
            )

    def test_compiled_empty_inference_mode_and_once_differentiable(self):
        dispatcher = LocalTokenDispatcher.Config(num_experts=8, top_k=2).build()

        # T=0 empty batch with grad enabled.
        x_empty = torch.empty(0, 16, dtype=torch.bfloat16, requires_grad=True)
        scores_empty = torch.empty(0, 2, dtype=torch.float32, requires_grad=True)
        ids_empty = torch.empty(0, 2, dtype=torch.int64)
        rmap_empty = torch.empty(0, 8, dtype=torch.bool)
        with _compiled_regions():
            routed_empty, _, meta_empty = dispatcher.dispatch(
                x_empty, scores_empty, ids_empty, rmap_empty
            )
            out_empty = dispatcher.combine(routed_empty, meta_empty, x_empty)
            dx_empty, ds_empty = torch.autograd.grad(
                out_empty, (x_empty, scores_empty), torch.empty_like(out_empty)
            )
        self.assertEqual(tuple(out_empty.shape), (0, 16))
        self.assertEqual(tuple(dx_empty.shape), (0, 16))
        self.assertEqual(tuple(ds_empty.shape), (0, 2))

        # inference_mode matches eager output bit-for-bit.
        torch.manual_seed(1)
        x_TD = torch.randn(16, 16, dtype=torch.bfloat16)
        scores_TK = torch.rand(16, 2, dtype=torch.float32)
        ids_TK = torch.stack([torch.randperm(8)[:2] for _ in range(16)])
        rmap_TE = torch.nn.functional.one_hot(ids_TK, 8).any(dim=1)
        with torch.inference_mode():
            routed_ref, _, meta_ref = dispatcher.dispatch(
                x_TD, scores_TK, ids_TK, rmap_TE
            )
            out_ref = dispatcher.combine(routed_ref, meta_ref, x_TD)
            with _compiled_regions():
                routed_inf, _, meta_inf = dispatcher.dispatch(
                    x_TD, scores_TK, ids_TK, rmap_TE
                )
                out_inf = dispatcher.combine(routed_inf, meta_inf, x_TD)
        torch.testing.assert_close(out_inf, out_ref, rtol=0, atol=0)

        # @once_differentiable produces non-differentiable first-order grads.
        x_grad = x_TD.clone().requires_grad_(True)
        scores_grad = scores_TK.clone().requires_grad_(True)
        with _compiled_regions():
            routed_grad, _, meta_grad = dispatcher.dispatch(
                x_grad, scores_grad, ids_TK, rmap_TE
            )
            out_grad = dispatcher.combine(routed_grad, meta_grad, x_grad)
            dx_grad, ds_grad = torch.autograd.grad(
                out_grad,
                (x_grad, scores_grad),
                torch.randn_like(out_grad),
                create_graph=True,
            )
        self.assertFalse(dx_grad.requires_grad)
        self.assertFalse(ds_grad.requires_grad)


if __name__ == "__main__":
    unittest.main()
