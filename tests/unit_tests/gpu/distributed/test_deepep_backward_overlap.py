# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compare real DeepEP dispatch gradients across synchronous and split combines.

This covers communication gradients on two CUDA ranks. It does not exercise the
GraphTrainer scheduling pass, full-model gradients, or measure overlap speedup.
"""

import gc
import os
import unittest
from unittest.mock import patch

import pytest
import torch
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

pytest.importorskip("deep_ep", minversion="2.5.0")
pytest.importorskip("torch_remat")

from torchtitan.distributed.deepep import deepep

pytestmark = pytest.mark.multi_gpu

_HIDDEN_DIM = 256
_MAX_TOKENS = 64
_TOP_K = 2
_NUM_LOCAL_EXPERTS = 4


@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
class TestDeepEPBackwardOverlap(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @with_comms
    def test_split_combine_matches_synchronous_gradients(self):
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        fill_uninitialized = torch.utils.deterministic.fill_uninitialized_memory
        try:
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            # DeepEP rejects fills whose kernels can race with its comm stream.
            torch.utils.deterministic.fill_uninitialized_memory = False
            with (
                patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}),
                torch.backends.cudnn.flags(benchmark=False, deterministic=True),
                torch.no_grad(),
            ):
                for do_expand in (False, True):
                    self._check_split_combine(do_expand=do_expand)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.utils.deterministic.fill_uninitialized_memory = fill_uninitialized
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    def _check_split_combine(self, *, do_expand: bool) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(42)
        num_experts = _NUM_LOCAL_EXPERTS * self.world_size
        buffer = deepep.get_buffer(
            torch.distributed.group.WORLD,
            hidden=_HIDDEN_DIM,
            num_max_tokens_per_rank=_MAX_TOKENS,
            num_topk=_TOP_K,
            deterministic=True,
        )
        self.assertTrue(buffer.deterministic)
        self.assertFalse(deepep._pending_dispatch_bwd_cache)
        left = torch.randn(
            512, 512, device=device, dtype=torch.bfloat16, generator=generator
        )
        right = torch.randn(
            512, 512, device=device, dtype=torch.bfloat16, generator=generator
        )
        expected_independent = left @ right

        for iteration, num_tokens in enumerate((_MAX_TOKENS, 48)):
            x = torch.randn(
                num_tokens,
                _HIDDEN_DIM,
                device=device,
                dtype=torch.bfloat16,
                generator=generator,
            )
            x.add_(self.rank)
            token_ids = torch.arange(num_tokens, device=device)
            if iteration == 0:
                # Both ranks receive every token, with three empty experts each.
                topk_idx = torch.tensor([0, 4], device=device).expand(num_tokens, -1)
            else:
                # Most tokens route to rank 0; both ranks retain empty experts.
                destination = (token_ids.remainder(8) == 0).long() * 4
                topk_idx = torch.stack((destination + 1, destination + 2), dim=1)
            topk_weights = torch.full(
                (num_tokens, _TOP_K), 0.5, device=device, dtype=torch.float32
            )
            recv_x, _, recv_scores, counts, handle_id = torch.ops.deepep.dispatch(
                x,
                topk_idx.contiguous(),
                topk_weights,
                num_experts,
                _NUM_LOCAL_EXPERTS,
                num_tokens,
                False,
                do_expand,
            )
            expected_recv_tokens = num_tokens * self.world_size
            if iteration == 1:
                tokens_to_rank_one = num_tokens // 8
                expected_recv_tokens = self.world_size * (
                    tokens_to_rank_one
                    if self.rank == 1
                    else num_tokens - tokens_to_rank_one
                )
                if do_expand:
                    # Both picks went to the same rank, producing two rows per token.
                    expected_recv_tokens *= _TOP_K
            self.assertEqual(recv_x.shape[0], expected_recv_tokens)
            if do_expand:
                self.assertEqual(recv_scores.shape, (expected_recv_tokens,))
                # Two identity experts weighted by 1/2 must round-trip each token.
                # A one-hot upstream gradient also checks the original top-k slots.
                with torch.enable_grad():
                    tokens = x.detach().requires_grad_()
                    weights = topk_weights.detach().requires_grad_()
                    rows, sizes, picks, state = deepep.dispatch_tokens(
                        tokens,
                        topk_idx,
                        weights,
                        _NUM_LOCAL_EXPERTS,
                        num_experts,
                        num_tokens_per_rank=num_tokens,
                        remat_region_name="test.dispatch",
                        recompute=False,
                        do_expand=True,
                        split_launch_wait=True,
                    )
                    self.assertEqual(rows, recv_x)
                    self.assertEqual(sizes, counts.to(device))
                    self.assertEqual(picks, recv_scores)
                    out = deepep.combine_tokens(
                        rows * picks.to(rows.dtype)[:, None], state
                    )
                    dy = torch.zeros_like(x)
                    dy[:, 0] = 1
                    dx, ds = torch.autograd.grad(out, (tokens, weights), dy)
                    self.assertEqual(out, x, rtol=0, atol=0)
                    self.assertEqual(dx, dy, rtol=0, atol=0)
                    self.assertEqual(
                        ds, x[:, :1].float().expand_as(weights), rtol=0, atol=0
                    )
                    self.assertFalse(deepep._pending_dispatch_cache)
            self.assertTrue(bool((counts == 0).any()))
            grad_recv_x = torch.randn(
                recv_x.shape, device=device, dtype=torch.bfloat16, generator=generator
            )
            grad_recv_x.add_(self.rank)
            score_gradient = torch.randn(
                recv_scores.shape,
                device=device,
                dtype=torch.bfloat16,
                generator=generator,
            )

            for with_scores in (False, True):
                for input_dtype in (torch.bfloat16, torch.float32):
                    with self.subTest(
                        iteration=iteration,
                        with_scores=with_scores,
                        input_dtype=input_dtype,
                    ):
                        scores = score_gradient if with_scores else None
                        expected = torch.ops.deepep.dispatch_bwd(
                            grad_recv_x,
                            scores,
                            handle_id,
                            num_tokens,
                            _TOP_K,
                            input_dtype,
                        )
                        pending_id = torch.ops.deepep.launch_dispatch_bwd(
                            grad_recv_x, scores, handle_id
                        )
                        independent = left @ right
                        actual = torch.ops.deepep.wait_dispatch_bwd(
                            grad_recv_x, pending_id, num_tokens, _TOP_K, input_dtype
                        )
                        self.assertFalse(deepep._pending_dispatch_bwd_cache)
                        for result, reference in zip(actual, expected, strict=True):
                            self.assertEqual(result.shape, reference.shape)
                            self.assertEqual(result.dtype, input_dtype)
                            self.assertEqual(result.device, device)
                        torch.testing.assert_close(
                            actual[0], expected[0], rtol=0, atol=0
                        )
                        if with_scores:
                            torch.testing.assert_close(
                                actual[1], expected[1], rtol=0, atol=0
                            )
                        # With no routing-score gradient, the second output is an
                        # uninitialized placeholder; only its metadata is meaningful.
                        torch.testing.assert_close(
                            independent, expected_independent, rtol=0, atol=0
                        )

            # Boxed execution can drop the last references immediately after launch.
            handle_key = handle_id.item()
            expected = torch.ops.deepep.dispatch_bwd(
                grad_recv_x,
                score_gradient,
                handle_id,
                num_tokens,
                _TOP_K,
                torch.float32,
            )
            pending_id = torch.ops.deepep.launch_dispatch_bwd(
                grad_recv_x, score_gradient, handle_id
            )
            del handle_id, scores, score_gradient, topk_idx
            # Try to reuse the temporary FP32 scores before waiting. Enqueue the
            # fills before GC so the host pause doesn't give communication a head start.
            pressure = [
                torch.full_like(recv_scores, float("nan"), dtype=torch.float32)
                for _ in range(16)
            ]
            gc.collect()
            self.assertNotIn(handle_key, deepep._handle_cache)
            actual = torch.ops.deepep.wait_dispatch_bwd(
                grad_recv_x, pending_id, num_tokens, _TOP_K, torch.float32
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            del pressure
        torch.cuda.synchronize(device)
        self.assertFalse(deepep._pending_dispatch_bwd_cache)
