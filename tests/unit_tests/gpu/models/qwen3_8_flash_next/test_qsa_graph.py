# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
from unittest import mock

import pytest
import torch
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import DeterministicGuard
from torch.utils._pytree import tree_leaves, tree_map

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.qwen3_8_flash_next import build_model_config
from torchtitan.models.qwen3_8_flash_next.attention import (
    _expand_selected_tokens,
    _selected_block_scores,
    QSAIndexerLoss,
    QSAIndexMetadata,
)
from torchtitan.tools.utils import has_cuda_capability

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and has_cuda_capability(9, 0)),
    reason="the fused lightning_indexer requires SM90 or newer",
)

# Above ATen's 3,072-index embedding backward threshold so CI exercises the
# sort-and-segment kernel used at 16K training sequence lengths.
_NUM_TOKENS = 4096


def _layout(lengths, padded):
    positions = torch.cat([torch.arange(n) for n in lengths]).cuda()
    padding = torch.zeros(_NUM_TOKENS, dtype=torch.bool, device="cuda")
    padding[padded] = True
    metadata = QSAIndexMetadata.from_inputs(
        positions, padding_mask_T=padding, compress_ratio=4
    )
    return positions, padding, metadata


def test_indexer_graph_replay_refreshes_document_layout():
    """A captured indexer step replays a new document layout exactly.

    Guards the static-shape QSA metadata: capture fails on a host sync, and
    replay is wrong if any metadata shape depends on the captured batch.
    """
    torch.manual_seed(0)
    config = build_model_config(
        "debugmodel",
        seq_len=_NUM_TOKENS,
        parallelism=ParallelismConfig(),
        indexer_loss=QSAIndexerLoss.Config(coeff=1.0),
    )
    indexer = config.layers[3].attention.indexer.build().cuda()
    indexer.init_states()
    for parameter in indexer.parameters():
        parameter.data = parameter.data.bfloat16()
    x = torch.randn(
        _NUM_TOKENS, indexer.index_qk_proj.in_features, device="cuda"
    ).bfloat16()
    # Two documents with trailing padding, then four with padding inside one.
    captured = _layout((1600, 2496), slice(3776, None))
    replayed = _layout((640, 960, 1120, 1376), slice(800, 928))
    assert captured[2].block_indices_GR.shape == replayed[2].block_indices_GR.shape

    def step(positions, padding, metadata):
        del padding  # metadata already encodes it
        selected, scores = indexer(
            x,
            positions=positions,
            metadata=metadata,
        )
        loss = scores.masked_fill(~scores.isfinite(), 0).float().square().sum()
        return selected, loss, torch.autograd.grad(loss, list(indexer.parameters()))

    # cuBLAS needs a fixed workspace for deterministic algorithms.
    with (
        mock.patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}),
        DeterministicGuard(True),
    ):
        expected = tree_map(torch.Tensor.detach, step(*replayed))
        static = tree_map(torch.Tensor.clone, captured)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step(*static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step(*static)
        for target, source in zip(
            tree_leaves(static), tree_leaves(replayed), strict=True
        ):
            target.copy_(source)
        graph.replay()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_indexer_scores_bf16_tc_and_expand_tokens_compiled():
    """Compiled QSA indexer uses BF16->FP32 mm_dtype and exact int32 expansion."""
    torch.manual_seed(0)
    query_bf16 = torch.randn(256, 4, 128, device="cuda", dtype=torch.bfloat16)
    key_bf16 = torch.randn(320, 128, device="cuda", dtype=torch.bfloat16)
    blocks_i32 = torch.randint(-1, 320, (256, 64), device="cuda", dtype=torch.int32)
    grad_out = torch.randn(256, 64, device="cuda", dtype=torch.float32)
    scale = 128**-0.5

    # Eager FP32 reference for scoring and independent int64 formula for tokens.
    LocalCompileConfig(regions=[]).apply()
    q_ref = query_bf16.float().detach().requires_grad_(True)
    k_ref = key_bf16.float().detach().requires_grad_(True)
    ref_scores = _selected_block_scores(q_ref, k_ref, blocks_i32, scale=scale)
    ref_scores.backward(grad_out)

    block_indices_GR = torch.randint(0, 1024, (320, 4), device="cuda", dtype=torch.long)
    tail_indices_TR = torch.randint(-1, 1024, (256, 3), device="cuda", dtype=torch.long)
    ref_tokens_TBR = block_indices_GR[blocks_i32.long().clamp_min(0)].masked_fill(
        (blocks_i32 < 0).unsqueeze(-1), -1
    )
    ref_tokens = torch.cat((ref_tokens_TBR.flatten(-2), tail_indices_TR), -1).int()

    LocalCompileConfig(regions=["indexer_scores"]).apply()
    try:
        q_tc = query_bf16.detach().requires_grad_(True)
        k_tc = key_bf16.float().detach().requires_grad_(True)
        scores, score_codes = run_and_get_code(
            _selected_block_scores, q_tc, k_tc, blocks_i32, scale=scale
        )
        scores.backward(grad_out)
        assert len(score_codes) > 0
        assert any("mm_dtype" in code for code in score_codes)
        assert q_tc.grad is not None and q_ref.grad is not None
        assert k_tc.grad is not None and k_ref.grad is not None
        torch.testing.assert_close(scores, ref_scores, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            q_tc.grad.float(), q_ref.grad.bfloat16().float(), atol=1e-3, rtol=1e-2
        )
        torch.testing.assert_close(k_tc.grad, k_ref.grad, atol=1e-2, rtol=2e-2)

        tokens, expand_codes = run_and_get_code(
            _expand_selected_tokens, block_indices_GR, tail_indices_TR, blocks_i32
        )
        assert len(expand_codes) > 0
        assert torch.equal(tokens, ref_tokens)

        # Edge case: T < compress_ratio produces G=0 complete blocks and B=0.
        empty_blocks = torch.full((3, 0), -1, dtype=torch.int32, device="cuda")
        empty_grid = torch.empty((0, 4), dtype=torch.long, device="cuda")
        empty_tail = tail_indices_TR[:3]
        empty_tokens = _expand_selected_tokens(empty_grid, empty_tail, empty_blocks)
        assert torch.equal(empty_tokens, empty_tail.int())
        empty_scores = _selected_block_scores(
            query_bf16[:3], key_bf16[:0].float(), empty_blocks, scale=scale
        )
        assert empty_scores.shape == (3, 0)
    finally:
        LocalCompileConfig(regions=[]).apply()
