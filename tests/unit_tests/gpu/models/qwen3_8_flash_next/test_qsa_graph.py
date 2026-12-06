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
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.qwen3_8_flash_next import build_model_config
from torchtitan.models.qwen3_8_flash_next.attention import (
    _expand_selected_tokens,
    _selected_block_scores,
    QSAAttention,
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


@pytest.fixture
def indexer_scores_compiled():
    LocalCompileConfig(regions=["indexer_scores"]).apply()
    yield
    LocalCompileConfig(regions=[]).apply()
    torch._dynamo.reset()


def test_selected_block_scores_match_fp64_reference(indexer_scores_compiled):
    """Compiled block scores and their key and query gradients match an fp64 reference over 8 chunks."""
    torch.manual_seed(0)
    num_chunks = 8
    query_chunks = [
        torch.randn(128, 4, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(num_chunks)
    ]
    key_bf16 = torch.randn(320, 128, device="cuda", dtype=torch.bfloat16)
    blocks_chunks = [
        torch.randint(-1, 320, (128, 64), device="cuda", dtype=torch.int32)
        for _ in range(num_chunks)
    ]
    grad_chunks = [
        torch.randn(128, 64, device="cuda", dtype=torch.float32)
        for _ in range(num_chunks)
    ]
    scale = 128**-0.5

    # fp64 reference, accumulated over all chunks.
    query_fp64 = [
        query.double().detach().requires_grad_(True) for query in query_chunks
    ]
    key_fp64 = key_bf16.double().detach().requires_grad_(True)
    oracle_scores = []
    for query_chunk, blocks_chunk, grad_chunk in zip(
        query_fp64, blocks_chunks, grad_chunks, strict=True
    ):
        scores_fp64 = (
            (torch.einsum("qhk,gk->qhg", query_chunk, key_fp64).relu().sum(1) * scale)
            .gather(-1, blocks_chunk.clamp_min(0).long())
            .masked_fill(blocks_chunk < 0, -torch.inf)
        )
        oracle_scores.append(scores_fp64.float().detach())
        scores_fp64.backward(grad_chunk.double())

    # Compiled multi-chunk forward + backward.
    query_compiled = [query.detach().requires_grad_(True) for query in query_chunks]
    key_compiled = key_bf16.float().detach().requires_grad_(True)
    scores0, score_codes = run_and_get_code(
        _selected_block_scores,
        query_compiled[0],
        key_compiled,
        blocks_chunks[0],
        scale=scale,
    )
    assert len(score_codes) > 0
    scores0.backward(grad_chunks[0])
    torch.testing.assert_close(scores0, oracle_scores[0], atol=1e-4, rtol=1e-4)

    for idx in range(1, num_chunks):
        scores = _selected_block_scores(
            query_compiled[idx], key_compiled, blocks_chunks[idx], scale=scale
        )
        scores.backward(grad_chunks[idx])

    assert query_compiled[0].grad is not None and query_fp64[0].grad is not None
    assert key_compiled.grad is not None and key_fp64.grad is not None
    dk_rel_l2 = (
        (key_compiled.grad.double() - key_fp64.grad).norm() / key_fp64.grad.norm()
    ).item()
    # Key-gradient relative L2 error vs fp64, at these shapes: compiled 2.46e-6,
    # eager 1.66e-3 (each chunk's gradient rounded to bf16), a bf16 key 4.02e-3.
    # The bound sits between eager and bf16.
    assert dk_rel_l2 <= 2.8e-3, f"key grad relL2 vs fp64 too high: {dk_rel_l2:.3e}"

    dq_rel_l2 = (
        (query_compiled[0].grad.double() - query_fp64[0].grad).norm()
        / query_fp64[0].grad.norm()
    ).item()
    assert dq_rel_l2 <= 3.0e-3, f"query grad relL2 vs fp64 too high: {dq_rel_l2:.3e}"

    # Empty complete-block edge case (T < compress_ratio produces G=0, B=0).
    empty_blocks = torch.full((3, 0), -1, dtype=torch.int32, device="cuda")
    empty_scores = _selected_block_scores(
        query_chunks[0][:3], key_bf16[:0].float(), empty_blocks, scale=scale
    )
    assert empty_scores.shape == (3, 0)


def test_expand_selected_tokens_matches_int64_reference(indexer_scores_compiled):
    """Compiled int32 block-to-token expansion matches the int64 gather+cat formula."""
    torch.manual_seed(0)
    blocks_i32 = torch.randint(-1, 320, (256, 64), device="cuda", dtype=torch.int32)
    block_indices_GR = torch.randint(0, 1024, (320, 4), device="cuda", dtype=torch.long)
    tail_indices_TR = torch.randint(-1, 1024, (256, 3), device="cuda", dtype=torch.long)

    ref_tokens_TBR = block_indices_GR[blocks_i32.long().clamp_min(0)].masked_fill(
        (blocks_i32 < 0).unsqueeze(-1), -1
    )
    ref_tokens = torch.cat((ref_tokens_TBR.flatten(-2), tail_indices_TR), -1).int()

    tokens, expand_codes = run_and_get_code(
        _expand_selected_tokens, block_indices_GR, tail_indices_TR, blocks_i32
    )
    assert len(expand_codes) > 0
    torch.testing.assert_close(tokens, ref_tokens, rtol=0, atol=0)

    # Empty complete-block edge case (T < compress_ratio produces G=0, B=0).
    empty_blocks = torch.full((3, 0), -1, dtype=torch.int32, device="cuda")
    empty_grid = torch.empty((0, 4), dtype=torch.long, device="cuda")
    empty_tail = tail_indices_TR[:3]
    empty_tokens = _expand_selected_tokens(empty_grid, empty_tail, empty_blocks)
    torch.testing.assert_close(empty_tokens, empty_tail.int(), rtol=0, atol=0)


def test_indexer_select_blocks_not_recomputed_under_remat():
    """Under full activation remat, backward does not call `_select_blocks` again."""
    torch.manual_seed(0)
    num_tokens = 512
    config = build_model_config(
        "debugmodel",
        seq_len=num_tokens,
        parallelism=ParallelismConfig(),
        indexer_loss=QSAIndexerLoss.Config(coeff=1.0),
    )
    attention_cfg = config.layers[3].attention
    assert isinstance(attention_cfg, QSAAttention.Config)
    indexer = attention_cfg.indexer.build().cuda()
    indexer.init_states()
    for parameter in indexer.parameters():
        parameter.data = parameter.data.bfloat16()

    class _RematContainer(Module):
        def __init__(self, module: Module):
            super().__init__()
            self.layers = ModuleList([module])

    FullActivationRematConfig().apply(_RematContainer(indexer))

    positions = torch.arange(num_tokens, device="cuda")
    metadata = QSAIndexMetadata.from_inputs(
        positions,
        padding_mask_T=torch.zeros(num_tokens, dtype=torch.bool, device="cuda"),
        compress_ratio=4,
    )
    input_TD = torch.randn(
        num_tokens, config.dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )

    with mock.patch.object(
        indexer, "_select_blocks", wraps=indexer._select_blocks
    ) as spy_select:
        _, scores = indexer(input_TD, positions=positions, metadata=metadata)
        scores.nan_to_num(0.0).sum().backward()

    assert spy_select.call_count == 1
    assert input_TD.grad is not None
