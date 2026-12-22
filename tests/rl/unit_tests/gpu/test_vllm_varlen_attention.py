# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
import torch

from torchtitan.rl.generator.attention.attention import kv_page_size
from torchtitan.rl.generator.vllm.attention import attention
from torchtitan.tools.utils import (
    activate_cuda_flash_attention_impl,
    get_cuda_flash_attention_impl,
    has_cuda_capability,
)
from vllm.v1.attention.backend import AttentionType

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not has_cuda_capability(9, 0),
    reason="Paged varlen attention needs FA3 or FA4",
)

NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 8, 2, 128


@pytest.mark.parametrize("sliding_window", [(-1, -1), (3, 0)])
def test_bidirectional_varlen_impl_matches_masked_reference(
    monkeypatch, sliding_window
):
    """Bidirectional query blocks (e.g. a DFlash draft's) see keys up to W-1 positions
    away on both sides of vLLM's causal window (W-1, 0)."""
    activate_cuda_flash_attention_impl()
    device = torch.device("cuda")
    page_size = kv_page_size(get_cuda_flash_attention_impl(), batch_invariant=False)
    page_size = page_size or 16
    query_lengths, key_lengths = [16, 16, 5], [40, 300, 5]
    pages = [-(-length // page_size) for length in key_lengths]
    kv_cache = torch.randn(
        sum(pages) + 1,
        NUM_KV_HEADS,
        page_size,
        2 * HEAD_DIM,
        dtype=torch.bfloat16,
        device=device,
    )
    block_table = torch.zeros(len(pages), max(pages), dtype=torch.int32)
    page_ids = torch.randperm(kv_cache.shape[0])
    start = 0
    for sequence, count in enumerate(pages):
        block_table[sequence, :count] = page_ids[start : start + count]
        start += count
    query = torch.randn(
        sum(query_lengths), NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    output = torch.empty_like(query)
    query_start_loc = torch.tensor(
        [0, *torch.tensor(query_lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    metadata = SimpleNamespace(
        causal=False,
        num_actual_tokens=sum(query_lengths),
        query_start_loc=query_start_loc,
        max_query_len=max(query_lengths),
        seq_lens=torch.tensor(key_lengths, dtype=torch.int32, device=device),
        max_seq_len=max(key_lengths),
        block_table=block_table.to(device),
    )
    monkeypatch.setattr(
        attention,
        "get_attention_context",
        lambda layer_name: (metadata, None, kv_cache, None),
    )
    impl = attention.TorchTitanVarlenInnerAttentionImpl.__new__(
        attention.TorchTitanVarlenInnerAttentionImpl
    )
    impl.vllm_flash_attn_version = 4
    impl.attn_type = AttentionType.DECODER
    impl.head_size = HEAD_DIM
    impl.kv_cache_dtype = "auto"
    impl.dcp_world_size = 1
    impl.sliding_window = sliding_window
    impl.alibi_slopes = None
    impl.scale = HEAD_DIM**-0.5
    impl.enable_gqa = True
    impl.out_transform = None
    impl.decode_query_len = 16

    impl.forward(
        SimpleNamespace(layer_name="layer"),
        query,
        None,
        None,
        kv_cache,
        metadata,
        output=output,
    )

    left = sliding_window[0] if sliding_window[0] >= 0 else max(key_lengths)
    keys_and_values = kv_cache.transpose(1, 2)
    start = 0
    for sequence, (num_queries, num_keys) in enumerate(
        zip(query_lengths, key_lengths, strict=True)
    ):
        cache = keys_and_values[block_table[sequence, : pages[sequence]].long()]
        cache = cache.flatten(0, 1)[:num_keys].float()
        keys = cache[..., :HEAD_DIM].repeat_interleave(NUM_HEADS // NUM_KV_HEADS, 1)
        values = cache[..., HEAD_DIM:].repeat_interleave(NUM_HEADS // NUM_KV_HEADS, 1)
        query_positions = torch.arange(num_keys - num_queries, num_keys, device=device)
        offsets = query_positions[:, None] - torch.arange(num_keys, device=device)
        visible = offsets.abs() <= left
        logits = torch.einsum(
            "qhd,khd->hqk", query[start : start + num_queries].float(), keys
        )
        logits = (logits * impl.scale).masked_fill(~visible, float("-inf"))
        expected = torch.einsum("hqk,khd->qhd", logits.softmax(-1), values)
        torch.testing.assert_close(
            output[start : start + num_queries].float(), expected, atol=2e-2, rtol=0
        )
        start += num_queries
