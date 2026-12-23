# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch

from torchtitan.rl.generator.local_compile import inference_local_compile

# T = packed tokens, S = requests.


def _vllm_query_requests(
    query_start_loc: torch.Tensor, num_requests: int, num_tokens: int
):
    rows_T = torch.arange(num_tokens, device=query_start_loc.device)
    request_T = torch.searchsorted(query_start_loc[1:], rows_T, right=True).clamp_max(
        num_requests - 1
    )
    return rows_T, request_T, rows_T < query_start_loc[-1]


@inference_local_compile(is_batch_invariant=True, is_bitwise=False)
def vllm_query_requests(
    query_start_loc: torch.Tensor, num_requests: int, num_tokens: int
):
    return _vllm_query_requests(query_start_loc, num_requests, num_tokens)


@inference_local_compile(is_batch_invariant=True, is_bitwise=False)
def vllm_query_positions(
    query_start_loc: torch.Tensor, seq_lens: torch.Tensor, num_tokens: int
):
    rows_T, request_T, valid_T = _vllm_query_requests(
        query_start_loc, seq_lens.numel(), num_tokens
    )
    query_lens_S = query_start_loc.diff()
    positions_T = (
        seq_lens[request_T]
        - query_lens_S[request_T]
        + rows_T
        - query_start_loc[request_T]
    )
    return request_T, positions_T.masked_fill(~valid_T, 0), valid_T


def split_leading_single_token_queries(
    cu_seqlens_q: torch.Tensor, max_seqlen_q: int, seqused_k: torch.Tensor
) -> tuple[list[tuple[torch.Tensor, int, torch.Tensor]], torch.Tensor]:
    """Split a mixed step into a decode and a prefill FA4 call, each a
    ``(cu_seqlens_q, max_seqlen_q, seqused_k)``; also return the decode row count."""
    # TODO(https://github.com/Dao-AILab/flash-attention/issues/3146): FA4 picks one
    # kernel configuration per call from max_seqlen_q, so the single-token decode rows
    # of a mixed prefill/decode step lose the configuration they get in a decode-only
    # step and run 3-8x slower (e.g. at head dim 256, when the GQA ratio does not
    # divide 128, FA4 turns PackGQA off above 128 query tokens). Until FA4 decides per
    # sequence, run those rows as their own call. The builder puts them first
    # (reorder_batch_threshold = 1), so clamping cu_seqlens_q at their token count
    # splits the batch on device, inside CUDA graphs too. Each call gets the other
    # call's rows with zero KV length, since FA4 can still process the KV of a row
    # that has no query tokens:
    #   cu_seqlens_q            [0, 1, 2, 3, 653]   (3 decode rows, one 650-token row)
    #   decode call   min(., 3) [0, 1, 2, 3, 3]     max_seqlen_q 1    seqused_k [k0, k1, k2, 0]
    #   prefill call  max(., 3) [3, 3, 3, 3, 653]   max_seqlen_q 650  seqused_k [0, 0, 0, k3]
    # A 1-token prompt sorts after the prefills and runs in the prefill call.
    is_single_token = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]) == 1
    is_leading_single_token = is_single_token.int().cumprod(0).bool()
    num_leading_single_tokens = is_leading_single_token.sum(dtype=torch.int32)
    calls = [
        (
            torch.minimum(cu_seqlens_q, num_leading_single_tokens),
            1,
            torch.where(is_leading_single_token, seqused_k, 0),
        ),
        (
            torch.maximum(cu_seqlens_q, num_leading_single_tokens),
            max_seqlen_q,
            torch.where(is_leading_single_token, 0, seqused_k),
        ),
    ]
    return calls, num_leading_single_tokens
