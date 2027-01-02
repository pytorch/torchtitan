# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Attention within a packed sequence. T = tokens, Q = queries, K = keys."""

from enum import IntEnum

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from torchtitan.models.common.attention import create_attention_mask


class SplitMode(IntEnum):
    CAUSAL = 0
    FULL = 1
    NOISE = 2


def build_attention_mask(
    doc_ids: torch.Tensor,
    split_ids: torch.Tensor,
    split_modes: torch.Tensor,
    *,
    padding_mask: torch.Tensor | None = None,
    block_size: int | tuple[int, int] | None = None,
) -> torch.Tensor | BlockMask:
    """Return a boolean SDPA mask, or a FlexAttention BlockMask for block_size.

    Split IDs identify contiguous spans within a document. Each span has one
    mode. Clean images remain visible to later queries. A noisy image can
    read its prefix but its keys are private to that image.
    """
    if (
        doc_ids.ndim != 1
        or doc_ids.shape != split_ids.shape
        or doc_ids.shape != split_modes.shape
    ):
        raise ValueError("Expected aligned 1D document IDs, split IDs and modes")
    if padding_mask is not None and (
        padding_mask.shape != doc_ids.shape or padding_mask.dtype != torch.bool
    ):
        raise ValueError("padding_mask must have one boolean per token")

    def allowed(b, h, q, kv):
        same_doc = doc_ids[q] == doc_ids[kv]
        same_span = split_ids[q] == split_ids[kv]
        within_image = same_span & (split_modes[q] != SplitMode.CAUSAL)
        visible_prefix = (kv <= q) & (split_modes[kv] != SplitMode.NOISE)
        keep = same_doc & (within_image | visible_prefix)
        if padding_mask is not None:
            keep = keep & ~padding_mask[q] & ~padding_mask[kv]
        return keep

    length = doc_ids.numel()
    if block_size is not None:
        make_mask = (
            create_block_mask if doc_ids.device.type == "cpu" else create_attention_mask
        )
        return make_mask(
            allowed, 1, 1, length, length, device=doc_ids.device, BLOCK_SIZE=block_size
        )
    indices_T = torch.arange(length, device=doc_ids.device)
    return allowed(None, None, indices_T[:, None], indices_T[None, :])


def count_attention_pairs(
    doc_ids: torch.Tensor,
    split_ids: torch.Tensor,
    split_modes: torch.Tensor,
    *,
    padding_mask: torch.Tensor | None,
) -> tuple[int, int]:
    """Count useful tokens and query-key pairs on the engine's unsharded CPU batch."""
    layout_TD = torch.stack((doc_ids, split_ids, split_modes), dim=1)
    if padding_mask is not None:
        layout_TD = layout_TD[~padding_mask]
    spans, lengths = torch.unique_consecutive(layout_TD, dim=0, return_counts=True)
    pairs = prefix = 0
    previous_doc = None
    for (doc, _, mode), size in zip(spans.tolist(), lengths.tolist(), strict=True):
        if doc != previous_doc:
            prefix = 0
            previous_doc = doc
        pairs += prefix * size
        pairs += size * (size + 1) // 2 if mode == SplitMode.CAUSAL else size * size
        if mode != SplitMode.NOISE:
            prefix += size
    return len(layout_TD), pairs
