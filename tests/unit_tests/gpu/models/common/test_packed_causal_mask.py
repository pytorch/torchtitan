# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torch.nn.attention.flex_attention import and_masks, create_block_mask, create_mask

from torchtitan.models.common.attention.attention import (
    _packed_causal_block_mask,
    get_causal_mask_mod,
    get_efficient_causal_mask_mod_for_packed_document,
    get_sliding_window_mask_mod,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize(
    "length,block_size,window,separate,dq_order",
    [
        (1024, 128, None, True, False),
        (1024, (128, 128), 1, True, True),
        (1024, 128, 128, False, False),
        (1024, 128, 129, True, True),
        (1024, 128, 257, True, False),
        (1024, (128, 64), 256, True, False),
        (997, 128, None, True, False),
    ],
)
def test_packed_causal_block_mask(length, block_size, window, separate, dq_order):
    # Singleton documents, boundaries at and adjacent to tile edges, then
    # one document covering multiple complete tiles.
    token = torch.arange(length, device="cuda")
    starts = torch.tensor([0, 1, 127, 128, 129, 251, 383, 385], device="cuda")
    positions = token - starts[torch.searchsorted(starts, token, right=True) - 1]
    mods = [
        get_causal_mask_mod(),
        get_efficient_causal_mask_mod_for_packed_document(positions),
    ]
    if window is not None:
        mods.append(get_sliding_window_mask_mod(window))
    mask_mod = and_masks(*mods)
    options = dict(
        device=token.device,
        separate_full_blocks=separate,
        compute_dq_write_order=dq_order,
    )
    expected = create_block_mask(
        mask_mod, 1, None, length, length, BLOCK_SIZE=block_size, **options
    )
    actual = _packed_causal_block_mask(
        positions,
        window_size=window,
        block_size=block_size,
        separate_full_blocks=separate,
        compute_dq_write_order=dq_order,
    )
    assert actual.seq_lengths == expected.seq_lengths
    assert actual.BLOCK_SIZE == expected.BLOCK_SIZE
    for field in (
        "kv_num_blocks",
        "kv_indices",
        "full_kv_num_blocks",
        "full_kv_indices",
        "q_num_blocks",
        "q_indices",
        "full_q_num_blocks",
        "full_q_indices",
        "dq_write_order",
        "dq_write_order_full",
    ):
        torch.testing.assert_close(
            getattr(actual, field), getattr(expected, field), rtol=0, atol=0
        )
    # Partial blocks still require the original token-level predicate.
    torch.testing.assert_close(
        create_mask(actual.mask_mod, 1, None, length, length, device=token.device),
        create_mask(expected.mask_mod, 1, None, length, length, device=token.device),
        rtol=0,
        atol=0,
    )
