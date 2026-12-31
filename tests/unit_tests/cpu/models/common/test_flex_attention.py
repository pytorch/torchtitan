# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, create_mask

from torchtitan.models.common.attention import (
    attention,
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)


@pytest.mark.parametrize(
    "length,block_size,window,separate,dq_order",
    [
        (32, 4, None, True, False),
        (32, (4, 4), 1, True, True),
        (32, 4, 4, False, False),
        (32, 4, 5, False, True),
        (32, 4, 9, True, True),
        (32, (4, 2), 8, True, False),
        (31, 4, None, True, False),
    ],
)
def test_packed_causal_block_mask(length, block_size, window, separate, dq_order):
    # Singleton documents, boundaries around a tile edge, then several full tiles.
    token = torch.arange(length)
    starts = torch.tensor([0, 1, 3, 4, 5, 11, 13])
    doc = torch.searchsorted(starts, token, right=True) - 1
    positions = token - starts[doc]

    def reference(b, h, q, kv):
        visible = (q >= kv) & (doc[q] == doc[kv])
        return visible if window is None else visible & (q - kv < window)

    expected = create_block_mask(
        reference,
        1,
        None,
        length,
        length,
        device="cpu",
        BLOCK_SIZE=block_size,
        separate_full_blocks=separate,
        compute_dq_write_order=dq_order,
    )
    options = {"BACKEND": "FLASH"} if dq_order else {}
    config = (
        FlexInnerAttention.Config(block_size=block_size, kernel_options=options)
        if window is None
        else SlidingWindowFlexInnerAttention.Config(
            block_size=block_size, kernel_options=options, sliding_window_size=window
        )
    )
    with (
        patch.object(attention, "create_attention_mask", create_block_mask),
        patch.object(
            attention, "is_in_batch_invariant_mode", return_value=not separate
        ),
        patch("torch.are_deterministic_algorithms_enabled", return_value=True),
    ):
        actual = config.build_attention_metadata(positions)

    # Compare all metadata including the dQ schedule, then the final mask callable by value.
    torch.testing.assert_close(
        actual.as_tuple()[:-1], expected.as_tuple()[:-1], rtol=0, atol=0
    )
    torch.testing.assert_close(
        create_mask(actual.mask_mod, 1, None, length, length, device="cpu"),
        create_mask(reference, 1, None, length, length, device="cpu"),
    )


class TestFlexInnerAttentionLayouts(unittest.TestCase):
    def setUp(self) -> None:
        self.attention = FlexInnerAttention(FlexInnerAttention.Config())

    @staticmethod
    def _mask(seq_len: int, batch_size: int):
        return create_block_mask(
            lambda b, h, q_idx, kv_idx: q_idx >= kv_idx,
            B=batch_size,
            H=None,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device="cpu",
        )

    def test_thk_thv_layout(self) -> None:
        num_tokens, num_heads, head_dim = 8, 4, 16
        q_THK = torch.randn(num_tokens, num_heads, head_dim)
        k_THK = torch.randn_like(q_THK)
        v_THV = torch.randn_like(q_THK)

        def kernel(q_1HTK, k_1HTK, v_1HTV, **kwargs):
            self.assertEqual(q_1HTK.shape, (1, num_heads, num_tokens, head_dim))
            self.assertEqual(k_1HTK.shape, q_1HTK.shape)
            self.assertEqual(v_1HTV.shape, q_1HTK.shape)
            lse_1HT = torch.randn(1, num_heads, num_tokens)
            return q_1HTK, SimpleNamespace(lse=lse_1HT)

        with patch.object(FlexInnerAttention, "compiled_flex_attn", side_effect=kernel):
            out_THV = self.attention(
                q_THK,
                k_THK,
                v_THV,
                attention_metadata=self._mask(num_tokens, 1),
            )

        torch.testing.assert_close(out_THV, q_THK)

    def test_thk_thv_out_transform_layout(self) -> None:
        num_tokens, num_heads, head_dim = 8, 4, 16
        q_THK = torch.randn(num_tokens, num_heads, head_dim)
        expected_lse_TH = torch.randn(num_tokens, num_heads)

        def kernel(q_1HTK, k_1HTK, v_1HTV, **kwargs):
            return q_1HTK, SimpleNamespace(
                lse=expected_lse_TH.transpose(0, 1).unsqueeze(0)
            )

        def out_transform(out_THV, lse_TH):
            torch.testing.assert_close(lse_TH, expected_lse_TH)
            return out_THV

        with patch.object(FlexInnerAttention, "compiled_flex_attn", side_effect=kernel):
            out_THV = self.attention(
                q_THK,
                q_THK,
                q_THK,
                attention_metadata=self._mask(num_tokens, 1),
                out_transform=out_transform,
            )

        torch.testing.assert_close(out_THV, q_THK)


if __name__ == "__main__":
    unittest.main()
