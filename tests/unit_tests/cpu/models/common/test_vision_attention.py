# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
from torchtitan.distributed.spmd_types import spmd_dense_sp_enabled

from torchtitan.models.common.attention import (
    BidirectionalVarlenInnerAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.vision_encoder import (
    build_vision_attention_metadata,
    VisionAttention,
    VisionTransformerBlock,
)


class _IdentityAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_shape: torch.Size | None = None

    def forward(self, q_THK, k_THK, v_THV, *, attention_metadata):
        self.input_shape = q_THK.shape
        return q_THK


class TestVisionAttention(unittest.TestCase):
    def test_td_layout(self) -> None:
        dim, num_heads, num_tokens = 16, 4, 7
        attention = VisionAttention(
            VisionAttention.Config(
                dim=dim,
                num_heads=num_heads,
                wq=Linear.Config(in_features=dim, out_features=dim),
                wk=Linear.Config(in_features=dim, out_features=dim),
                wv=Linear.Config(in_features=dim, out_features=dim),
                proj=Linear.Config(in_features=dim, out_features=dim),
                rope=None,
            )
        )
        identity_attention = _IdentityAttention()
        attention.inner_attention = identity_attention

        x_TD = torch.randn(num_tokens, dim)
        attention_mask = build_vision_attention_metadata(
            BidirectionalVarlenInnerAttention.Config(),
            torch.tensor([num_tokens]),
            num_tokens=num_tokens,
            max_num_documents=1,
            max_context_length=num_tokens,
        )

        out_TD = attention(
            x_TD,
            positions=torch.empty(0),
            attention_mask=attention_mask,
        )

        self.assertEqual(identity_attention.input_shape, (num_tokens, num_heads, 4))
        self.assertEqual(out_TD.shape, (num_tokens, dim))


def test_vision_attention_metadata_keeps_segments_block_diagonal() -> None:
    """Each packed segment is a separate, bidirectional sequence."""
    metadata = build_vision_attention_metadata(
        BidirectionalVarlenInnerAttention.Config(),
        torch.tensor([2, 1, 3]),
        num_tokens=6,
        max_num_documents=3,
        max_context_length=3,
    )
    assert isinstance(metadata, VarlenAttentionMetadata)
    torch.testing.assert_close(
        metadata.cu_seq_q, torch.tensor([0, 2, 3, 6], dtype=torch.int32)
    )
    assert metadata.cu_seq_k is metadata.cu_seq_q
    assert (metadata.max_q, metadata.max_k) == (3, 3)
    assert metadata.window_size == (-1, -1)


if __name__ == "__main__":
    unittest.main()


class _RecordDenseSP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[bool] = []

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        self.seen.append(spmd_dense_sp_enabled())
        return x


def test_vision_block_disables_dense_sp_outside_the_encoder_scope() -> None:
    """Activation remat replays a vision block during backward, after the
    encoder forward's disable_dense_sp scope has exited. The block must enter
    the scope itself so the replay picks the same TP layout as the forward."""
    import torchtitan.distributed.spmd_types as spmd_types_module

    block = VisionTransformerBlock.__new__(VisionTransformerBlock)
    torch.nn.Module.__init__(block)
    block.norm1 = torch.nn.Identity()
    block.norm2 = torch.nn.Identity()
    block.attn = _RecordDenseSP()
    block.mlp = _RecordDenseSP()

    with patch.object(
        spmd_types_module._MESH_TLS, "dense_sp_enabled", True, create=True
    ):
        # The decoder registered SP; replay runs outside the encoder forward.
        block(torch.zeros(2, 3), positions=None, attention_mask=None)
        assert spmd_dense_sp_enabled()

    assert block.attn.seen == [False]
    assert block.mlp.seen == [False]
