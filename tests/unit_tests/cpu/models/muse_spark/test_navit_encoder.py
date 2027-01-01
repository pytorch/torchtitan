# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import pytest
import spmd_types as spmd
import torch
from spmd_types.checker import typecheck
from torchtitan.models.common.attention import BidirectionalVarlenInnerAttention
from torchtitan.models.common.rope import ComplexVisionRoPE
from torchtitan.models.muse_spark.flavors import muse_spark_navit_encoder_config


def test_rope_frequency_meta_initialization_matches_hf():
    with torch.device("meta"):
        rope = ComplexVisionRoPE.Config(
            dim=96, max_context_length=9, theta=10000.0, pair_layout="concatenated"
        ).build()
    assert rope.cache.device.type == "meta"
    rope.to_empty(device="cpu")
    rope.init_states(buffer_device=torch.device("cpu"))
    exponent = torch.arange(0, 48, 2, dtype=torch.float32) / 48
    inv_freq = 1.0 / (10000.0**exponent)
    angles = torch.outer(torch.arange(9, dtype=torch.float32), inv_freq)
    expected = torch.polar(torch.ones_like(angles), angles)
    torch.testing.assert_close(rope.cache, expected, rtol=0, atol=0)
    assert not rope.state_dict()


@pytest.mark.parametrize("grid_order", ["raster", "legacy_spark"])
def test_position_sampling_and_permutation_spmd_types(grid_order):
    config = muse_spark_navit_encoder_config(
        latent_dim=32,
        num_heads=2,
        num_layers=1,
        patch_size=2,
        downsample_factor=2,
        sparse_attention_factor=2,
        pos_emb_grid_h=3,
        pos_emb_grid_w=3,
    )
    config.pos_emb_grid_order = grid_order
    encoder = config.build()
    encoder.init_states()
    rope = encoder.layers["0"].attn.rope
    device = torch.device("cpu")
    expected = encoder._get_pos_emb(4, 6, device)
    expected.square().sum().backward()
    expected_grad = encoder.positional_embedding_vlm.grad.clone()
    encoder.zero_grad(set_to_none=True)
    # Pure mesh descriptors exercise type checking without communication.
    mesh = {
        "dp": spmd.MeshAxis.of(2, 4),
        "cp": spmd.MeshAxis.of(2, 2),
        "tp": spmd.MeshAxis.of(2, 1),
    }
    activation = {"dp": spmd.V, "cp": spmd.I, "tp": spmd.I}
    with spmd.set_current_mesh(mesh, local_axes=("dp",)), typecheck(local=False):
        spmd.assert_type(
            encoder.positional_embedding_vlm,
            {"dp": spmd.R, "cp": spmd.I, "tp": spmd.I},
        )
        spmd.assert_type(rope.cache, {"dp": spmd.R, "cp": spmd.I, "tp": spmd.R})
        positions = encoder._get_pos_emb(4, 6, device)
        rope_positions = encoder._make_rope_positions(4, 6, device)
        permutation, _ = encoder._get_sparse_perm_and_slens(4, 6, device)
        spmd.assert_type(positions, activation)
        spmd.assert_type(rope_positions[permutation], activation)
        rope._reshape_cache(positions, rope_positions[permutation])
        restored = positions[permutation][torch.argsort(permutation)]
        spmd.assert_type(restored, activation)
        # Explicit local gradients avoid implying a distributed scalar reduction.
        restored.backward(2 * restored.detach())
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        encoder.positional_embedding_vlm.grad, expected_grad, rtol=0, atol=0
    )


def test_sparse_perm_matches_padded_window_order():
    """Window permutation matches raster order inside each window, window by window."""
    config = muse_spark_navit_encoder_config(
        latent_dim=32,
        num_heads=2,
        num_layers=1,
        patch_size=2,
        downsample_factor=2,
        sparse_attention_factor=2,
        pos_emb_grid_h=3,
        pos_emb_grid_w=4,
    )
    encoder = config.build()
    device = torch.device("cpu")

    for grid_h, grid_w in ((2, 4), (3, 4), (4, 6), (7, 5)):
        perm, slens = encoder._get_sparse_perm_and_slens(grid_h, grid_w, device)
        expected_perm = []
        expected_slens = []
        for row in range(0, grid_h, 3):
            row_end = min(row + 3, grid_h)
            for col in range(0, grid_w, 4):
                col_end = min(col + 4, grid_w)
                expected_slens.append((row_end - row) * (col_end - col))
                for r in range(row, row_end):
                    expected_perm.extend(range(r * grid_w + col, r * grid_w + col_end))
        assert slens == expected_slens
        if len(expected_slens) == 1:
            assert perm is None
        else:
            assert perm is not None
            torch.testing.assert_close(
                perm, torch.tensor(expected_perm, dtype=torch.long), rtol=0, atol=0
            )


class _RecordingAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.metadata: list[object] = []

    def forward(self, q, k, v, *, attention_metadata):
        self.metadata.append(attention_metadata)
        return v


def test_encoder_builds_vision_metadata_via_inner_attention_config():
    """An inner-attention override supplies the full and window metadata."""

    @dataclass(kw_only=True, slots=True)
    class _MetadataConfig(BidirectionalVarlenInnerAttention.Config):
        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ):
            assert padding_mask is None
            return (tuple(positions.tolist()), max_num_documents, max_context_length)

    config = muse_spark_navit_encoder_config(
        latent_dim=32,
        num_heads=2,
        num_layers=2,
        num_channels=1,
        mlp_hidden_dim=64,
        patch_size=2,
        patch_temporal=1,
        downsample_factor=2,
        sparse_attention_factor=2,
        pos_emb_grid_h=3,
        pos_emb_grid_w=3,
    )
    config.block.attn.inner_attention = _MetadataConfig()
    encoder = config.build()
    encoder.init_states()
    recorders = []
    for layer in encoder.layers.values():
        recorder = _RecordingAttention()
        layer.attn.inner_attention = recorder
        recorders.append(recorder)

    out = encoder(torch.zeros(24, 4), grid_thw=torch.tensor([[1, 4, 6]]))

    assert out.shape == (6, 128)
    assert recorders[0].metadata == [
        (
            tuple([*range(9), *range(9), *range(3), *range(3)]),
            4,
            9,
        )
    ]
    assert recorders[1].metadata == [(tuple(range(24)), 1, 24)]
