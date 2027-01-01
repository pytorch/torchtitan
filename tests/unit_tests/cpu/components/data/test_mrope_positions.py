# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mrope import get_mrope_positions
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.models.qwen3_5 import QWEN3_5_VISION_PROCESSOR_KWARGS

TEXT, IMAGE, VIDEO = 1, 9, 8


def _collator_positions(tokens, image_grids, video_grids=None, positions=None):
    # Qwen3.5's processor merges 2x2 patches into a token.
    collator = MultiModalCollator.__new__(MultiModalCollator)
    collator.vision_processor = VisionProcessor.Config(
        **QWEN3_5_VISION_PROCESSOR_KWARGS
    ).build()
    return collator._build_mrope_positions(
        torch.tensor(tokens),
        torch.tensor(image_grids),
        torch.tensor(video_grids) if video_grids else None,
        torch.tensor(positions) if positions else None,
        image_token_id=IMAGE,
        video_token_id=VIDEO,
    )


def test_matches_collator_for_one_document():
    # 3 text, a 1x4x6 image (1x2x3 tokens), 2 text, a 1x8x4 image (1x4x2 tokens),
    # 4 text.
    tokens = [TEXT] * 3 + [IMAGE] * 6 + [TEXT] * 2 + [IMAGE] * 8 + [TEXT] * 4

    positions = get_mrope_positions(len(tokens), [(3, (1, 2, 3)), (11, (1, 4, 2))])

    assert torch.equal(positions, _collator_positions(tokens, [(1, 4, 6), (1, 8, 4)]))


def test_collator_restarts_positions_per_packed_document():
    # Document 1: 2 text, a 1x4x4 image (1x2x2 tokens), 1 text. Document 2: 1 text,
    # a 2x4x4 video (2x2x2 tokens), 2 text.
    first = [TEXT] * 2 + [IMAGE] * 4 + [TEXT]
    second = [TEXT] + [VIDEO] * 8 + [TEXT] * 2

    positions = _collator_positions(
        first + second,
        [(1, 4, 4)],
        [(2, 4, 4)],
        positions=list(range(len(first))) + list(range(len(second))),
    )

    assert torch.equal(
        positions,
        torch.cat(
            [
                get_mrope_positions(7, [(2, (1, 2, 2))]),
                get_mrope_positions(11, [(1, (2, 2, 2))]),
            ]
        ),
    )


def test_collator_rejects_more_placeholder_runs_than_grids():
    # Two image runs, one grid: e.g. a raw image placeholder token in the text.
    tokens = [TEXT] + [IMAGE] * 6 + [TEXT] + [IMAGE] * 6

    with pytest.raises(
        ValueError, match="more image placeholder runs than image grids"
    ):
        _collator_positions(tokens, [(1, 4, 6)])


def test_collator_handles_adjacent_image_and_video_runs():
    # Image followed directly by video, and video followed directly by image.
    tokens = [TEXT] + [IMAGE] * 4 + [VIDEO] * 8 + [IMAGE] * 6 + [TEXT]

    positions = _collator_positions(
        tokens,
        [(1, 4, 4), (1, 4, 6)],
        [(2, 4, 4)],
    )

    assert torch.equal(
        positions,
        get_mrope_positions(
            len(tokens), [(1, (1, 2, 2)), (5, (2, 2, 2)), (13, (1, 2, 3))]
        ),
    )


def test_collator_handles_adjacent_vision_runs_across_packed_documents():
    # Document 1 ends with image tokens; document 2 starts with image tokens and
    # ends with video tokens; document 3 starts with video tokens.
    first = [TEXT] + [IMAGE] * 4
    second = [IMAGE] * 4 + [TEXT] + [VIDEO] * 8
    third = [VIDEO] * 8 + [TEXT]

    positions = _collator_positions(
        first + second + third,
        [(1, 4, 4), (1, 4, 4)],
        [(2, 4, 4), (2, 4, 4)],
        positions=(
            list(range(len(first))) + list(range(len(second))) + list(range(len(third)))
        ),
    )

    assert torch.equal(
        positions,
        torch.cat(
            [
                get_mrope_positions(len(first), [(1, (1, 2, 2))]),
                get_mrope_positions(len(second), [(0, (1, 2, 2)), (5, (2, 2, 2))]),
                get_mrope_positions(len(third), [(0, (2, 2, 2))]),
            ]
        ),
    )


def test_collator_handles_back_to_back_same_modality_runs():
    # Two consecutive image runs with no separator token between them.
    tokens = [TEXT] + [IMAGE] * 4 + [IMAGE] * 6 + [TEXT]

    positions = _collator_positions(tokens, [(1, 4, 4), (1, 4, 6)])

    assert torch.equal(
        positions,
        get_mrope_positions(len(tokens), [(1, (1, 2, 2)), (5, (1, 2, 3))]),
    )


def test_collator_rejects_mismatched_or_cross_document_placeholder_run():
    # Stray placeholder token shorter than the grid's merged token count.
    with pytest.raises(ValueError, match="Expected 4 contiguous image placeholder"):
        _collator_positions([TEXT, IMAGE, TEXT] + [IMAGE] * 4, [(1, 4, 4)])

    # A single grid's placeholder tokens cannot span a packed document boundary.
    with pytest.raises(ValueError, match="Expected 4 contiguous image placeholder"):
        _collator_positions(
            [TEXT, IMAGE, IMAGE, IMAGE, IMAGE, TEXT],
            [(1, 4, 4)],
            positions=[0, 1, 2, 0, 1, 2],
        )


def test_docstring_example():
    positions = get_mrope_positions(9, [(2, (1, 2, 3))])

    assert positions.T.tolist() == [
        [0, 1, 2, 2, 2, 2, 2, 2, 5],
        [0, 1, 2, 2, 2, 3, 3, 3, 5],
        [0, 1, 2, 3, 4, 2, 3, 4, 5],
    ]


def test_text_only_positions_repeat_the_token_index():
    positions = get_mrope_positions(5, [])

    assert torch.equal(positions, torch.arange(5).unsqueeze(1).expand(5, 3))


def test_rejects_an_image_past_the_sequence():
    with pytest.raises(ValueError, match="ends past"):
        get_mrope_positions(8, [(4, (1, 2, 3))])
