# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import grain.python as grain
import numpy as np
import torch

from torchtitan.components.data.dataset import TextSequence
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy
from torchtitan.models.common.mtp import roll_mtp_sequence
from torchtitan_recipes.data import FixedLengthDocumentsConfig

ROW_LENGTH = 6
# Raw text documents with no BOS/EOS, as in the MLPerf reference's C4 stream.
# 22 tokens -> 3 full rows of 7 tokens (consecutive rows share one); the
# second document spans three rows and the last 4 tokens form a dropped
# partial row.
DOCUMENTS = (
    (1, 2, 3),
    (11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
    (21, 22, 23, 24, 25, 26, 27),
    (31, 32),
)
STREAM = np.concatenate([np.asarray(tokens) for tokens in DOCUMENTS])


@dataclass(frozen=True)
class _DocumentsConfig:
    """Documents as a text processor emits them: tokens[:-1] -> tokens[1:]."""

    documents: tuple[tuple[int, ...], ...]

    def build(self, *, context, dataset_iteration_policy) -> grain.MapDataset:
        del context, dataset_iteration_policy
        return grain.MapDataset.source(
            [
                TextSequence(
                    input_ids=np.asarray(tokens[:-1]), labels=np.asarray(tokens[1:])
                )
                for tokens in self.documents
            ]
        )


def _rows():
    context = DatasetBuildContext(
        tokenizer=None,
        max_context_length=ROW_LENGTH,
        num_tokens_per_microbatch=ROW_LENGTH,
        read_options=grain.ReadOptions(num_threads=1, prefetch_buffer_size=1),
    )
    policy = DatasetIterationPolicy(
        seed=0,
        shuffle=False,
        repeat=False,
        dp_rank=0,
        dp_world_size=1,
        streaming_shuffle_buffer_size=1,
        map_dataset_dp_sharding="contiguous",
    )
    return iter(
        FixedLengthDocumentsConfig(dataset=_DocumentsConfig(DOCUMENTS)).build(
            context=context, dataset_iteration_policy=policy
        )
    )


def test_rows_are_offset_views_of_one_token_stream():
    """As in the MLPerf reference, rows cut one stream of whole documents with
    no separator added: each row takes ROW_LENGTH + 1 tokens, consecutive rows
    share one, a document may span several rows, and the final partial row is
    dropped."""
    rows = list(_rows())
    assert len(rows) == 3, "22 tokens -> 3 full rows"
    for index, row in enumerate(rows):
        start = index * ROW_LENGTH
        np.testing.assert_array_equal(
            row.input_ids, STREAM[start : start + ROW_LENGTH], f"row {index} inputs"
        )
        np.testing.assert_array_equal(
            row.labels,
            STREAM[start + 1 : start + ROW_LENGTH + 1],
            f"row {index} labels",
        )


def test_seam_targets_and_mtp_inputs_come_from_the_documents():
    """At a seam the target after a document's last token is the next
    document's first token, and MTP's depth-1 input there is that token too
    (no BOS/EOS in between)."""
    row = next(_rows())
    seam = 2  # inputs[seam] = 3 is the first document's last token.
    assert row.input_ids[seam] == 3
    assert row.labels[seam] == 11, "last token of doc A -> first token of doc B"
    mtp_inputs = roll_mtp_sequence(
        torch.from_numpy(row.input_ids), shift=1, fill_value=-1
    )
    assert mtp_inputs[seam].item() == 11, "MTP depth-1 input at the seam"


def test_resume_skips_the_buffered_tokens():
    """The saved state is the parent's, which is past every buffered document,
    so a resumed iterator starts at the next unread document rather than inside
    the buffer (documented as inexact)."""
    rows = _rows()
    next(rows)  # buffers documents 0 and 1
    resumed = _rows()
    resumed.set_state(rows.get_state())
    first_unread = len(DOCUMENTS[0]) + len(DOCUMENTS[1])
    np.testing.assert_array_equal(
        next(resumed).input_ids, STREAM[first_unread : first_unread + ROW_LENGTH]
    )
