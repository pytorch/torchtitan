# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import struct

import numpy as np

from torchtitan_recipes.data import PretokenizedWindowSource


def test_pretokenized_window_source_matches_megatron_order(tmp_path) -> None:
    """Rows match Megatron-Core's GPTDataset for the same corpus and seed.

    The expected rows come from Megatron-Core's own index builder (commit
    99a1081, the MLPerf DeepSeek-V3 data preparation) on this corpus with
    random_seed 0 and sequence_length 4. They cover a window spanning three
    documents and consecutive windows sharing a token.
    """
    documents = [[1, 2, 3], [4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14]]
    lengths = np.array([len(d) for d in documents], dtype=np.int32)
    byte_offsets = np.concatenate([[0], np.cumsum(lengths[:-1]) * 4]).astype(np.int64)
    with open(tmp_path / "c4.idx", "wb") as file:
        file.write(struct.pack("<9sQBQQ", b"MMIDIDX\x00\x00", 1, 4, 4, 5))
        file.write(lengths.tobytes() + byte_offsets.tobytes())
        file.write(np.arange(5, dtype=np.int64).tobytes())
    np.array(sum(documents, []), dtype=np.int32).tofile(tmp_path / "c4.bin")

    source = PretokenizedWindowSource.Config(
        path_prefix=str(tmp_path / "c4"), seed=0, sequence_length=4
    ).build()

    expected = [[6, 7, 8, 9, 10], [14, 4, 5, 1, 2], [10, 11, 12, 13, 14]]
    assert len(source) == len(expected)
    for index, tokens in enumerate(expected):
        row = source[index]
        assert row.input_ids.tolist() == tokens[:-1], index
        assert row.labels.tolist() == tokens[1:], index
