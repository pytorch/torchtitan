# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for pretokenized shards, read one sequence per index."""

import grain.python as grain
import numpy as np
import pytest

from torchtitan.components.data.packing import FirstFitPackingConfig
from torchtitan.components.data.pretokenized import (
    PretokenizedDatasetConfig,
    write_pretokenized,
)
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy
from torchtitan.components.tokenizer import HuggingFaceTokenizer

_TOKENIZER_PATH = "tests/assets/tokenizer"


def _context(*, max_context_length: int, num_tokens_per_microbatch: int):
    return DatasetBuildContext(
        tokenizer=HuggingFaceTokenizer.Config().build(tokenizer_path=_TOKENIZER_PATH),
        max_context_length=max_context_length,
        num_tokens_per_microbatch=num_tokens_per_microbatch,
        read_options=grain.ReadOptions(num_threads=1, prefetch_buffer_size=1),
    )


def _policy(*, shuffle: bool, dp_rank: int = 0, dp_world_size: int = 1):
    return DatasetIterationPolicy(
        seed=42,
        shuffle=shuffle,
        repeat=False,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        streaming_shuffle_buffer_size=1,
    )


@pytest.mark.parametrize("max_context_length", [1, 4, 64])
def test_every_index_is_one_sequence_of_one_document(tmp_path, max_context_length):
    """Catches an off-by-one in the sequence index: wrong tokens, or a sequence across two documents."""
    rng = np.random.default_rng(0)
    # Shard 0 spans three index blocks and has empty and one-token documents.
    # Shard 1 has no documents. Shard 2 has documents of many sequences.
    num_tokens_per_shard = [rng.integers(0, 12, size=2500), [], [300, 1, 1000]]

    documents = []
    # Token ids above 2**31 fail if a reader treats the uint32 file as signed.
    next_token = 2**31
    for shard, num_tokens_per_document in enumerate(num_tokens_per_shard):
        shard_documents = []
        for num_tokens in num_tokens_per_document:
            shard_documents.append(np.arange(next_token, next_token + num_tokens))
            next_token += num_tokens

        write_pretokenized(shard_documents, output_prefix=str(tmp_path / f"{shard}"))
        documents += shard_documents

    expected = [
        (
            document[start : start + max_context_length],
            document[start + 1 :][:max_context_length],
        )
        for document in documents
        for start in range(0, len(document) - 1, max_context_length)
    ]

    sequences = PretokenizedDatasetConfig(
        patterns=(str(tmp_path / "*.tokens.bin"),)
    ).build(
        context=_context(
            max_context_length=max_context_length,
            num_tokens_per_microbatch=max_context_length,
        ),
        dataset_iteration_policy=_policy(shuffle=False),
    )

    assert len(sequences) == len(expected)
    for index, (input_ids, labels) in enumerate(expected):
        np.testing.assert_array_equal(
            sequences[index].input_ids, input_ids[: len(labels)]
        )
        np.testing.assert_array_equal(sequences[index].labels, labels)


def test_packed_rows_spread_a_long_document(tmp_path):
    """Catches a long document packed back to back, or inputs lost between DP ranks."""
    max_context_length = 16
    num_tokens_per_microbatch = 64
    long_document_token = 7
    num_long_document_sequences = 40

    rng = np.random.default_rng(0)
    documents = [
        np.full(num_tokens, 5) for num_tokens in rng.integers(8, 17, size=1500)
    ]
    documents.append(
        np.full(
            num_long_document_sequences * max_context_length + 1, long_document_token
        )
    )
    write_pretokenized(documents, output_prefix=str(tmp_path / "shard"))

    packed = FirstFitPackingConfig(
        dataset=PretokenizedDatasetConfig(patterns=(str(tmp_path / "*.tokens.bin"),))
    )
    context = _context(
        max_context_length=max_context_length,
        num_tokens_per_microbatch=num_tokens_per_microbatch,
    )

    # Two DP ranks, one epoch: every long-document input is emitted once, and
    # they land in many rows. One document per index would fill 10 rows in a row.
    num_long_document_inputs_per_row = [
        int((row.input_ids == long_document_token).sum())
        for dp_rank in range(2)
        for row in packed.build(
            context=context,
            dataset_iteration_policy=_policy(
                shuffle=True, dp_rank=dp_rank, dp_world_size=2
            ),
        )
    ]
    assert sum(num_long_document_inputs_per_row) == (
        num_long_document_sequences * max_context_length
    )
    assert sum(num_inputs > 0 for num_inputs in num_long_document_inputs_per_row) > 30


def test_bad_tokens_and_files_raise(tmp_path):
    """Catches silent garbage: wrapped token ids, or tokens read with another file's offsets."""
    with pytest.raises(ValueError, match="outside 0 to"):
        write_pretokenized(
            [np.array([3, -100])], output_prefix=str(tmp_path / "negative")
        )
    with pytest.raises(ValueError, match="must be a 1-D integer array"):
        write_pretokenized(
            [np.array([[3, 4, 5]])], output_prefix=str(tmp_path / "two_dimensions")
        )

    def build(pattern: str):
        return PretokenizedDatasetConfig(patterns=(pattern,)).build(
            context=_context(max_context_length=4, num_tokens_per_microbatch=4),
            dataset_iteration_policy=_policy(shuffle=False),
        )

    shard_folder = tmp_path / "shards"
    shard_folder.mkdir()
    write_pretokenized([np.array([3, 4, 5])], output_prefix=str(shard_folder / "shard"))
    with pytest.raises(ValueError, match="must match only .tokens.bin"):
        build(str(shard_folder / "*"))

    np.save(shard_folder / "shard.document_offsets.npy", np.array([0, 2]))
    with pytest.raises(ValueError, match="holds 3 tokens"):
        build(str(shard_folder / "*.tokens.bin"))

    np.save(shard_folder / "shard.document_offsets.npy", np.array([0, 2, 1, 3]))
    with pytest.raises(ValueError, match="document 1 starts at token 2 and ends"):
        build(str(shard_folder / "*.tokens.bin"))
