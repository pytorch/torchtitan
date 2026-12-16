# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pretokenized text: the writer for its files, and a dataset that reads one sequence per index."""

import os
from array import array
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from torchtitan.components.data.dataset import (
    GrainDataset,
    SingleDatasetConfig,
    TextSequence,
)
from torchtitan.components.data.sources import _file_patterns_to_paths
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy
from torchtitan.config import Configurable

_TOKENS_SUFFIX = ".tokens.bin"
_DOCUMENT_OFFSETS_SUFFIX = ".document_offsets.npy"
_TOKEN_DTYPE = np.dtype("<u4")

# The sequence index keeps one 8-byte count per this many documents: 3 MB per rank
# for 365M documents. One count per document would be 3 GB.
_NUM_DOCUMENTS_PER_BLOCK = 1024


def write_pretokenized(documents: Iterable[np.ndarray], *, output_prefix: str) -> None:
    """Write tokenized documents as one shard that `PretokenizedDatasetConfig` reads.

    Args:
        documents: One 1-D array of token ids per document, with BOS and EOS if
            training uses them.
        output_prefix: Path of the shard without its two file suffixes.

    Example:

        write_pretokenized(
            [np.array([5, 6, 7]), np.array([8, 9])], output_prefix="/datasets/books/part0"
        )
        # /datasets/books/part0.tokens.bin             uint32:  5 6 7 8 9
        # /datasets/books/part0.document_offsets.npy   int64:   0 3 5
    """
    max_token = np.iinfo(_TOKEN_DTYPE).max
    document_offsets = array("q", [0])
    with open(output_prefix + _TOKENS_SUFFIX, "wb") as tokens_file:
        for tokens in documents:
            is_integer = np.issubdtype(tokens.dtype, np.integer)
            if tokens.ndim != 1 or (len(tokens) > 0 and not is_integer):
                raise ValueError(
                    f"document {len(document_offsets) - 1} must be a 1-D integer "
                    f"array, got shape {tokens.shape} and dtype {tokens.dtype}"
                )

            if len(tokens) > 0 and (tokens.min() < 0 or tokens.max() > max_token):
                raise ValueError(
                    f"document {len(document_offsets) - 1} has tokens from "
                    f"{tokens.min()} to {tokens.max()}, outside 0 to {max_token}"
                )

            tokens_file.write(tokens.astype(_TOKEN_DTYPE).tobytes())
            document_offsets.append(document_offsets[-1] + len(tokens))

    np.save(
        output_prefix + _DOCUMENT_OFFSETS_SUFFIX,
        np.frombuffer(document_offsets, dtype=np.int64),
    )


@dataclass(frozen=True, kw_only=True, slots=True)
class PretokenizedDatasetConfig:
    """Reads shards written by `write_pretokenized`, one sequence per index.

    A sequence is at most `max_context_length` inputs of one document. A longer
    document takes several indices, so the loader's shuffle spreads its sequences
    over the epoch.

    Example, `max_context_length=4`, two documents of 6 and 3 tokens:

        tokens:   [a0 a1 a2 a3 a4 a5 | b0 b1 b2]
        index 0:  input_ids a0 a1 a2 a3    labels a1 a2 a3 a4
        index 1:  input_ids a4             labels a5
        index 2:  input_ids b0 b1          labels b1 b2
    """

    patterns: tuple[str, ...]
    """Globs of the `.tokens.bin` files; each has its `.document_offsets.npy` next to it."""

    def build(
        self,
        *,
        context: DatasetBuildContext,
        dataset_iteration_policy: DatasetIterationPolicy,
    ) -> GrainDataset:
        # TODO(data-pretokenized-tokenizer): raise if the files were written with another
        # tokenizer than `context.tokenizer`. Today they train silently. It needs a tokenizer
        # name saved next to each shard, and `BaseTokenizer` has no name to save.
        return SingleDatasetConfig(
            source=_PretokenizedSequences.Config(
                patterns=self.patterns,
                max_sequence_tokens=context.max_context_length,
            ),
        ).build(context=context, dataset_iteration_policy=dataset_iteration_policy)


class _PretokenizedSequences(Configurable):
    """Random access to the sequences of the documents in pretokenized shards.

    Keeps one sequence count per block of documents and counts inside a block on
    each read. Example with blocks of 2 documents and `max_sequence_tokens=4`:

        inputs per document:      5  3 | 9  1
        sequences per document:   2  1 | 3  1
        first sequence of block:  0    | 3
        index 4 -> block 1 -> its first document, second sequence -> inputs 4 to 7
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        patterns: tuple[str, ...]
        max_sequence_tokens: int

    def __init__(self, config: Config) -> None:
        self._max_sequence_tokens = config.max_sequence_tokens
        self._tokens: list[np.ndarray] = []
        self._document_offsets: list[np.memmap] = []

        # A block is up to `_NUM_DOCUMENTS_PER_BLOCK` consecutive documents of one shard.
        num_sequences_per_block: list[int] = []
        first_block_of_shard = [0]

        for tokens_path in _file_patterns_to_paths(config.patterns):
            if not tokens_path.endswith(_TOKENS_SUFFIX):
                raise ValueError(
                    f"patterns must match only {_TOKENS_SUFFIX} files, got {tokens_path}"
                )

            # A shard without documents is an empty file, which cannot be memory-mapped.
            tokens = (
                np.memmap(tokens_path, dtype=_TOKEN_DTYPE, mode="r")
                if os.path.getsize(tokens_path)
                else np.empty(0, dtype=_TOKEN_DTYPE)
            )
            offsets_path = (
                tokens_path.removesuffix(_TOKENS_SUFFIX) + _DOCUMENT_OFFSETS_SUFFIX
            )
            document_offsets = np.load(offsets_path, mmap_mode="r")

            if document_offsets[0] != 0 or document_offsets[-1] != len(tokens):
                raise ValueError(
                    f"{offsets_path} spans tokens {document_offsets[0]} to "
                    f"{document_offsets[-1]}, but {tokens_path} holds {len(tokens)} tokens"
                )

            self._tokens.append(tokens)
            self._document_offsets.append(document_offsets)

            num_documents = len(document_offsets) - 1
            for first_document in range(0, num_documents, _NUM_DOCUMENTS_PER_BLOCK):
                num_sequences_per_document = self._num_sequences_per_document(
                    document_offsets=document_offsets, first_document=first_document
                )
                num_sequences_per_block.append(int(num_sequences_per_document.sum()))
            first_block_of_shard.append(len(num_sequences_per_block))

        self._first_block_of_shard = np.asarray(first_block_of_shard)
        self._first_sequence_of_block = np.concatenate(
            ([0], np.cumsum(num_sequences_per_block, dtype=np.int64))
        )

    def _num_sequences_per_document(
        self, *, document_offsets: np.memmap, first_document: int
    ) -> np.ndarray:
        """Return the sequence count of each document of the block that starts at `first_document`."""
        last_document = first_document + _NUM_DOCUMENTS_PER_BLOCK
        offsets = np.asarray(
            document_offsets[first_document : last_document + 1], dtype=np.int64
        )
        num_tokens_per_document = np.diff(offsets)

        if np.any(num_tokens_per_document < 0):
            document_in_block = int(np.argmax(num_tokens_per_document < 0))
            raise ValueError(
                f"{document_offsets.filename}: document "
                f"{first_document + document_in_block} starts at token "
                f"{offsets[document_in_block]} and ends at token "
                f"{offsets[document_in_block + 1]}"
            )

        # A document's last token is only a label, so it adds no input.
        num_inputs_per_document = np.maximum(num_tokens_per_document - 1, 0)
        return -(-num_inputs_per_document // self._max_sequence_tokens)

    def __len__(self) -> int:
        return int(self._first_sequence_of_block[-1])

    def __getitem__(self, index: int) -> TextSequence:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        # Find the block that holds the sequence, then the block's shard.
        block = (
            int(np.searchsorted(self._first_sequence_of_block, index, side="right")) - 1
        )
        shard = (
            int(np.searchsorted(self._first_block_of_shard, block, side="right")) - 1
        )
        document_offsets = self._document_offsets[shard]
        block_in_shard = block - int(self._first_block_of_shard[shard])
        first_document = block_in_shard * _NUM_DOCUMENTS_PER_BLOCK

        # Count the sequences of the block's documents to find the document.
        num_sequences_per_document = self._num_sequences_per_document(
            document_offsets=document_offsets, first_document=first_document
        )
        num_sequences_before_document = (
            np.cumsum(num_sequences_per_document) - num_sequences_per_document
        )
        index_in_block = index - int(self._first_sequence_of_block[block])
        document_in_block = (
            int(
                np.searchsorted(
                    num_sequences_before_document, index_in_block, side="right"
                )
            )
            - 1
        )
        document = first_document + document_in_block
        sequence_in_document = index_in_block - int(
            num_sequences_before_document[document_in_block]
        )

        # Read the sequence's inputs plus one token: the label of its last input.
        start = (
            int(document_offsets[document])
            + sequence_in_document * self._max_sequence_tokens
        )
        end = min(
            start + self._max_sequence_tokens + 1, int(document_offsets[document + 1])
        )
        tokens = np.asarray(self._tokens[shard][start:end], dtype=np.int64)
        return TextSequence(input_ids=tokens[:-1], labels=tokens[1:])
