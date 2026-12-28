# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset defaults and wrappers shared by training recipes."""

import logging
import os
import struct
from dataclasses import dataclass
from typing import Any

import grain.python as grain
import numpy as np

from torchtitan.components.data.dataset import DatasetConfig, TextSequence
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy
from torchtitan.config import Configurable
from torchtitan.observability.logging import warn_once


logger = logging.getLogger(__name__)


def c4_document_capacity(num_tokens_per_microbatch: int) -> int:
    """Estimate C4 document capacity from the per-rank token budget."""
    warn_once(
        logger,
        "C4 document capacity is an estimate. Tune dataloader.max_num_documents "
        "for your workload to balance attention overhead and packing padding.",
    )
    # Estimate 16 document slots per 8K tokens, with at least 16 for short batches.
    return max(16, (num_tokens_per_microbatch + 511) // 512)


@dataclass(frozen=True, kw_only=True, slots=True)
class FixedLengthDocumentsConfig:
    """Join the documents of ``dataset`` into documents of the model's maximum context length.

    For long-context throughput recipes. C4 documents are a few hundred tokens,
    so packing them into a 64K-token row gives many short attention spans; here
    each row is one document and attention spans all of it, as in a
    long-context training run. The tokens are real text with the document
    boundaries removed: fine for throughput, not for convergence. Wrap the
    unpacked source dataset; the packer goes outside.
    """

    dataset: DatasetConfig

    def build(
        self,
        *,
        context: DatasetBuildContext,
        dataset_iteration_policy: DatasetIterationPolicy,
    ) -> grain.IterDataset:
        dataset = self.dataset.build(
            context=context, dataset_iteration_policy=dataset_iteration_policy
        )
        if isinstance(dataset, grain.MapDataset):
            dataset = dataset.to_iter_dataset(read_options=context.read_options)
        return _FixedLengthDocumentsIterDataset(
            dataset, document_length=context.max_context_length
        )


class _FixedLengthDocumentsIterDataset(grain.IterDataset):
    def __init__(self, parent: grain.IterDataset, *, document_length: int) -> None:
        super().__init__(parent)
        self._document_length = document_length

    def __iter__(self) -> grain.DatasetIterator:
        return _FixedLengthDocumentsIterator(
            iter(self._parent), document_length=self._document_length
        )


class _FixedLengthDocumentsIterator(grain.DatasetIterator):
    """Concatenate parent documents and cut them into fixed-length documents.

    The state is the parent's state, which is past every buffered document, so
    resuming is not exact: it skips the buffered tokens not yet emitted.
    """

    def __init__(self, parent: grain.DatasetIterator, *, document_length: int) -> None:
        super().__init__(parent)
        self._document_length = document_length
        self._input_ids: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []
        self._num_tokens = 0

    def __next__(self) -> TextSequence:
        self._assert_not_closed()
        while self._num_tokens < self._document_length:
            sample = next(self._parent)
            self._input_ids.append(np.asarray(sample.input_ids))
            self._labels.append(np.asarray(sample.labels))
            self._num_tokens += len(sample.input_ids)
        input_ids = np.concatenate(self._input_ids)
        labels = np.concatenate(self._labels)
        n = self._document_length
        # Keep the remainder for the next document.
        self._input_ids, self._labels = [input_ids[n:]], [labels[n:]]
        self._num_tokens = len(input_ids) - n
        # positions=None: the packer treats the whole sample as one document.
        return TextSequence(input_ids=input_ids[:n], labels=labels[:n])

    def get_state(self) -> dict[str, Any]:
        return {"parent": self._parent.get_state()}

    def set_state(self, state: dict[str, Any]) -> None:
        self._parent.set_state(state["parent"])
        self._input_ids, self._labels, self._num_tokens = [], [], 0


class PretokenizedWindowSource(Configurable):
    """Fixed-length token windows of a pre-tokenized corpus, in a seeded order.

    Reads ``<path_prefix>.bin`` (every document's int32 tokens, back to back)
    and ``<path_prefix>.idx`` (each document's length and byte offset; the
    format calls them sequences): the indexed format written by Megatron-Core's
    data preprocessing and published with the MLPerf C4 dataset. The documents
    are shuffled into one token stream, the stream is cut every
    ``sequence_length`` tokens into windows of ``sequence_length + 1`` tokens
    (the last token of a window starts the next), and the windows are shuffled. Row ``i`` is the ``i``-th shuffled
    window as inputs and labels offset by one, with no separator added between
    documents.

    Both shuffles draw from one ``numpy.random.RandomState(seed)``, as
    Megatron-Core's ``GPTDataset`` builds a single epoch: a Megatron run with
    that ``random_seed`` reads the same rows when it requests at most one pass
    over the corpus. Requesting more makes Megatron build a multi-pass order,
    which changes the order from the first row; this source is always one
    pass, and a loader that repeats it replays the same order.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        path_prefix: str
        """Path of the ``.bin`` and ``.idx`` files without the suffix."""
        seed: int
        """Seed of the document and window shuffles."""
        sequence_length: int
        """Input tokens per window."""

        def __post_init__(self) -> None:
            # Megatron-Core's sample index requires more than one token.
            if self.sequence_length < 2:
                raise ValueError(
                    f"sequence_length must be at least 2, got {self.sequence_length}"
                )
            if not 0 <= self.seed < 2**32:
                raise ValueError(f"seed must be in [0, 2**32), got {self.seed}")

    def __init__(self, config: Config) -> None:
        index_path = f"{config.path_prefix}.idx"
        header = struct.Struct("<9sQBQQ")
        with open(index_path, "rb") as file:
            magic, version, dtype_code, num_documents, _ = header.unpack(
                file.read(header.size)
            )
        # dtype code 4 is int32 in the indexed format.
        if (magic, version, dtype_code) != (b"MMIDIDX\x00\x00", 1, 4):
            raise ValueError(
                f"{index_path} is not a version-1 indexed file of int32 tokens"
            )
        # Read the per-document arrays once, and read tokens with positioned
        # reads. Copying from a memory map can hold the GIL while a page fault
        # waits on storage, which stalls the training thread behind the
        # loader's read threads; os.preadv releases the GIL while it waits.
        self._lengths = np.fromfile(
            index_path, np.int32, count=num_documents, offset=header.size
        )
        self._byte_offsets = np.fromfile(
            index_path,
            np.int64,
            count=num_documents,
            offset=header.size + self._lengths.nbytes,
        )
        if len(self._byte_offsets) != num_documents:
            raise ValueError(f"{index_path} is shorter than its header says")

        # Draw in GPTDataset's order: documents, then windows.
        rng = np.random.RandomState(config.seed)
        self._documents = np.arange(num_documents, dtype=np.int32)
        rng.shuffle(self._documents)
        # Window w starts at stream token w * sequence_length; locate it as
        # (position in the shuffled documents, offset in that document).
        document_starts = np.zeros(num_documents + 1, dtype=np.int64)
        np.cumsum(self._lengths[self._documents], out=document_starts[1:])
        num_windows = (int(document_starts[-1]) - 1) // config.sequence_length
        if num_windows == 0:
            raise ValueError(
                f"{config.path_prefix} holds fewer than sequence_length + 1 tokens"
            )
        window_starts = (
            np.arange(num_windows + 1, dtype=np.int64) * config.sequence_length
        )
        positions = np.searchsorted(document_starts, window_starts, side="right") - 1
        self._window_positions = positions.astype(np.int32)
        self._window_offsets = (window_starts - document_starts[positions]).astype(
            np.int32
        )
        self._window_order = np.arange(num_windows, dtype=np.uint32)
        rng.shuffle(self._window_order)
        self._sequence_length = config.sequence_length
        self._tokens = open(f"{config.path_prefix}.bin", "rb", buffering=0)

    def __len__(self) -> int:
        return len(self._window_order)

    def __getitem__(self, index: int) -> TextSequence:
        window = int(self._window_order[index])
        first = int(self._window_positions[window])
        offset = int(self._window_offsets[window])
        # The next window's start is this window's last token.
        last = int(self._window_positions[window + 1])
        end = int(self._window_offsets[window + 1])
        tokens = np.empty(self._sequence_length + 1, dtype=np.int32)
        filled = 0
        for position in range(first, last + 1):
            document = int(self._documents[position])
            begin = offset if position == first else 0
            stop = end + 1 if position == last else int(self._lengths[document])
            piece = tokens[filled : filled + stop - begin]
            assert len(piece) == stop - begin
            byte_offset = int(self._byte_offsets[document]) + begin * tokens.itemsize
            read = os.preadv(self._tokens.fileno(), [piece.data], byte_offset)
            if read != piece.nbytes:
                raise OSError(
                    f"{self._tokens.name}: read {read} of {piece.nbytes} bytes "
                    f"at byte {byte_offset}"
                )
            filled += len(piece)
        assert filled == len(tokens)
        tokens = tokens.astype(np.int64)
        return TextSequence(input_ids=tokens[:-1], labels=tokens[1:])
