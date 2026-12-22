# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset defaults and wrappers shared by training recipes."""

import logging
from dataclasses import dataclass
from typing import Any

import grain.python as grain
import numpy as np

from torchtitan.components.data.dataset import DatasetConfig, TextSequence
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy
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
    """Cut the documents of ``dataset`` into rows of the model's maximum context length.

    Rows are built as Megatron's GPT dataset (the MLPerf DeepSeek-V3
    reference) builds them: the documents' full token sequences form one
    stream, and each row takes the next ``max_context_length + 1`` tokens,
    with inputs and labels offset by one. Consecutive rows share one token.
    No separator is added: the stream holds whatever tokens the processor
    emits, so the target across a seam and the multi-token-prediction input
    there come from the documents themselves (with ``TextProcessor``, its BOS
    and EOS when enabled). Each row is one document to the packer
    (``max_num_documents=1``): attention spans the whole row, as with the
    reference's attention mask left unreset. Wrap the unpacked source dataset
    of text sequences whose labels are their inputs shifted by one; the packer
    goes outside.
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
            dataset, row_length=context.max_context_length
        )


class _FixedLengthDocumentsIterDataset(grain.IterDataset):
    def __init__(self, parent: grain.IterDataset, *, row_length: int) -> None:
        super().__init__(parent)
        self._row_length = row_length

    def __iter__(self) -> grain.DatasetIterator:
        return _FixedLengthDocumentsIterator(
            iter(self._parent), row_length=self._row_length
        )


class _FixedLengthDocumentsIterator(grain.DatasetIterator):
    """Cut the stream of parent documents' tokens into rows.

    The state is the parent's state, which is past every buffered document, so
    resuming is not exact: it skips the buffered tokens not yet emitted.
    """

    def __init__(self, parent: grain.DatasetIterator, *, row_length: int) -> None:
        super().__init__(parent)
        self._row_length = row_length
        self._tokens: list[np.ndarray] = []
        self._num_tokens = 0

    def __next__(self) -> TextSequence:
        self._assert_not_closed()
        n = self._row_length
        while self._num_tokens < n + 1:
            sample = next(self._parent)
            # A document's full tokens: its inputs plus the final label.
            tokens = np.concatenate(
                [np.asarray(sample.input_ids), np.asarray(sample.labels)[-1:]]
            )
            self._tokens.append(tokens)
            self._num_tokens += len(tokens)
        tokens = np.concatenate(self._tokens)
        # The row's last token starts the next row, as in Megatron's samples.
        self._tokens = [tokens[n:]]
        self._num_tokens = len(tokens) - n
        # positions=None: the packer treats the whole sample as one document.
        return TextSequence(input_ids=tokens[:n], labels=tokens[1 : n + 1])

    def get_state(self) -> dict[str, Any]:
        return {"parent": self._parent.get_state()}

    def set_state(self, state: dict[str, Any]) -> None:
        self._parent.set_state(state["parent"])
        self._tokens, self._num_tokens = [], 0
