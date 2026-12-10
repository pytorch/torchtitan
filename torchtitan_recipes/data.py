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
