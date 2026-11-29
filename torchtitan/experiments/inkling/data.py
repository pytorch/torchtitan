# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, replace

import grain.python as grain

from torchtitan.components.data import ConcatThenSplitPackingConfig, TextCollator
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy


@dataclass(frozen=True, kw_only=True, slots=True)
class InklingContextPackingConfig(ConcatThenSplitPackingConfig):
    """Pack one context at a time, independently of the microbatch token budget."""

    def build(
        self,
        *,
        context: DatasetBuildContext,
        dataset_iteration_policy: DatasetIterationPolicy,
    ) -> grain.IterDataset:
        return ConcatThenSplitPackingConfig.build(
            self,
            context=replace(
                context, num_tokens_per_microbatch=context.max_context_length
            ),
            dataset_iteration_policy=dataset_iteration_policy,
        )


class InklingContextCollator(TextCollator):
    """Collect independently packed context rows into a flat token microbatch."""

    @dataclass(kw_only=True, slots=True)
    class Config(TextCollator.Config):
        pass

    def num_rows_per_microbatch(self) -> int:
        return self._num_tokens_per_microbatch // self._max_context_length


def context_layout(
    contexts_per_microbatch: int,
) -> tuple[type[ConcatThenSplitPackingConfig], type[TextCollator.Config]]:
    if contexts_per_microbatch == 1:
        return ConcatThenSplitPackingConfig, TextCollator.Config
    return InklingContextPackingConfig, InklingContextCollator.Config
