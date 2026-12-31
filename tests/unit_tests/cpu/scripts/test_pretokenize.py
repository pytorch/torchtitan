# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import grain.python as grain
import numpy as np
import pytest

from scripts import pretokenize
from torchtitan.components.data.dataset import DatasetConcatConfig, SingleDatasetConfig
from torchtitan.components.data.pretokenized import PretokenizedDatasetConfig
from torchtitan.components.data.sources import HuggingFaceRandomAccessSource
from torchtitan.components.data.text_datasets import ChatProcessor, DATASETS
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy
from torchtitan.components.tokenizer import HuggingFaceTokenizer

_TOKENIZER_PATH = "tests/assets/tokenizer"

# A chat dataset: `ChatProcessor` masks the labels of the user's turn.
CHAT_DATASET = SingleDatasetConfig(
    source=HuggingFaceRandomAccessSource.Config(
        path="json",
        split="train",
        load_dataset_kwargs={"data_files": "tests/assets/sft_test/data.json"},
    ),
    processor=ChatProcessor.Config(
        messages_fn=lambda sample: [
            {"role": "user", "content": sample["question"]},
            {"role": "assistant", "content": sample["answer"]},
        ]
    ),
    post_filters=(lambda sample: sample is not None,),
)


CONCATENATED_DATASET = DatasetConcatConfig(datasets=(CHAT_DATASET,))


def _policy(*, dp_rank: int, dp_world_size: int):
    return DatasetIterationPolicy(
        seed=0,
        shuffle=False,
        repeat=False,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        streaming_shuffle_buffer_size=1,
    )


def test_shards_hold_the_documents_training_tokenizes_on_the_fly(tmp_path):
    """Catches a script that drops BOS/EOS, shifts labels wrongly, or loses a document between shards."""
    num_shards = 2
    for shard_index in range(num_shards):
        pretokenize.main(
            [
                "--dataset=c4_test",
                f"--hf-assets-path={_TOKENIZER_PATH}",
                f"--output-prefix={tmp_path / 'c4_test'}",
                f"--num-shards={num_shards}",
                f"--shard-index={shard_index}",
            ]
        )

    # A context longer than every document: one sequence per document.
    context = DatasetBuildContext(
        tokenizer=HuggingFaceTokenizer.Config().build(tokenizer_path=_TOKENIZER_PATH),
        max_context_length=1_000_000,
        num_tokens_per_microbatch=1_000_000,
        read_options=grain.ReadOptions(num_threads=1, prefetch_buffer_size=1),
    )
    pretokenized = PretokenizedDatasetConfig(
        patterns=(str(tmp_path / "*.tokens.bin"),)
    ).build(
        context=context,
        dataset_iteration_policy=_policy(dp_rank=0, dp_world_size=1),
    )
    on_the_fly = [
        document
        for shard_index in range(num_shards)
        for document in DATASETS["c4_test"].build(
            context=context,
            dataset_iteration_policy=_policy(
                dp_rank=shard_index, dp_world_size=num_shards
            ),
        )
    ]

    assert len(pretokenized) == len(on_the_fly) == 2000
    for index, document in enumerate(on_the_fly):
        np.testing.assert_array_equal(pretokenized[index].input_ids, document.input_ids)
        np.testing.assert_array_equal(pretokenized[index].labels, document.labels)


def test_shard_index_outside_the_shards_raises(tmp_path):
    """Catches a job array that counts from 1: it would write an empty shard and skip shard 0."""
    with pytest.raises(SystemExit):
        pretokenize.main(
            [
                "--dataset=c4_test",
                f"--hf-assets-path={_TOKENIZER_PATH}",
                f"--output-prefix={tmp_path / 'c4_test'}",
                "--num-shards=2",
                "--shard-index=2",
            ]
        )


def test_composed_dataset_raises(tmp_path):
    """Catches a mix written as one dataset: without repeat it stops at its first exhausted child."""
    with pytest.raises(ValueError, match="must be a SingleDatasetConfig"):
        pretokenize.main(
            [
                f"--dataset={__name__}:CONCATENATED_DATASET",
                f"--hf-assets-path={_TOKENIZER_PATH}",
                f"--output-prefix={tmp_path / 'concatenated'}",
            ]
        )


def test_masked_labels_raise(tmp_path):
    """Catches a chat dataset written as plain text, which would train on the user's turns."""
    with pytest.raises(ValueError, match="masks or changes its labels"):
        pretokenize.main(
            [
                f"--dataset={__name__}:CHAT_DATASET",
                f"--hf-assets-path={_TOKENIZER_PATH}",
                f"--output-prefix={tmp_path / 'chat'}",
            ]
        )
