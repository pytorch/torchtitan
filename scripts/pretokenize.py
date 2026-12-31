# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tokenize a text dataset once and write it as pretokenized shards.

Run one process per shard to tokenize in parallel:

    python scripts/pretokenize.py --dataset c4 --hf-assets-path ./assets/hf/Llama-3.1-8B \
        --output-prefix /datasets/c4_llama3/c4 --num-shards 64 --shard-index 0

writes `/datasets/c4_llama3/c4-00000-of-00064.tokens.bin` and its
`.document_offsets.npy`. For a Hugging Face stream, pick a shard count that divides
the dataset's file count (1,024 for C4 `en`): otherwise each process reads every
file and keeps one document in `--num-shards`. Train on all shards with
`PretokenizedDatasetConfig(patterns=("/datasets/c4_llama3/*.tokens.bin",))`.
"""

import argparse
import importlib
import sys
from collections.abc import Iterator

import grain.python as grain
import numpy as np

from torchtitan.components.data import (
    DatasetBuildContext,
    DatasetIterationPolicy,
    SingleDatasetConfig,
    write_pretokenized,
)
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.tokenizer import BaseTokenizer, HuggingFaceTokenizer
from tqdm import tqdm


def tokenized_documents(
    *,
    dataset: SingleDatasetConfig,
    tokenizer: BaseTokenizer,
    shard_index: int,
    num_shards: int,
) -> Iterator[np.ndarray]:
    """Yield the tokens of each document of one shard of `dataset`, in dataset order.

    The dataset's own filters and processor run, so the tokens are the ones
    training on the fly would see, including BOS and EOS.
    """
    documents = dataset.build(
        context=DatasetBuildContext(
            tokenizer=tokenizer,
            # No length limit while writing: sequences are cut when the files are read.
            max_context_length=sys.maxsize,
            num_tokens_per_microbatch=sys.maxsize,
            read_options=grain.ReadOptions(),
        ),
        dataset_iteration_policy=DatasetIterationPolicy(
            seed=0,
            shuffle=False,
            repeat=False,
            dp_rank=shard_index,
            dp_world_size=num_shards,
            streaming_shuffle_buffer_size=1,
        ),
    )
    if isinstance(documents, grain.MapDataset):
        documents = documents.to_iter_dataset()

    # pyrefly: ignore [bad-context-manager]
    with tqdm(unit=" documents") as progress:
        for document_index, document in enumerate(documents):
            if not np.array_equal(document.labels[:-1], document.input_ids[1:]):
                raise ValueError(
                    "pretokenized files store plain text: each label must be the next "
                    f"input token, but document {document_index} of shard "
                    f"{shard_index} masks or changes its labels"
                )

            yield np.append(document.input_ids, document.labels[-1])
            progress.update()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset",
        required=True,
        help="A key of text_datasets.DATASETS such as c4, or module:attribute "
        "of your own SingleDatasetConfig.",
    )
    parser.add_argument(
        "--hf-assets-path", required=True, help="Folder with the tokenizer files."
    )
    parser.add_argument(
        "--output-prefix", required=True, help="Path prefix of the shard files."
    )
    parser.add_argument(
        "--num-shards", type=int, default=1, help="Split the dataset in this many."
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="The shard this process writes, counted from 0.",
    )
    args = parser.parse_args(argv)

    if not 0 <= args.shard_index < args.num_shards:
        parser.error(
            f"--shard-index {args.shard_index} is not one of the "
            f"{args.num_shards} shards, which count from 0"
        )

    module_name, colon, attribute = args.dataset.partition(":")
    dataset = (
        getattr(importlib.import_module(module_name), attribute)
        if colon
        else DATASETS[args.dataset]
    )
    if not isinstance(dataset, SingleDatasetConfig):
        raise ValueError(
            f"--dataset must be a SingleDatasetConfig, got {type(dataset).__name__}. "
            "Pretokenize each dataset on its own, then mix or concatenate the "
            "PretokenizedDatasetConfigs."
        )

    tokenizer = HuggingFaceTokenizer.Config().build(tokenizer_path=args.hf_assets_path)
    write_pretokenized(
        tokenized_documents(
            dataset=dataset,
            tokenizer=tokenizer,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
        ),
        output_prefix=(
            f"{args.output_prefix}-{args.shard_index:05d}-of-{args.num_shards:05d}"
        ),
    )


if __name__ == "__main__":
    main()
