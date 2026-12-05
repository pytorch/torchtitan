# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Turn the release's SFT mix into chat rows for `torchtitan_recipes.looped_depth.qwen3_8`.

The mix comes from the release's own builder (https://github.com/jasontitus/loopedqwen,
`scripts/build_v3_dataset.py`, CPU only), which writes `sft_train_4k.jsonl`:

    python -m torchtitan.experiments.looped_depth.prepare_data --mix sft_train_4k.jsonl \
        --benchmark livecodebench_test6.jsonl --out assets/datasets/looped_depth
    # -> train.jsonl, validation.jsonl

Example row:

    {"prompt": "Sort ...", "reasoning": "Try ...", "answer": "def f(...)", "is_direct": false, ...}
    # -> {"messages": [{"role": "user", "content": "Sort ..."},
    #                  {"role": "assistant", "reasoning_content": "Try ...", "content": "def f(...)"}],
    #     "reasoning_effort": "low"}

`reasoning_effort` is "none" for direct answers (thinking off), else low, medium or xhigh in equal
thirds by prompt hash, as the release does when it trains from scratch.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

# 1% of prompts, by hash, are held out for validation.
_VALIDATION_PERCENT = 1
_EFFORTS = ("low", "medium", "xhigh")
# A training prompt that shares a run of this many words with a benchmark problem is dropped.
_OVERLAP_WORDS = 13


def prepare(mix: Path, benchmark: Path, out: Path) -> dict[str, int]:
    """Write `train.jsonl` and `validation.jsonl`; return row counts, including those dropped."""
    benchmark_ngrams = set()
    for line in benchmark.read_text().splitlines():
        benchmark_ngrams |= _ngrams(json.loads(line)["question_content"])

    out.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "validation": 0, "benchmark_overlap": 0}
    with open(out / "train.jsonl", "w") as train, open(
        out / "validation.jsonl", "w"
    ) as validation:
        for line in mix.read_text().splitlines():
            row = json.loads(line)
            if _ngrams(row["prompt"]) & benchmark_ngrams:
                counts["benchmark_overlap"] += 1
                continue

            digest = hashlib.sha256(row["prompt"].encode()).digest()
            assistant = {"role": "assistant", "content": row["answer"]}
            if row["is_direct"]:
                effort = "none"
            else:
                effort = _EFFORTS[int.from_bytes(digest[4:8]) % len(_EFFORTS)]
                assistant["reasoning_content"] = row["reasoning"]

            chat_row = {
                "messages": [{"role": "user", "content": row["prompt"]}, assistant],
                "reasoning_effort": effort,
            }

            split = (
                "validation"
                if int.from_bytes(digest[:4]) % 100 < _VALIDATION_PERCENT
                else "train"
            )
            (validation if split == "validation" else train).write(
                json.dumps(chat_row) + "\n"
            )
            counts[split] += 1
    return counts


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {
        tuple(words[i : i + _OVERLAP_WORDS])
        for i in range(len(words) - _OVERLAP_WORDS + 1)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--mix", type=Path, required=True, help="the builder's sft_train_4k.jsonl"
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        required=True,
        help="LiveCodeBench rows with `question_content`",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.mix, args.benchmark, args.out))


if __name__ == "__main__":
    main()
