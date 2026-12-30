# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compare majority-label and human-vote calibration for GS1 and Jev decisions."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModel

from torchtitan_recipes.decision.evaluate import letter_logits, load_letter_model
from torchtitan_recipes.decision.prepare_data import render

CRITERIA = {
    "e": "The premise entails the hypothesis.",
    "n": "The premise leaves the hypothesis undetermined.",
    "c": "The premise contradicts the hypothesis.",
}


def decision_rows(path):
    rng = random.Random(42)
    for line in path.read_text().splitlines():
        item = json.loads(line)
        premise = item["example"]["premise"]
        question = {
            "type": "choice",
            "instructions": "Given the premise, classify this hypothesis: "
            + item["example"]["hypothesis"],
            "criteria": CRITERIA,
        }
        row = render(premise, {**question, "label": item["majority_label"]}, rng)
        votes = [item["label_counter"].get(key, 0) for key in row["keys"]]
        # Group repeated SNLI captions from the same source image in one split.
        image_id = item["uid"].split(".jpg#")[0]
        calibration = (
            int.from_bytes(hashlib.sha256(image_id.encode()).digest()[:4], "big") % 5
            == 0
        )
        yield row, question, votes, calibration


def compare_calibration(logits, votes, gold, calibration):
    if not calibration.any() or calibration.all():
        raise ValueError("Both calibration and held-out questions are required")
    if not logits.isfinite().all():
        raise ValueError("Every candidate must have a finite log score")
    targets = votes / votes.sum(-1, keepdim=True)
    grid = [math.exp(i / 20) for i in range(-40, 61)]
    fit_logits = logits[calibration]
    fit_logps = torch.stack([(fit_logits / t).log_softmax(-1) for t in grid])
    temperatures = {"unscaled": 1.0}
    for name, fit_targets in (
        ("majority", torch.nn.functional.one_hot(gold[calibration], logits.size(-1))),
        ("votes", targets[calibration]),
    ):
        losses = -(fit_targets * fit_logps).sum(-1).mean(-1)
        temperatures[name] = grid[int(losses.argmin())]

    report = {}
    for name, temperature in temperatures.items():
        logp = (logits[~calibration] / temperature).log_softmax(-1)
        p = logp.exp()
        q = targets[~calibration]
        report[name] = {
            "temperature": temperature,
            "annotator_nll": -(q * logp).sum(-1).mean().item(),
            "expected_brier": (1 + (p.square() - 2 * p * q).sum(-1)).mean().item(),
        }
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Original chaosNLI_snli.jsonl")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--gs1", type=Path, help="Trusted local native GS1 model directory"
    )
    source.add_argument(
        "--hf-assets", help="Qwen3-1.7B-Base assets used by the Jev recipe"
    )
    parser.add_argument("--checkpoint", help="TorchTitan Jev HF export directory")
    args = parser.parse_args()
    if args.gs1 and args.checkpoint:
        parser.error("--checkpoint requires --hf-assets")
    rows, questions, votes, calibration = zip(*decision_rows(args.data))
    if args.gs1:
        model = (
            AutoModel.from_pretrained(
                args.gs1, trust_remote_code=True, local_files_only=True
            )
            .cuda()
            .eval()
        )
        logits = []
        for row, question in zip(rows, questions, strict=True):
            result = model.decide(state=row["state"], questions={"nli": question})
            probs = result["answers"]["nli"]["probabilities"]
            logits.append(
                torch.tensor([probs[k] for k in row["keys"]], dtype=torch.float64).log()
            )
    else:
        model, tokenizer = load_letter_model(args.hf_assets, args.checkpoint)
        logits = letter_logits(model, tokenizer, list(rows))
    scores = compare_calibration(
        torch.stack(logits).double(),
        torch.tensor(votes, dtype=torch.float64),
        torch.tensor([r["gold"] for r in rows]),
        torch.tensor(calibration),
    )
    print(
        json.dumps(
            {
                "calibration": sum(calibration),
                "held_out": len(rows) - sum(calibration),
                **scores,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
