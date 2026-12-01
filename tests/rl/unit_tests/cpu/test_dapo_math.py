# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the DAPO-Math dataset, environment, and rubric."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
from datasets import Dataset

from torchtitan.rl.examples.dapo_math import (
    AIME2025Dataset,
    DapoMathDataset,
    DapoMathEnv,
    DapoMathSample,
    data as math_data,
    math_verify_pool,
    MathVerifyPool,
    MathVerifyResult,
    RewardMathVerify,
    score_math_response,
)
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import Rollout, RolloutStatus, RolloutTurn
from torchtitan.rl.rollout.types import RolloutTurnID


def _dapo_rows() -> list[dict]:
    return [
        {
            "source_prompt": [{"role": "user", "content": "problem 1"}],
            "prompt": "problem 1",
            "ground_truth": "34",
        },
        {
            "source_prompt": [{"role": "user", "content": "problem 2"}],
            "prompt": "problem 2",
            "ground_truth": "113",
        },
        {
            "source_prompt": [{"role": "user", "content": "problem 3"}],
            "prompt": "problem 3",
            "ground_truth": "7",
        },
    ]


def test_dapo_dataset_is_deterministic_and_resumable(monkeypatch) -> None:
    monkeypatch.setattr(math_data, "load_dataset", lambda *args, **kwargs: _dapo_rows())
    config = DapoMathDataset.Config(seed=7)
    first = config.build()
    second = config.build()
    assert [next(first) for _ in range(3)] == [next(second) for _ in range(3)]

    checkpoint = first.state_dict()
    expected = [next(first) for _ in range(3)]
    resumed = config.build()
    resumed.load_state_dict(checkpoint)
    assert [next(resumed) for _ in range(3)] == expected
    assert all(r"Answer: \boxed{" in sample.prompt for sample in expected)


@pytest.mark.parametrize("problems_per_subset", [1, 15])
def test_aime_dataset_combines_both_subsets(monkeypatch, problems_per_subset) -> None:
    def load_dataset(repo_id, subset, *, split):
        del repo_id, split
        answer = r"42^\circ" if subset == "AIME2025-I" else r"\boxed{42}"
        return Dataset.from_list(
            [
                {"question": f"{subset} question {i}", "answer": answer}
                for i in range(problems_per_subset)
            ]
        )

    monkeypatch.setattr(math_data, "load_dataset", load_dataset)
    dataset = AIME2025Dataset.Config(num_samples=2 * problems_per_subset).build()
    samples = [next(dataset) for _ in range(2 * problems_per_subset)]
    assert [sample.ground_truth for sample in samples] == (
        [r"42^\circ"] * problems_per_subset + [r"\boxed{42}"] * problems_per_subset
    )
    assert "AIME2025-I question" in samples[0].prompt
    assert "AIME2025-II question" in samples[problems_per_subset].prompt
    assert len({sample.prompt for sample in samples}) == 2 * problems_per_subset
    assert all(r"Answer: \boxed{" in sample.prompt for sample in samples)


def test_aime_dataset_restarts_after_configured_num_samples(monkeypatch) -> None:
    def load_dataset(repo_id, subset, *, split):
        del repo_id, split
        return Dataset.from_list([{"question": f"{subset} question", "answer": "42"}])

    monkeypatch.setattr(math_data, "load_dataset", load_dataset)
    dataset = AIME2025Dataset.Config(num_samples=1).build()
    first = next(dataset)
    assert next(dataset) == first


def test_env_is_single_turn() -> None:
    env = DapoMathEnv.Config().build(
        env_input=DapoMathSample(prompt="solve me", ground_truth="3"),
    )
    initial = asyncio.run(env.init())
    assert initial.init_prompt_messages == [{"role": "user", "content": "solve me"}]
    assert asyncio.run(env.step({"role": "assistant", "content": "Answer: 3"})).done


def _rollout(response: str) -> Rollout:
    return Rollout(
        group_id=0,
        rollout_id=0,
        status=RolloutStatus.COMPLETED,
        turns=[
            RolloutTurn(
                rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
                prompt_prefix_len=0,
                prompt_delta_token_ids=np.array([1], dtype=np.int32),
                completion_token_ids=np.array([2], dtype=np.int32),
                completion_logprobs=np.array([-0.1], dtype=np.float32),
                completion_message={"role": "assistant", "content": response},
            )
        ],
    )


def test_math_verifier_requires_a_boxed_answer() -> None:
    assert score_math_response(r"work\nAnswer: \boxed{34}", "34") == 1.0
    assert score_math_response(r"work\n\boxed{\frac{68}{2}}", "34") == 1.0
    assert score_math_response("work\nAnswer: $34$", "34") == 0.0
    assert score_math_response("work\nAnswer: 34", "34") == 0.0
    assert score_math_response("work mentions 34", "34") == 0.0


def test_math_verifier_parses_non_integer_gold_answers() -> None:
    assert score_math_response(r"\boxed{2\sqrt{3}}", r"2\sqrt{3}") == 1.0
    assert score_math_response(r"\boxed{2}", r"2\sqrt{3}") == 0.0
    assert score_math_response(r"\boxed{(1,2)}", "(1,2)") == 1.0
    assert score_math_response(r"\boxed{\frac{\pi}{4}}", r"\pi/4") == 1.0


def test_math_verifier_uses_the_last_boxed_answer() -> None:
    response = r"Work: \boxed{2003^{2002^{2001}}}" "\n" r"Answer: \boxed{34}"
    assert score_math_response(response, "34") == 1.0


def test_math_verifier_rejects_unboxed_large_intermediate_expression() -> None:
    response = r"Work: \[2003^{2002^{2001}}\]" "\n" r"Final: \[Answer: 009\]"
    assert score_math_response(response, "241") == 0.0


def test_math_verify_pool_matches_in_process_scores() -> None:
    pool = MathVerifyPool(num_processes=2, timeout_seconds=5.0)
    cases = [
        (r"work\nAnswer: \boxed{34}", "34"),
        (r"work\n\boxed{\frac{68}{2}}", "34"),
        (r"work\nAnswer: \boxed{35}", "34"),
        ("work\nAnswer: 34", "34"),
        (r"\boxed{2\sqrt{3}}", r"2\sqrt{3}"),
    ]

    async def score_all() -> list[MathVerifyResult]:
        return await asyncio.gather(*(pool.score(*case) for case in cases))

    assert asyncio.run(score_all()) == [
        MathVerifyResult(score=score_math_response(*case), status="scored")
        for case in cases
    ]


def test_reward_scores_a_hung_answer_zero_while_other_answers_finish() -> None:
    # sympy computes 2000**(2000**2000) in one C call that does not finish.
    reward = RewardMathVerify.Config(timeout_seconds=2.0, num_processes=2).build()
    sample = DapoMathSample(prompt="problem", ground_truth="34")
    finish_seconds = {}

    async def score_and_time(name: str, response: str) -> float:
        reward_value = await reward(_rollout(response), sample)
        finish_seconds[name] = time.monotonic() - start
        return reward_value

    async def score_all() -> list[float]:
        hung = score_and_time("hung", r"work\nAnswer: \boxed{2000^{2000^{2000}}}")
        normal = [
            score_and_time(f"normal_{i}", r"work\nAnswer: \boxed{34}") for i in range(4)
        ]
        return await asyncio.gather(hung, *normal)

    start = time.monotonic()
    assert asyncio.run(score_all()) == [0.0, 1.0, 1.0, 1.0, 1.0]
    # The 2 s timeout, plus up to 5 s to start the worker process.
    assert finish_seconds["hung"] < 2.0 + 5.0
    assert max(finish_seconds[f"normal_{i}"] for i in range(4)) < finish_seconds["hung"]


def test_math_verify_pool_replaces_a_killed_process() -> None:
    # One process, so the second score runs on its replacement.
    pool = MathVerifyPool(num_processes=1, timeout_seconds=1.0)
    assert asyncio.run(pool.score(r"\boxed{2000^{2000^{2000}}}", "34")) == (
        MathVerifyResult(score=0.0, status="timed_out")
    )
    assert asyncio.run(pool.score(r"\boxed{34}", "34")) == MathVerifyResult(
        score=1.0, status="scored"
    )


def test_math_verify_pool_reports_a_worker_death(monkeypatch, tmp_path) -> None:
    script = tmp_path / "dies.py"
    script.write_text(
        "import sys\nprint('ready', flush=True)\nsys.stdin.readline()\nsys.exit(7)\n"
    )
    monkeypatch.setattr(math_verify_pool, "__file__", str(script))
    pool = MathVerifyPool(num_processes=1, timeout_seconds=1.0)

    result = asyncio.run(pool.score(r"\boxed{34}", "34"))

    assert result == MathVerifyResult(score=0.0, status="worker_died")


def test_math_verify_pool_reports_invalid_worker_output(monkeypatch, tmp_path) -> None:
    script = tmp_path / "invalid_output.py"
    script.write_text(
        "import sys\nprint('ready', flush=True)\nsys.stdin.readline()\n"
        "print('not-a-score', flush=True)\nsys.stdin.read()\n"
    )
    monkeypatch.setattr(math_verify_pool, "__file__", str(script))
    pool = MathVerifyPool(num_processes=1, timeout_seconds=1.0)

    result = asyncio.run(pool.score(r"\boxed{34}", "34"))

    assert result == MathVerifyResult(score=0.0, status="invalid_output")


@pytest.mark.parametrize(
    "status, expected_values",
    [
        ("timed_out", (1.0, 0.0, 0.0)),
        ("worker_died", (0.0, 1.0, 0.0)),
        ("invalid_output", (0.0, 0.0, 1.0)),
    ],
)
def test_reward_records_math_verify_failures_as_metrics(
    monkeypatch, status, expected_values
) -> None:
    reward = RewardMathVerify.Config().build()

    async def score(*args, **kwargs) -> MathVerifyResult:
        del args, kwargs
        return MathVerifyResult(score=0.0, status=status)

    monkeypatch.setattr(reward._pool, "score", score)
    rollout = _rollout(r"\boxed{34}")
    sample = DapoMathSample(prompt="problem", ground_truth="34")

    assert asyncio.run(reward(rollout, sample)) == 0.0
    expected_keys = [
        "math_verify/timeouts",
        "math_verify/worker_deaths",
        "math_verify/invalid_outputs",
    ]
    for metric, expected_key, expected_value in zip(
        rollout.turns[-1].metrics, expected_keys, expected_values, strict=True
    ):
        assert metric.key == expected_key
        assert isinstance(metric.value, m.Sum)
        assert metric.value.value == expected_value


def test_math_verify_pool_raises_when_a_process_fails_to_start(
    monkeypatch, tmp_path
) -> None:
    # A process that prints something other than "ready" and keeps running.
    script = tmp_path / "noisy.py"
    script.write_text("import sys\nprint('noise', flush=True)\nsys.stdin.read()\n")
    monkeypatch.setattr(math_verify_pool, "__file__", str(script))
    pool = MathVerifyPool(num_processes=1, timeout_seconds=1.0)
    with pytest.raises(RuntimeError, match="noise"):
        asyncio.run(pool.score(r"\boxed{34}", "34"))


def test_reward_handles_equivalent_latex_and_units() -> None:
    reward = RewardMathVerify.Config().build()
    sample = DapoMathSample(prompt="problem", ground_truth=r"336^\circ")
    assert asyncio.run(reward(_rollout(r"work\nAnswer: \boxed{336}"), sample)) == 1.0
    assert asyncio.run(reward(_rollout(r"work\nAnswer: \boxed{335}"), sample)) == 0.0


def test_muse_spark_gb300_recipe_shards_sequences_in_the_trainer_only() -> None:
    from torchtitan.models.common.attention import (
        SlidingWindowVarlenInnerAttention,
        VarlenInnerAttention,
    )
    from torchtitan.models.common.attention.cp_attention import (
        UlyssesSlidingWindowVarlenInnerAttention,
        UlyssesVarlenInnerAttention,
    )
    from torchtitan_recipes.rl.dapo_math import (
        muse_spark_816b_a42b_dapo_math_gb300_config,
    )

    config = muse_spark_816b_a42b_dapo_math_gb300_config(
        hf_assets_path="assets", dapo_math_repo_id="dapo", aime2025_repo_id="aime"
    )

    def attention_windows(model, full_type, sliding_type):
        windows = []
        for layer in model.layers:
            inner = layer.attention.inner_attention
            assert type(inner) in (full_type, sliding_type)
            windows.append(
                inner.sliding_window_size if type(inner) is sliding_type else None
            )
        return windows

    # Every layer, sliding-window ones included, runs Ulysses CP in the trainer
    # and plain varlen attention in the generator, with the same windows.
    trainer_windows = attention_windows(
        config.trainer.model,
        UlyssesVarlenInnerAttention.Config,
        UlyssesSlidingWindowVarlenInnerAttention.Config,
    )
    generator_windows = attention_windows(
        config.generator.model,
        VarlenInnerAttention.Config,
        SlidingWindowVarlenInnerAttention.Config,
    )
    assert trainer_windows == generator_windows
    assert len(set(trainer_windows)) == 2
