# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `torchtitan.rl.rollout.recorder`."""

from __future__ import annotations

import dataclasses
import json
import threading

import numpy as np
import pytest
from renderers import PlaceholderRange

from torchtitan.rl.rollout import Rollout, RolloutGroup, RolloutStatus, RolloutTurn

from torchtitan.rl.rollout.recorder import (
    KeepExtremeRewardsFilter,
    RolloutSampleRecorder,
)
from torchtitan.rl.rollout.types import PromptImage, RolloutTurnID


def _recorder(tmp_path, **config_kwargs) -> RolloutSampleRecorder:
    return RolloutSampleRecorder.Config(**config_kwargs).build(
        dump_dir=str(tmp_path), worker_rank=3
    )


def _turn(*, completion_logprobs: list[float], policy_version: int = 1) -> RolloutTurn:
    return RolloutTurn(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=np.array([1, 2, 3], dtype=np.int32),
        completion_token_ids=np.array([4, 5], dtype=np.int32),
        completion_logprobs=np.array(completion_logprobs, dtype=np.float32),
        min_policy_version=policy_version,
        prompt_messages=[{"role": "user", "content": "sort: b a c"}],
        completion_message={"role": "assistant", "content": "a b c"},
        env_messages=[{"role": "user", "content": "ok"}],
    )


def _group(group_idx: int, *, rewards: list[float | None]) -> RolloutGroup:
    group_id = group_idx
    return RolloutGroup(
        group_id=group_id,
        rollouts=[
            Rollout(
                group_id=group_id,
                rollout_id=s,
                status=RolloutStatus.COMPLETED,
                turns=[_turn(completion_logprobs=[-0.5, -1.5])],
                reward=reward,
                reward_breakdown={} if reward is None else {"correct": reward},
            )
            for s, reward in enumerate(rewards)
        ],
    )


def _close_and_read_lines(recorder: RolloutSampleRecorder, tmp_path) -> list[dict]:
    recorder.close()  # waits for the writer thread
    path = tmp_path / "rollout_samples.rank_3.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


# --- filter ---


def test_filter_picks_highest_and_lowest_per_group() -> None:
    # k=2: the two -1 (lowest) + the two 0.9 (highest); the unscored None is skipped.
    group = _group(0, rewards=[0.9, 0.9, 0.2, None, -0.3, -1.0, -1.0])
    picked = KeepExtremeRewardsFilter.Config(k=2).build()([group])
    assert sorted(r.reward for r in picked) == [-1.0, -1.0, 0.9, 0.9]


def test_filter_dedupes_small_groups() -> None:
    group = _group(0, rewards=[0.3, 0.7])
    assert len(KeepExtremeRewardsFilter.Config(k=1).build()([group])) == 2
    assert len(KeepExtremeRewardsFilter.Config(k=5).build()([group])) == 2  # no dups


def test_default_filter_logs_only_highest_and_lowest_per_group(tmp_path) -> None:
    recorder = _recorder(tmp_path)  # default filter: KeepExtremeRewardsFilter, k=1
    recorder.record(
        is_validation=False,
        rollout_groups=[_group(0, rewards=[0.1, 0.9, 0.5, 0.2])],
    )
    records = _close_and_read_lines(recorder, tmp_path)
    assert sorted(r["reward"] for r in records) == [0.1, 0.9]  # lowest + highest only
    assert all("step" not in record for record in records)  # training omits step


def test_keep_errors_records_every_failure_with_its_logs(tmp_path) -> None:
    group = _group(0, rewards=[0.1, 0.9, 0.5, 0.2])
    group.rollouts[0].status = RolloutStatus.ERROR  # also the lowest: recorded once
    group.rollouts[2].status = RolloutStatus.ERROR
    group.rollouts[2].logs = {"error": "agent timeout"}
    recorder = _recorder(
        tmp_path, filter=KeepExtremeRewardsFilter.Config(keep_errors=True)
    )
    recorder.record(is_validation=False, rollout_groups=[group])
    records = _close_and_read_lines(recorder, tmp_path)
    assert sorted(r["reward"] for r in records) == [0.1, 0.5, 0.9]
    assert [r["logs"] for r in records] == [{}, {}, {"error": "agent timeout"}]


def test_logs_all_groups_no_cap(tmp_path) -> None:
    recorder = _recorder(tmp_path)
    recorder.record(
        is_validation=False,
        rollout_groups=[_group(i, rewards=[0.1, 0.9]) for i in range(3)],
    )
    # default k=1 keeps both rollouts of each 2-rollout group; all 3 groups logged -> 6
    records = _close_and_read_lines(recorder, tmp_path)
    assert len(records) == 6
    assert all("step" not in record for record in records)  # training omits step


# --- record schema (the whole Rollout, dumped raw) ---


def test_record_dumps_the_rollout_minus_token_arrays(tmp_path) -> None:
    recorder = _recorder(tmp_path)
    recorder.record(is_validation=True, rollout_groups=[_group(0, rewards=[1.0])])

    (record,) = _close_and_read_lines(recorder, tmp_path)
    assert "step" not in record and record["is_validation"] is True
    assert record["group_id"] == 0
    assert record["rollout_id"] == 0
    assert record["status"] == "completed"
    assert record["reward"] == 1.0
    assert record["reward_breakdown"] == {"correct": 1.0}

    (turn,) = record["turns"]
    assert turn["turn_id"] == 0
    assert turn["min_policy_version"] == 1
    assert turn["completion_message"] == {"role": "assistant", "content": "a b c"}
    assert turn["env_messages"] == [{"role": "user", "content": "ok"}]
    # token-id / logprob arrays are large, so they are dropped unless opted in.
    assert "prompt_delta_token_ids" not in turn
    assert "completion_token_ids" not in turn
    assert "completion_logprobs" not in turn


def test_log_tensors_and_logprobs_opt_in(tmp_path) -> None:
    recorder = _recorder(tmp_path, log_tensors=True, log_logprobs=True)
    recorder.record(is_validation=False, rollout_groups=[_group(0, rewards=[1.0])])
    (turn,) = _close_and_read_lines(recorder, tmp_path)[0]["turns"]
    assert turn["prompt_prefix_len"] == 0
    assert turn["prompt_delta_token_ids"] == [1, 2, 3]
    assert turn["completion_token_ids"] == [4, 5]
    assert turn["completion_logprobs"] == [-0.5, -1.5]


def test_appends_across_calls(tmp_path) -> None:
    recorder = _recorder(tmp_path)
    recorder.record(is_validation=True, rollout_groups=[_group(0, rewards=[1.0])])
    recorder.record(is_validation=False, rollout_groups=[_group(0, rewards=[1.0])])
    validation_record, training_record = _close_and_read_lines(recorder, tmp_path)
    assert [validation_record["is_validation"], training_record["is_validation"]] == [
        True,
        False,
    ]
    assert "step" not in validation_record  # validation omits step
    assert "step" not in training_record  # training omits step


def test_record_does_not_wait_for_the_file_write(tmp_path) -> None:
    recorder = _recorder(tmp_path)
    write_may_finish = threading.Event()
    append = recorder._append

    def blocked_append(text: str) -> None:
        write_may_finish.wait(timeout=5)
        append(text)

    recorder._append = blocked_append
    recorder.record(is_validation=False, rollout_groups=[_group(0, rewards=[1.0])])
    # The write is still blocked.
    assert (tmp_path / "rollout_samples.rank_3.jsonl").read_text() == ""
    write_may_finish.set()
    (record,) = _close_and_read_lines(recorder, tmp_path)
    assert record["reward"] == 1.0


def test_record_after_close_drops_the_groups(tmp_path) -> None:
    # A group still running when `Rollouter.close` stops waiting finishes after its worker
    # closed the recorder.
    recorder = _recorder(tmp_path)
    recorder.record(is_validation=False, rollout_groups=[_group(0, rewards=[1.0])])
    recorder.close()
    recorder.record(is_validation=False, rollout_groups=[_group(1, rewards=[1.0])])
    path = tmp_path / "rollout_samples.rank_3.jsonl"
    (record,) = [json.loads(line) for line in path.read_text().splitlines()]
    assert record["group_id"] == 0


def test_filename_keeps_its_subdirectory(tmp_path) -> None:
    recorder = _recorder(tmp_path, filename="rollouts/samples.jsonl")
    recorder.record(is_validation=False, rollout_groups=[_group(0, rewards=[1.0])])
    recorder.close()
    path = tmp_path / "rollouts" / "samples.rank_3.jsonl"
    (record,) = [json.loads(line) for line in path.read_text().splitlines()]
    assert record["group_id"] == 0


# --- edge cases ---


def _record_one(tmp_path, rollout: Rollout) -> dict:
    """Record a single rollout (wrapped in a one-rollout group) and return its record."""
    recorder = _recorder(tmp_path)
    group = RolloutGroup(group_id=rollout.group_id, rollouts=[rollout])
    recorder.record(is_validation=False, rollout_groups=[group])
    (record,) = _close_and_read_lines(recorder, tmp_path)
    assert "step" not in record  # training omits step
    return record


def test_prompt_images_are_recorded_without_their_file_bytes(tmp_path) -> None:
    image = PromptImage(
        hash_value="k", source_path="a.png", grid_thw=(1, 4, 4), data=b"\xff\xd8"
    )
    turn = dataclasses.replace(
        _turn(completion_logprobs=[-0.5]),
        prompt_delta_images=(image,),
        prompt_delta_image_placeholders=(PlaceholderRange(offset=1, length=4),),
    )
    rollout = Rollout(
        group_id=0,
        rollout_id=0,
        status=RolloutStatus.COMPLETED,
        turns=[turn],
        reward=1.0,
    )

    [recorded] = _record_one(tmp_path, rollout)["turns"]

    assert recorded["prompt_delta_images"] == [
        {
            "hash_value": "k",
            "source_path": "a.png",
            "grid_thw": [1, 4, 4],
            "offset": 1,
            "length": 4,
        }
    ]


def test_empty_turns_rollout(tmp_path) -> None:
    # A rollout with no turns (e.g. its first prompt is too long): no turns, no crash.
    rollout = Rollout(
        group_id=0,
        rollout_id=0,
        status=RolloutStatus.FIRST_PROMPT_TOO_LONG,
        turns=[],
    )
    recorder = _recorder(
        tmp_path, filter=KeepExtremeRewardsFilter.Config(keep_errors=True)
    )
    recorder.record(
        is_validation=False,
        rollout_groups=[RolloutGroup(group_id=0, rollouts=[rollout])],
    )
    (record,) = _close_and_read_lines(recorder, tmp_path)
    assert record["turns"] == []
    assert record["reward"] is None


def test_turn_metrics_are_excluded_not_serialized(tmp_path) -> None:
    # Metric/MetricValue objects aren't JSON-serializable; they must be dropped, not crash.
    from torchtitan.rl.observability import metrics as m

    turn = _turn(completion_logprobs=[-0.5, -1.5])
    turn.metrics = [m.Metric("generator/queue_time_ms", m.Mean(2.0))]
    rollout = Rollout(
        group_id=0,
        rollout_id=0,
        status=RolloutStatus.COMPLETED,
        turns=[turn],
        reward=1.0,
    )
    record = _record_one(tmp_path, rollout)
    assert "metrics" not in record["turns"][0]


def test_none_policy_version_and_completion_message(tmp_path) -> None:
    turn = RolloutTurn(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=[1, 2],
        completion_token_ids=[],
        completion_logprobs=[],
        min_policy_version=None,
        completion_message=None,
    )
    rollout = Rollout(
        group_id=0,
        rollout_id=0,
        status=RolloutStatus.ERROR,
        turns=[turn],
        reward=0.0,
    )
    record = _record_one(tmp_path, rollout)
    assert record["turns"][0]["min_policy_version"] is None
    assert record["turns"][0]["completion_message"] is None


def test_encode_turn_covers_all_rollout_turn_fields(tmp_path) -> None:
    recorder = _recorder(tmp_path, log_tensors=True, log_logprobs=True)
    encoded = recorder._encode_turn(_turn(completion_logprobs=[-0.5, -1.5]))

    # rollout_id is flattened to turn_id; metrics is not JSON-serializable;
    # prompt_delta_image_placeholders is folded into each prompt_delta_images entry.
    dropped_or_flattened = {"metrics", "rollout_id", "prompt_delta_image_placeholders"}
    for field in dataclasses.fields(RolloutTurn):
        if field.name in dropped_or_flattened:
            continue
        assert (
            field.name in encoded
        ), f"RolloutTurn.{field.name} is not encoded by _encode_turn"

    assert "turn_id" in encoded  # rollout_id -> turn_id


def test_filter_k_zero_keeps_nothing() -> None:
    # ranked[-0:] is the whole list, so k=0 used to record every rollout.
    group = _group(0, rewards=[0.1, 0.5, 0.9])
    assert KeepExtremeRewardsFilter.Config(k=0).build()([group]) == []


def test_filter_rejects_negative_k() -> None:
    with pytest.raises(ValueError, match="k must be non-negative"):
        KeepExtremeRewardsFilter.Config(k=-1)
