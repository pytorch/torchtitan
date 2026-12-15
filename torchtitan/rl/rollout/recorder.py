# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Recorder that saves produced rollouts to disk (JSONL) for inspection and debugging."""

from __future__ import annotations

import json
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from torchtitan.config import Configurable
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.rollout import Rollout, RolloutGroup, RolloutTurn

logger = logging.getLogger(__name__)

# TODO(recorders): if a second recorder appears (e.g. an training_sample recorder), generalize to a list of
# recorders behind one interface, instead of bespoke per-type classes.


def _json_default(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _log_write_error(write_future: Future) -> None:
    error = write_future.exception()
    if error is not None:
        logger.error("Failed to write rollout samples", exc_info=error)


class KeepExtremeRewardsFilter(Configurable):
    """Keep the k highest- and k lowest-reward rollouts of each group (unscored skipped),
    plus every errored rollout with `keep_errors`.

    Example:

        # a group whose rollouts have rewards [0.9, 0.9, 0.2, None, -0.3, -1, -1]
        KeepExtremeRewardsFilter.Config(k=2).build()([group])
        # -> rollouts with rewards [-1, -1, 0.9, 0.9]   (None skipped)
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        k: int = 1
        """Rollouts to keep from each end (highest and lowest) of every group; 0 keeps none."""
        keep_errors: bool = False
        """Also keep every errored rollout, scored or not, so each failure is recorded
        with its `Rollout.logs`."""

        def __post_init__(self) -> None:
            if self.k < 0:
                raise ValueError(f"k must be non-negative, got {self.k}")

    def __init__(self, config: Config) -> None:
        self._k = config.k
        self._keep_errors = config.keep_errors

    @sl.log_trace_span("keep_extreme_rewards")
    def __call__(self, groups: list[RolloutGroup]) -> list[Rollout]:
        picked: list[Rollout] = []
        for group in groups:
            ranked = sorted(
                (rollout for rollout in group.rollouts if rollout.reward is not None),
                key=lambda rollout: rollout.reward,
            )
            k = self._k
            # small group (<= 2k): keep all, avoiding a highest/lowest overlap; else both ends.
            # Slice the top end by index: ranked[-k:] is the whole list when k == 0.
            top = ranked[len(ranked) - k :]
            kept = ranked if len(ranked) <= 2 * k else ranked[:k] + top
            picked.extend(kept)

            # TODO: save DROPPED rollouts so their drop reasons in `Rollout.logs` are inspectable
            #   (skipped today because they have no reward and aren't errors). Blocked: needs a
            #   broader config flag name than `keep_errors`.
            if self._keep_errors:
                kept_ids = {id(rollout) for rollout in kept}
                picked.extend(
                    rollout
                    for rollout in group.rollouts
                    if rollout.status.is_error() and id(rollout) not in kept_ids
                )
        return picked


class RolloutSampleRecorder(Configurable):
    """Append rollouts to a JSONL file for debugging and inspection.

    The filter selects which rollouts to record (default: highest + lowest reward per group);
    raw token / logprob arrays are recorded only when `Config.log_tensors` / `log_logprobs` opt in.
    Each rollout worker records the training and validation groups it runs to its own file, so
    rollouts never pass through the controller.

    Example:

        recorder = RolloutSampleRecorder.Config().build(dump_dir="outputs/rl", worker_rank=3)
        recorder.record(is_validation=False, rollout_groups=[group])
        recorder.close()
        # -> outputs/rl/rollout_samples.rank_3.jsonl, one JSON line per recorded rollout
        # Read every worker's rollouts with `cat outputs/rl/rollout_samples.rank_*.jsonl`.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        filter: KeepExtremeRewardsFilter.Config = field(
            default_factory=KeepExtremeRewardsFilter.Config
        )
        """Selects which rollouts to record. Each rollout worker builds its own and calls it with
        one group at a time, so a filter that keeps state across calls sees only its worker's
        groups."""
        filename: str = "rollout_samples.jsonl"
        """JSONL path under `dump_dir`, possibly in a subdirectory; each worker inserts its rank
        before the suffix, e.g. `rollout_samples.rank_3.jsonl`."""
        log_tensors: bool = False
        """Also record each turn's `prompt_prefix_len`, `prompt_delta_token_ids` and `completion_token_ids`;
        `RolloutTurn` shows how to rebuild the full prompt."""
        log_logprobs: bool = False
        """Also record the raw per-token completion logprob arrays per turn, plus the
        generator's top-k when `RequestSampling.num_topk_logprobs` > 0. The top-k adds 2 * k
        numbers per completion token next to its one logprob (65x the logprob dump at k = 32)."""

    def __init__(self, config: Config, *, dump_dir: str, worker_rank: int) -> None:
        self._filter = config.filter.build()
        self._log_tensors = config.log_tensors
        self._log_logprobs = config.log_logprobs
        path = Path(dump_dir) / config.filename
        self._path = path.with_name(f"{path.stem}.rank_{worker_rank}{path.suffix}")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # `record` runs on the rollout worker's event loop, so a writer thread does the file
        # I/O; one thread keeps the lines in call order. The file stays open: reopening
        # it per call is slow on a network filesystem (FUSE/NFS).
        self._file = self._path.open("a", encoding="utf-8")
        self._write_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rollout_recorder"
        )
        self._closed = False

    @sl.log_trace_span("rollout_record")
    def record(
        self,
        *,
        is_validation: bool,
        rollout_groups: list[RolloutGroup],
    ) -> None:
        """Queue the filtered rollouts for the JSONL, one JSON object per rollout.

        The rollouts are encoded here; the writer thread appends them to the file. After `close`,
        the groups are dropped with a warning: a group still running when `Rollouter.close` stops
        waiting (`run_group_drain_timeout_s`) can finish after its worker closed the recorder.
        """
        if self._closed:
            logger.warning(
                "Dropping %d rollout groups recorded after the recorder closed",
                len(rollout_groups),
            )
            return
        lines = []
        for rollout in self._filter(rollout_groups):
            record = {
                "is_validation": is_validation,
                **self._encode_rollout(rollout),
            }
            # Rollout messages can hold objects json.dumps can't serialize
            # natively, e.g. tool-calling results
            lines.append(json.dumps(record, default=_json_default) + "\n")
        write_future = self._write_executor.submit(self._append, "".join(lines))
        write_future.add_done_callback(_log_write_error)

    def _append(self, text: str) -> None:
        self._file.write(text)
        self._file.flush()

    def close(self) -> None:
        """Wait until every recorded rollout is in the file, then close it."""
        self._closed = True
        self._write_executor.shutdown(wait=True)
        self._file.close()

    def _encode_rollout(self, rollout: Rollout) -> dict:
        """One JSON object per rollout: its scalar fields + each turn (see `_encode_turn`)."""
        return {
            "group_id": rollout.group_id,
            "rollout_id": rollout.rollout_id,
            "status": rollout.status,
            "reward": rollout.reward,
            "reward_breakdown": rollout.reward_breakdown,
            "advantage": rollout.advantage,
            "logs": rollout.logs,
            "turns": [self._encode_turn(turn) for turn in rollout.turns],
        }

    def _encode_turn(self, turn: RolloutTurn) -> dict:
        """One JSON object per turn. The large token / logprob arrays are opt-in
        (`log_tensors` / `log_logprobs`)."""
        encoded = {
            "turn_id": turn.rollout_id.turn_id,
            "min_policy_version": turn.min_policy_version,
            "max_policy_version": turn.max_policy_version,
            "prompt_messages": turn.prompt_messages,
            "completion_message": turn.completion_message,
            "env_messages": turn.env_messages,
            "env_rewards": turn.env_rewards,
            # Without the file bytes, which JSON can't hold; each with its placeholder range.
            "prompt_delta_images": [
                {
                    **{
                        image_field.name: getattr(image, image_field.name)
                        for image_field in fields(image)
                        if image_field.name != "data"
                    },
                    "offset": placeholder.offset,
                    "length": placeholder.length,
                }
                for image, placeholder in zip(
                    turn.prompt_delta_images,
                    turn.prompt_delta_image_placeholders,
                    strict=True,
                )
            ],
        }
        if self._log_tensors:
            encoded["prompt_prefix_len"] = turn.prompt_prefix_len
            encoded["prompt_delta_token_ids"] = turn.prompt_delta_token_ids.tolist()
            encoded["completion_token_ids"] = turn.completion_token_ids.tolist()
        if self._log_logprobs:
            encoded["completion_logprobs"] = turn.completion_logprobs.tolist()
            # Null at k=0, so every dump keeps one schema.
            topk_token_ids = turn.completion_topk_token_ids
            topk_logprobs = turn.completion_topk_logprobs
            encoded["completion_topk_token_ids"] = (
                None if topk_token_ids is None else topk_token_ids.tolist()
            )
            encoded["completion_topk_logprobs"] = (
                None if topk_logprobs is None else topk_logprobs.tolist()
            )
        return encoded
