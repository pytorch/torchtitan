# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Rollout metrics each rollout worker computes for the groups it runs."""

from collections import Counter, defaultdict

from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import Rollout, RolloutStatus


def compute_rollout_metrics(prefix: str, rollouts: list[Rollout]) -> list[m.Metric]:
    """Build rollout-derived metrics: lengths, truncation, reward breakdown, and each turn's own
    metrics (the generator's, and any the rollout worker adds; they keep their own keys, unprefixed).

    Args:
        prefix: Metric namespace (e.g. `"rollout"` or `"validation"`).
        rollouts: Rollouts to compute metrics for.
    """
    # Lengths, truncation, reward
    completion_lens = [
        len(rollout_turn.completion_token_ids)
        for rollout in rollouts
        for rollout_turn in rollout.turns
    ]
    prompt_lens = [
        rollout.turns[0].num_prompt_tokens for rollout in rollouts if rollout.turns
    ]
    total_lens = [
        rollout.turns[-1].num_prompt_tokens
        + len(rollout.turns[-1].completion_token_ids)
        for rollout in rollouts
        if rollout.turns
    ]

    truncated = [float(rollout.status.is_truncated()) for rollout in rollouts]
    rewards = [rollout.reward for rollout in rollouts if rollout.reward is not None]
    num_turns = [float(len(rollout.turns)) for rollout in rollouts]

    out: list[m.Metric] = [
        m.Metric(f"{prefix}/output_tokens", m.Mean.from_list(completion_lens)),
        m.Metric(f"{prefix}/output_tokens", m.Std.from_list(completion_lens)),
        m.Metric(f"{prefix}/output_tokens", m.Max.from_list(completion_lens)),
        m.Metric(f"{prefix}/response_length", m.Mean.from_list(completion_lens)),
        m.Metric(f"{prefix}/response_length", m.Max.from_list(completion_lens)),
        m.Metric(f"{prefix}/prompt_length", m.Mean.from_list(prompt_lens)),
        m.Metric(f"{prefix}/prompt_length", m.Max.from_list(prompt_lens)),
        m.Metric(f"{prefix}/total_length", m.Mean.from_list(total_lens)),
        m.Metric(f"{prefix}/total_length", m.Max.from_list(total_lens)),
        m.Metric(f"{prefix}/num_turns", m.Mean.from_list(num_turns)),
        m.Metric(f"{prefix}/num_turns", m.Max.from_list(num_turns)),
        m.Metric(f"{prefix}/truncation_rate", m.Mean.from_list(truncated)),
        m.Metric(f"{prefix}_reward", m.SummaryStats.from_list(rewards)),
    ]

    # Rate per rollout status, e.g. 2 ERROR_INFRA of 200 -> Mean(2, count=200)
    num_rollouts_by_status = Counter(rollout.status for rollout in rollouts)
    out.extend(
        m.Metric(
            f"{prefix}/status_rate/{status.value}",
            m.Mean(num_rollouts_by_status[status], count=len(rollouts)),
        )
        for status in RolloutStatus
        if status.is_terminal()
    )

    # One count per error type in `Rollout.logs["errors"]`, e.g. rollout/errors/TimeoutError.
    num_errors_by_type = Counter(
        error["type"]
        for rollout in rollouts
        for error in rollout.logs.get("errors", [])
    )
    out.extend(
        m.Metric(f"{prefix}/errors/{error_type}", m.Sum(count))
        for error_type, count in sorted(num_errors_by_type.items())
    )

    # Per-component reward breakdown
    values_by_name: dict[str, list[float]] = defaultdict(list)
    for rollout in rollouts:
        for name, value in rollout.reward_breakdown.items():
            values_by_name[name].append(float(value))
    out.extend(
        m.Metric(f"{prefix}_reward/component/{name}", m.Mean.from_list(values))
        for name, values in sorted(values_by_name.items())
    )

    # Each turn's own metrics: the generator's (latencies, output tokens), and any the rollout
    # worker adds (e.g. a reward's parts). They carry their own keys (e.g. "generator/...").
    # Fold across turns: group metrics outlive the rollouts (until the step is logged),
    # and every full GC walks them.
    out.extend(
        m.fold(
            metric
            for rollout in rollouts
            for rollout_turn in rollout.turns
            for metric in rollout_turn.metrics
        )
    )
    return out
