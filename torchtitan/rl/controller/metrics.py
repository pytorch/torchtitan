# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Metric helpers for the async RL loop to keep the loop functions free of metric computations."""

# TODO(async-rl): revisit this module's path/name — not observability/metrics (that is public API),
# but components/ may not be the right home either.

import contextlib
import logging
import time
from collections import Counter, defaultdict

from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import Rollout, RolloutStatus

logger = logging.getLogger(__name__)


class MetricsTimer:
    """Times named code spans; flush() drains them into Mean metrics, then resets.

    Example:
        metric_timer = MetricsTimer()
        with metric_timer.record("timing/step/total"):
            for _ in range(num_microbatches):
                with metric_timer.record("timing/step/forward_backward"):
                    ...
        time_metrics = metric_timer.flush()
        # -> [Metric("timing/step/total", Mean(...)),
        #     Metric("timing/step/forward_backward", Mean(...))]   # mean over num_microbatches
    """

    def __init__(self) -> None:
        self.durations: dict[str, list[float]] = defaultdict(list)

    @contextlib.contextmanager
    def record(self, key: str):
        # TODO(async-rl): consider asynccontextmanager if span entry/exit ever needs async work; this
        # sync manager still measures awaited blocks correctly.
        start = time.perf_counter()
        try:
            yield
        finally:
            self.durations[key].append(time.perf_counter() - start)

    def flush(self) -> list[m.Metric]:
        """Return one Mean metric per recorded span, then reset so the timer can be reused."""
        durations = self.durations
        self.durations = defaultdict(list)
        return [
            m.Metric(key, m.Mean.from_list(values)) for key, values in durations.items()
        ]


def combine_microbatch_metrics(
    microbatch_metrics: list[dict[str, float]],
) -> dict[str, float]:
    """Combine per-microbatch loss metrics over the grad-accumulation: mean/frac keys are pre-normalized
    by num_global_valid_tokens so summing them reconstructs the global value. For keys ending in "max",
    the max value is taken.

    Example:
        # already normalized by num_global_valid_tokens
        combine_microbatch_metrics([{"loss/ratio_clipped_frac": 0.1, "x/max": 2.0},
                                    {"loss/ratio_clipped_frac": 0.2, "x/max": 5.0}])
        # output
        # -> {"loss/ratio_clipped_frac": 0.3, "x/max": 5.0}
    """
    combined: dict[str, float] = {}
    for microbatch in microbatch_metrics:
        for key, value in microbatch.items():
            if key not in combined:
                combined[key] = value
            elif key.endswith("/max"):
                combined[key] = max(combined[key], value)
            elif key.endswith(("/mean", "_mean", "/frac", "_frac")):
                combined[key] += value
    return combined


def compute_perf_ratio_metrics(
    *, num_global_valid_tokens: int, time_metrics: list[m.Metric]
) -> list[m.Metric]:
    """Trainer-side timing ratios from the flushed step timers. A ratio is emitted only if every span
    it needs was recorded this step (no fallback zeros)."""
    # Each span is recorded once/step; Mean.from_list stores the summed seconds in `.value`.
    # Front-load each span's seconds into a short name (None if it was not recorded this step).
    seconds = {
        metric.key: metric.value.value
        for metric in time_metrics
        if isinstance(metric.value, m.Mean)
    }
    step_s = seconds.get("timing/step/total")
    wait_s = seconds.get("timing/step/wait_for_training_batch")
    fwd_bwd_s = seconds.get("timing/step/forward_backward")
    optimizer_s = seconds.get("timing/step/optimizer")

    # How long the trainer waited for the push and for the background pull.
    # The push runs inline, so its wait is the whole push; the pull's wait is only the part
    # that forward/backward didn't hide.
    blocking_trainer_push_s = seconds.get(
        "timing/step/blocking_trainer_push_model_state_dict"
    )
    blocking_generator_pull_s = seconds.get(
        "timing/step/blocking_generator_pull_model_state_dict"
    )

    if not step_s:  # no step wall-clock -> no denominator to derive ratios from
        return []

    out: list[m.Metric] = []

    def _add_metric(key: str, value: float) -> None:
        out.append(m.Metric(key, m.NoReduce(value)))

    # Throughput over the whole step (includes the idle wait for the next batch).
    _add_metric(
        "perf/trainer/tokens_per_second_full_step", num_global_valid_tokens / step_s
    )

    # Each span's share of the step wall-clock (skip a span that was not recorded).
    if wait_s is not None:
        _add_metric("perf/trainer/step_time_ratio/batch", wait_s / step_s)
    if blocking_trainer_push_s is not None:
        _add_metric(
            "perf/trainer/step_time_ratio/blocking_trainer_push_model_state_dict",
            blocking_trainer_push_s / step_s,
        )
    if blocking_generator_pull_s is not None:
        _add_metric(
            "perf/trainer/step_time_ratio/blocking_generator_pull_model_state_dict",
            blocking_generator_pull_s / step_s,
        )

    # Compute = forward/backward + optimizer: its share of the step, and its idle-free throughput.
    if fwd_bwd_s is not None and optimizer_s is not None:
        compute_s = fwd_bwd_s + optimizer_s
        _add_metric("perf/trainer/step_time_ratio/fwd_bwd", compute_s / step_s)
        if compute_s:
            _add_metric(
                "perf/trainer/tokens_per_second_fwd_bwd",
                num_global_valid_tokens / compute_s,
            )

    # Step time the measured spans don't cover -- only when every span is present, else it misleads.
    if None not in (
        wait_s,
        fwd_bwd_s,
        optimizer_s,
        blocking_trainer_push_s,
        blocking_generator_pull_s,
    ):
        accounted_s = (
            wait_s
            + fwd_bwd_s
            + optimizer_s
            + blocking_trainer_push_s
            + blocking_generator_pull_s
        )
        _add_metric(
            "perf/trainer/step_time_ratio/unaccounted", (step_s - accounted_s) / step_s
        )

    return out


def compute_policy_age_metrics(
    *,
    trainer_policy_version: int,
    min_policy_versions: list[int],
    target_offpolicy_steps: int,
    max_offpolicy_steps: int | None,
) -> list[m.Metric]:
    """Age of each packed training sample at the moment the trainer consumes the batch.

    Computed in the trainer loop (not at pack time) so the logged age is faithful to the version the
    batch actually trains against. Without a bound (`max_offpolicy_steps=None`) samples older than the
    target are counted and warned about, never rejected. With a bound, exceeding it is an invariant
    failure: the window makes it impossible.

    Args:
        trainer_policy_version: Policy version that will consume this batch.
        min_policy_versions: Oldest sampled policy version for each packed training sample.
        target_offpolicy_steps: Target mean offpolicy steps used to size the active buffer.
        max_offpolicy_steps: Hard consume-time offpolicy step limit, `target + windowed_fifo_batches`;
            None when there is no window.

    Example:
        # trainer at v=10; training samples' oldest versions [8, 9, 5] -> ages [2, 1, 5]
        compute_policy_age_metrics(
            trainer_policy_version=10,
            min_policy_versions=[8, 9, 5],
            target_offpolicy_steps=3,
            max_offpolicy_steps=None,
        )
        # -> train_batch/policy_age mean 2.67, train_batch/policy_age_max 5,
        #    train_batch/pct_samples_over_target_age 33.3, one logger.warning (uncapped, 5 > 3)
        # with max_offpolicy_steps=4 the same batch raises RuntimeError (5 > 4)
    """
    policy_ages = [
        trainer_policy_version - min_policy_version
        for min_policy_version in min_policy_versions
    ]
    max_policy_age = max(policy_ages, default=0)
    if max_offpolicy_steps is not None and max_policy_age > max_offpolicy_steps:
        raise RuntimeError(
            "rollout backpressure admitted stale training data: "
            f"max_policy_age={max_policy_age}, "
            f"target_offpolicy_steps={target_offpolicy_steps}, "
            f"max_offpolicy_steps={max_offpolicy_steps}, "
            f"trainer_policy_version={trainer_policy_version}"
        )
    num_samples_over_target_age = sum(
        policy_age > target_offpolicy_steps for policy_age in policy_ages
    )
    pct_samples_over_target_age = 100.0 * num_samples_over_target_age / len(policy_ages)
    if max_offpolicy_steps is None and num_samples_over_target_age:
        logger.warning(
            f"Training batch contains {num_samples_over_target_age} samples "
            f"({pct_samples_over_target_age:.1f}%) older than target_offpolicy_steps={target_offpolicy_steps} "
            f"(max_policy_age={max_policy_age}, trainer_policy_version={trainer_policy_version}). "
            "Oldest-ready consumption with no cap trains these instead of dropping them; "
            "frequent hits indicate a heavy generation tail."
        )
    return [
        m.Metric("train_batch/policy_age", m.Mean.from_list(policy_ages)),
        m.Metric("train_batch/policy_age_max", m.NoReduce(float(max_policy_age))),
        m.Metric(
            "train_batch/pct_samples_over_target_age",
            m.NoReduce(pct_samples_over_target_age),
        ),
    ]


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


# Keys must match Trainer.optim_step(). num_alloc_retries and num_ooms are
# cumulative per-rank counts since process start, so /sum is fleet cumulative.
_TRAINER_RANK_REDUCERS: dict[str, tuple[type[m.MetricValue], ...]] = {
    "trainer/fwd_bwd_s": (m.Min, m.Max),
    "trainer/memory/max_active_gib": (m.Min, m.Max),
    "trainer/memory/max_reserved_gib": (m.Min, m.Max),
    "trainer/memory/num_alloc_retries": (m.Max, m.Sum),
    "trainer/memory/num_ooms": (m.Sum,),
}


def reduce_trainer_rank_metrics(
    rank_metrics: list[dict[str, float]],
) -> list[m.Metric]:
    """Reduce each trainer rank's step metrics to cross-rank min, max, and sum.

    Example:
        # 2 trainer ranks, rank 1 is slower and uses more memory:
        reduce_trainer_rank_metrics([
            {"trainer/fwd_bwd_s": 10.0, ...},
            {"trainer/fwd_bwd_s": 14.0, ...},
        ])
        # -> trainer/fwd_bwd_s/min=10.0, trainer/fwd_bwd_s/max=14.0, ...
    """
    out: list[m.Metric] = []
    for key, reducers in _TRAINER_RANK_REDUCERS.items():
        # Minimal stub trainers omit these keys; once rank 0 emits a key, every
        # rank must provide it so a missing rank fails loudly instead of dropping.
        if key not in rank_metrics[0]:
            continue
        values = [entry[key] for entry in rank_metrics]
        out.extend(m.Metric(key, reducer.from_list(values)) for reducer in reducers)
    return out
