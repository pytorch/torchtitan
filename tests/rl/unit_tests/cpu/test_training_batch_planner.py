# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the training batch planner: which groups and samples it plans, and its packing
plan (fixed-bin LPT, FFD fallback). Its tests that need packed microbatches or image samples are
in test_training_batch_builder.py."""

from dataclasses import fields, replace

import numpy as np
import pytest
from torchtitan.rl.rollout.training_sample_builder import (
    TrainingSample,
    TrainingSampleBuilder,
    TrainingSampleSpec,
)
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)
from torchtitan.rl.trainer.training_batch_planner import (
    TrainingBatchPlan,
    TrainingBatchPlanner,
)


def _assert_samples_equal(
    actual: list[TrainingSample], expected: list[TrainingSample]
) -> None:
    """Every field of every sample equal, arrays and image file bytes included."""
    assert len(actual) == len(expected)
    for sample, expected_sample in zip(actual, expected, strict=True):
        for sample_field in fields(sample):
            value = getattr(sample, sample_field.name)
            expected_value = getattr(expected_sample, sample_field.name)
            if isinstance(value, np.ndarray):
                assert value.dtype == expected_value.dtype
                np.testing.assert_array_equal(value, expected_value)
            else:
                assert value == expected_value
        # `PromptImage.data` is not in its equality.
        assert [image.data for image in sample.images] == [
            image.data for image in expected_sample.images
        ]


def _group(
    group_id: int, rewards: list[float], *, num_completion_tokens: int | list[int] = 2
) -> RolloutGroup:
    """A scored group of one-turn rollouts, one per reward: prompt [1, 2, 3], then
    `num_completion_tokens` completion tokens (one count per rollout, or the same for all)."""
    if isinstance(num_completion_tokens, int):
        num_completion_tokens = [num_completion_tokens] * len(rewards)
    return RolloutGroup(
        group_id=group_id,
        rollouts=[
            Rollout(
                group_id=group_id,
                rollout_id=rollout_id,
                turns=[
                    RolloutTurn(
                        rollout_id=RolloutTurnID(
                            group_id=group_id, rollout_id=rollout_id, turn_id=0
                        ),
                        prompt_prefix_len=0,
                        prompt_delta_token_ids=np.array([1, 2, 3], dtype=np.int32),
                        completion_token_ids=np.arange(
                            10, 10 + num_tokens, dtype=np.int32
                        ),
                        completion_logprobs=np.full(num_tokens, -0.5, dtype=np.float32),
                        min_policy_version=0,
                        max_policy_version=0,
                    )
                ],
                status=RolloutStatus.COMPLETED,
                reward=reward,
                advantage=reward - sum(rewards) / len(rewards),
            )
            for rollout_id, (reward, num_tokens) in enumerate(
                zip(rewards, num_completion_tokens, strict=True)
            )
        ],
    )


def _add_group(
    training_batch_planner: TrainingBatchPlanner, group: RolloutGroup
) -> tuple[TrainingBatchPlan | None, bool]:
    """`TrainingBatchPlanner.add_group` with the specs of `group`'s training samples, as rollout
    worker 0 sends them."""
    training_sample_group = (
        TrainingSampleBuilder.Config()
        .build(num_mtp_layers=0)
        .build_from_group(rollout_group=group)
    )
    return training_batch_planner.add_group(
        training_sample_group=replace(
            training_sample_group,
            training_samples=[
                sample.spec(worker_rank=0)
                for sample in training_sample_group.training_samples
            ],
        )
    )


def _planned_ids(plan: TrainingBatchPlan) -> list[RolloutTurnID]:
    return [
        spec.rollout_id
        for microbatch_group in plan.microbatch_groups
        for row in microbatch_group
        for specs in row
        for spec in specs
    ]


def test_the_planner_plans_the_samples_of_trainable_groups_that_fit_the_context() -> None:
    """A group with nothing to train (zero reward spread, or every sample longer than the
    context) is not trainable, but its id rides with the next plan; a trainable group's samples
    longer than the context are left out of the plan."""
    training_batch_planner = TrainingBatchPlanner.Config().build(
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=16,
        num_prompts_per_train_step=2,
        dp_degree=1,
        per_sample_pad_multiple=1,
        num_mtp_layers=0,
    )
    groups = [
        _group(0, [0.0, 1.0, 2.0], num_completion_tokens=[2, 2, 20]),
        _group(1, [1.0, 1.0]),
        _group(2, [0.0, 1.0], num_completion_tokens=20),
        _group(3, [1.0, 0.0]),
    ]

    results = [_add_group(training_batch_planner, group) for group in groups]

    assert [trainable for _, trainable in results] == [True, False, False, True]
    plan = results[3][0]
    assert plan is not None
    assert (plan.group_ids, plan.trainable_group_ids) == ([0, 1, 2, 3], [0, 3])
    builder = TrainingSampleBuilder.Config().build(num_mtp_layers=0)
    fitting_ids = [
        sample.rollout_id
        for group in (groups[0], groups[3])
        for sample in builder.build_from_group(rollout_group=group).training_samples
        # Packed, a sample takes one token fewer than it has: 17 fit a 16-token context.
        if len(sample.token_ids) <= 17
    ]
    assert sorted(_planned_ids(plan), key=RolloutTurnID.to_string) == sorted(
        fitting_ids, key=RolloutTurnID.to_string
    )


def _make_specs(lengths: list[int]) -> list[TrainingSampleSpec]:
    """Specs of text samples of `length + 1` tokens each: all the planner reads."""
    return [
        TrainingSampleSpec(
            rollout_id=RolloutTurnID(group_id=0, rollout_id=index, turn_id=0),
            worker_rank=0,
            num_tokens=length + 1,
            loss_token_counts=(0,),
            routing_token_counts=(0,),
            num_response_tokens=0,
            min_policy_version=0,
        )
        for index, length in enumerate(lengths)
    ]


def test_lpt_uses_padding_workload_for_full_length_documents() -> None:
    training_batch_planner = TrainingBatchPlanner.Config().build(
        num_tokens_per_microbatch_per_dp_rank=48,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=2,
        per_sample_pad_multiple=1,
        num_mtp_layers=0,
    )
    samples = _make_specs([8] * 3 + [2] * 16)

    assignments = training_batch_planner._assign_training_samples_to_microbatches(
        samples
    )

    assert [
        training_batch_planner._attention_workload(rank_samples)
        for row in assignments
        for rank_samples in row
    ] == [288, 264]
    assert sorted(
        sum(map(training_batch_planner.num_tokens_to_pack, rank_samples))
        for row in assignments
        for rank_samples in row
    ) == [26, 30]


def test_lpt_does_not_leave_a_full_length_document_in_an_expensive_bin() -> None:
    training_batch_planner = TrainingBatchPlanner.Config().build(
        num_tokens_per_microbatch_per_dp_rank=20,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=2,
        per_sample_pad_multiple=1,
        num_mtp_layers=0,
    )
    samples = _make_specs([10, 5, 5, 5, 5])

    assignments = training_batch_planner._assign_training_samples_to_microbatches(
        samples
    )

    assert [
        training_batch_planner._attention_workload(rank_samples)
        for row in assignments
        for rank_samples in row
    ] == [150, 100]


def test_lpt_rebalances_ffd_bins_with_document_limit() -> None:
    training_batch_planner = TrainingBatchPlanner.Config(max_num_documents=3).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=4,
        num_prompts_per_train_step=1,
        dp_degree=2,
        per_sample_pad_multiple=1,
        num_mtp_layers=0,
    )
    samples = _make_specs([4, 4, 3, 3, 3, 3, 2, 2])

    assignments = training_batch_planner._assign_training_samples_to_microbatches(
        samples
    )

    assert [
        [
            training_batch_planner._attention_workload(rank_samples)
            for rank_samples in microbatch
        ]
        for microbatch in assignments
    ] == [[26, 26], [22, 22]]
    assert all(
        len(rank_samples) <= 3
        and sum(map(training_batch_planner.num_tokens_to_pack, rank_samples)) <= 8
        for microbatch in assignments
        for rank_samples in microbatch
    )
    assert sorted(
        sample.rollout_id.rollout_id
        for microbatch in assignments
        for rank_samples in microbatch
        for sample in rank_samples
    ) == list(range(len(samples)))


def test_lpt_falls_back_when_ffd_fits_but_lpt_cannot() -> None:
    training_batch_planner = TrainingBatchPlanner.Config(max_num_documents=3).build(
        num_tokens_per_microbatch_per_dp_rank=6,
        max_context_length=3,
        num_prompts_per_train_step=1,
        dp_degree=1,
        per_sample_pad_multiple=1,
        num_mtp_layers=0,
    )
    samples = _make_specs([3] * 8 + [2] * 9)
    assert training_batch_planner._pack_with_lpt(samples, target_num_bins=7) is None

    assignments = training_batch_planner._assign_training_samples_to_microbatches(
        samples
    )

    assert len(assignments) == 7
    assert [
        sum(
            training_batch_planner.num_tokens_to_pack(sample) for sample in rank_samples
        )
        for (rank_samples,) in assignments
    ] == [6] * 7
    assert (
        sorted(len(rank_samples) for (rank_samples,) in assignments)
        == [2] * 4 + [3] * 3
    )


def test_three_pp_microbatches_balance_rank_costs_within_step() -> None:
    training_batch_planner = TrainingBatchPlanner.Config(max_num_documents=1).build(
        num_tokens_per_microbatch_per_dp_rank=10,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=2,
        per_sample_pad_multiple=1,
        num_mtp_layers=0,
    )
    samples = _make_specs([10, 9, 8, 7, 6, 5])

    assignments = training_batch_planner._assign_training_samples_to_microbatches(
        samples, num_pp_microbatches=3
    )

    assert len(assignments) == 3
    workloads = [
        [
            training_batch_planner._attention_workload(rank_samples)
            for rank_samples in microbatch
        ]
        for microbatch in assignments
    ]
    assert workloads == [[100, 82], [58, 68], [50, 52]]
    assert [sum(rank_workloads) for rank_workloads in zip(*workloads)] == [208, 202]


def test_token_budget_must_fit_a_full_context_sample() -> None:
    with pytest.raises(ValueError, match="must be at least max_context_length"):
        TrainingBatchPlanner.Config().build(
            num_tokens_per_microbatch_per_dp_rank=9,
            max_context_length=10,
            num_prompts_per_train_step=1,
            dp_degree=1,
            per_sample_pad_multiple=1,
            num_mtp_layers=0,
        )
