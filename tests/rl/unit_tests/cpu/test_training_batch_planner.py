# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the training batch planner: the training samples it keeps for the trainer, and
its packing plan (fixed-bin LPT, FFD fallback). Its tests that need packed microbatches or image
samples are in test_training_batch_builder.py."""

import asyncio
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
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
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleBuilder,
    TrainingSampleSpec,
)
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import RDMAObject

from tests.rl.unit_tests.cpu.transport.rdma_loopback import use_loopback_rdma


class LocalTrainingBatchPlanner:
    """A training batch planner in this process (`planner`), standing in for the planner's actor
    handle a trainer DP replica's leader reads from: it answers `get_training_samples.call_one` as
    the actor does."""

    def __init__(self, planner: TrainingBatchPlanner) -> None:
        self.planner = planner
        self.get_training_samples = SimpleNamespace(call_one=self._get_training_samples)
        # The `sample_ids` of each `get_training_samples` call.
        self.get_calls: list[list[RolloutTurnID]] = []

    async def _get_training_samples(
        self, *, sample_ids: list[RolloutTurnID]
    ) -> list[TrainingSample] | RDMAObject:
        self.get_calls.append(sample_ids)
        return self.planner.get_training_samples(sample_ids)


def read_reply(reply: list[TrainingSample] | RDMAObject) -> list[TrainingSample]:
    """The samples of a `get_training_samples` reply, as a DP replica leader reads them."""
    if isinstance(reply, RDMAObject):
        return asyncio.run(reply.read())
    return reply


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


def _build_planner(
    rdma_min_tensor_bytes: int | None, *, num_prompts_per_train_step: int = 2
) -> TrainingBatchPlanner:
    return TrainingBatchPlanner.Config(
        rdma_min_tensor_bytes=rdma_min_tensor_bytes
    ).build(
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=16,
        num_prompts_per_train_step=num_prompts_per_train_step,
        dp_degree=1,
        per_sample_pad_multiple=1,
        num_mtp_layers=0,
    )


def _planned_ids(plan: TrainingBatchPlan) -> list[RolloutTurnID]:
    return [
        spec.rollout_id
        for microbatch_group in plan.microbatch_groups
        for row in microbatch_group
        for specs in row
        for spec in specs
    ]


# 16 bytes: a sample's int64 token ids (40 B) and float32 logprobs (20 B) go out of band, its
# bool loss mask (5 B) in the pickle bytes.
@pytest.mark.parametrize("rdma_min_tensor_bytes", [None, 16], ids=["by_value", "rdma"])
def test_the_planner_serves_each_trainable_groups_samples_once_until_it_is_released(
    monkeypatch, rdma_min_tensor_bytes: int | None
) -> None:
    """The planner keeps the training samples it builds of each trainable group and serves any
    of them by id, in the order asked, once: a leader takes them out. It keeps nothing of a
    group with nothing to train (zero reward spread, or every sample longer than the context),
    nor the samples longer than the context of a trainable group, and drops what is left of a
    group once it is released. With RDMA, a reply is one RDMA object of all the samples asked
    for, registered when asked and read in one read."""
    transport = use_loopback_rdma(monkeypatch)
    training_batch_planner = _build_planner(rdma_min_tensor_bytes)
    groups = [
        _group(0, [0.0, 1.0, 2.0], num_completion_tokens=[2, 2, 20]),
        _group(1, [1.0, 1.0]),
        _group(2, [0.0, 1.0], num_completion_tokens=20),
        _group(3, [1.0, 0.0]),
    ]

    results = [
        training_batch_planner.add_group(rollout_group=group) for group in groups
    ]

    assert [trainable for _, trainable in results] == [True, False, False, True]
    plan = results[3][0]
    assert plan is not None
    assert (plan.group_ids, plan.trainable_group_ids) == ([0, 1, 2, 3], [0, 3])
    builder = TrainingSampleBuilder.Config().build(num_mtp_layers=0)
    samples_by_id = {
        sample.rollout_id: sample
        for group in (groups[0], groups[3])
        for sample in builder.build_from_group(rollout_group=group).training_samples
        # Packed, a sample takes one token fewer than it has: 17 fit a 16-token context.
        if len(sample.token_ids) <= 17
    }
    planned_ids = _planned_ids(plan)
    assert sorted(planned_ids, key=RolloutTurnID.to_string) == sorted(
        samples_by_id, key=RolloutTurnID.to_string
    )
    # Nothing is registered before a leader asks.
    pool = rdma_object._owner[2]
    assert not pool._chunks
    asked = [sample_id for sample_id in planned_ids if sample_id.group_id == 3][::-1]

    reply = training_batch_planner.get_training_samples(asked)

    assert isinstance(reply, RDMAObject) == (rdma_min_tensor_bytes is not None)
    _assert_samples_equal(
        read_reply(reply), [samples_by_id[sample_id] for sample_id in asked]
    )
    if rdma_min_tensor_bytes is None:
        assert not pool._chunks and not transport.reads
    else:
        assert len(transport.reads) == 1
    for sample_id in (
        asked[0],  # served already
        RolloutTurnID(group_id=0, rollout_id=2, turn_id=0),  # longer than the context
        RolloutTurnID(group_id=1, rollout_id=0, turn_id=0),
        RolloutTurnID(group_id=2, rollout_id=0, turn_id=0),
    ):
        with pytest.raises(KeyError):
            training_batch_planner.get_training_samples([sample_id])

    asyncio.run(training_batch_planner.release_groups([0]))

    with pytest.raises(KeyError):
        training_batch_planner.get_training_samples(
            [RolloutTurnID(group_id=0, rollout_id=0, turn_id=0)]
        )


def test_a_reply_is_dropped_once_every_group_it_has_samples_of_is_released(
    monkeypatch,
) -> None:
    """A leader can take the next plan's samples while this step's groups are released, so a
    reply's RDMA object goes back to the pool only once all its groups are: dropped earlier, a
    later reply could reuse its range while a leader still reads it; never dropped, the pool
    would only grow."""
    use_loopback_rdma(monkeypatch)
    training_batch_planner = _build_planner(16)
    training_batch_planner.add_group(rollout_group=_group(0, [0.0, 1.0]))
    plan, _ = training_batch_planner.add_group(rollout_group=_group(1, [0.0, 1.0]))
    reply = training_batch_planner.get_training_samples(_planned_ids(plan))
    [(chunk, offset, num_bytes)] = reply.registered

    asyncio.run(training_batch_planner.release_groups([0]))

    assert reply.registered == [(chunk, offset, num_bytes)]
    assert chunk.free == [(num_bytes, chunk.buffer.numel() - num_bytes)]

    asyncio.run(training_batch_planner.release_groups([1]))

    assert not reply.registered
    assert chunk.free == [(0, chunk.buffer.numel())]


def _make_specs(lengths: list[int]) -> list[TrainingSampleSpec]:
    """Specs of text samples of `length + 1` tokens each: all the planner reads."""
    return [
        TrainingSampleSpec(
            rollout_id=RolloutTurnID(group_id=0, rollout_id=index, turn_id=0),
            num_tokens=length + 1,
            loss_token_counts=(0,),
            routing_token_counts=(0,),
            num_response_tokens=0,
            min_policy_version=0,
        )
        for index, length in enumerate(lengths)
    ]


def test_lpt_uses_padding_workload_for_full_length_documents() -> None:
    training_batch_planner = TrainingBatchPlanner.Config(
        rdma_min_tensor_bytes=None
    ).build(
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
    training_batch_planner = TrainingBatchPlanner.Config(
        rdma_min_tensor_bytes=None
    ).build(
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
    training_batch_planner = TrainingBatchPlanner.Config(
        max_num_documents=3, rdma_min_tensor_bytes=None
    ).build(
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
    training_batch_planner = TrainingBatchPlanner.Config(
        max_num_documents=3, rdma_min_tensor_bytes=None
    ).build(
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
    training_batch_planner = TrainingBatchPlanner.Config(
        max_num_documents=1, rdma_min_tensor_bytes=None
    ).build(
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
        TrainingBatchPlanner.Config(rdma_min_tensor_bytes=None).build(
            num_tokens_per_microbatch_per_dp_rank=9,
            max_context_length=10,
            num_prompts_per_train_step=1,
            dp_degree=1,
            per_sample_pad_multiple=1,
            num_mtp_layers=0,
        )
