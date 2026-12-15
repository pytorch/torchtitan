# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The training batch planner builds each rollout group's training samples, keeps them and plans
from their specs (`TrainingBatchPlanner.add_group`). Each sample's token counts, counted as it is
built, must be its packed counts."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from renderers import PlaceholderRange

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.models.qwen3_5 import QWEN3_5_VISION_PROCESSOR_KWARGS
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import (
    Prompt,
    PromptImage,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
    split_prompt,
)
from torchtitan.rl.trainer.training_batch_builder import MicrobatchPacker
from torchtitan.rl.trainer.training_batch_planner import TrainingBatchPlanner
from torchtitan.rl.trainer.training_sample_builder import (
    get_sample_token_counts,
    TrainingSample,
    TrainingSampleBuilder,
    TrainingSampleGroup,
    TrainingSampleSpec,
)

from tests.rl.unit_tests.cpu.test_training_batch_planner import _assert_samples_equal

_NAN = float("nan")


def _image(hash_value: str) -> PromptImage:
    return PromptImage(
        hash_value=hash_value,
        source_path=f"{hash_value}.png",
        grid_thw=(1, 4, 4),  # 4 placeholder tokens
        data=hash_value.encode() * 3,
    )


def _rollout(
    rollout_id: int,
    turns: list[tuple[list[int], list[float]]],
    *,
    group_id: int = 0,
    images: dict[int, tuple[tuple[PromptImage, int], ...]] | None = None,
    reward: float | None = None,
) -> Rollout:
    """A scored rollout from each turn's full prompt and completion logprobs (completion token
    ids are 200 + position). `images[turn]` lists the turn's full-prompt (image, offset)s."""
    previous = Prompt(token_ids=[])
    rollout_turns = []
    for turn_id, (prompt_token_ids, logprobs) in enumerate(turns):
        turn_images = (images or {}).get(turn_id, ())
        prompt = Prompt(
            token_ids=prompt_token_ids,
            images=tuple(image for image, _ in turn_images),
            image_placeholders=tuple(
                PlaceholderRange(offset=offset, length=4) for _, offset in turn_images
            ),
        )
        prefix_len, delta = split_prompt(prompt, previous=previous)
        num_prefix_images = sum(
            placeholder.offset < prefix_len for placeholder in prompt.image_placeholders
        )
        completion = np.arange(200, 200 + len(logprobs), dtype=np.int32)
        rollout_turns.append(
            RolloutTurn(
                rollout_id=RolloutTurnID(
                    group_id=group_id, rollout_id=rollout_id, turn_id=turn_id
                ),
                prompt_prefix_len=prefix_len,
                prompt_delta_token_ids=delta,
                prompt_delta_images=prompt.images[num_prefix_images:],
                prompt_delta_image_placeholders=prompt.image_placeholders[
                    num_prefix_images:
                ],
                completion_token_ids=completion,
                completion_logprobs=np.array(logprobs, dtype=np.float32),
                min_policy_version=turn_id,
                max_policy_version=turn_id + 1,
            )
        )
        previous = Prompt(
            token_ids=prompt_token_ids + completion.tolist(),
            images=prompt.images,
            image_placeholders=prompt.image_placeholders,
        )
    return Rollout(
        group_id=group_id,
        rollout_id=rollout_id,
        status=RolloutStatus.COMPLETED,
        turns=rollout_turns,
        reward=float(rollout_id) if reward is None else reward,
        advantage=float(rollout_id) - 1.0,
    )


def _trainable_group() -> RolloutGroup:
    image_a, image_b = _image("a"), _image("b")
    return RolloutGroup(
        group_id=0,
        rollouts=[
            # A 1-token prompt; NaN logprobs at the start and the middle of the completion.
            _rollout(0, [([1], [_NAN, -0.1, _NAN, -0.3, -0.4])]),
            # Two turns in one sample (the second prompt extends the first), NaN in the middle.
            _rollout(
                1,
                [
                    ([1, 2, 3], [-0.1, -0.2]),
                    ([1, 2, 3, 200, 201, 9], [-0.1, _NAN, -0.3]),
                ],
            ),
            # A history edit: two samples.
            _rollout(2, [([1, 2], [-0.1]), ([9, 9], [-0.1, -0.2])]),
            # Images: b joins in turn 1 (carried with a), then swapped in place in turn 2.
            _rollout(
                3,
                [
                    ([1, 7, 7, 7, 7, 2], [-0.1]),
                    ([1, 7, 7, 7, 7, 2, 200, 3, 7, 7, 7, 7], [-0.2, -0.3]),
                    ([1, 7, 7, 7, 7, 2, 200, 3, 7, 7, 7, 7, 200, 201], [-0.4]),
                ],
                images={
                    0: ((image_a, 1),),
                    1: ((image_a, 1), (image_b, 8)),
                    2: ((image_b, 1), (image_b, 8)),
                },
            ),
            # Only NaN logprobs: no loss token, so its sample is dropped.
            _rollout(4, [([1, 2], [_NAN, _NAN])]),
            # Later turn without a completion: the rollout is dropped.
            _rollout(5, [([1], [-0.1]), ([1, 200, 4], [])]),
            # Three samples (history edits before turns 1 and 3). The middle one has only NaN
            # logprobs, so it is dropped: building walks its two turns without building them,
            # and the last sample reuses 3 of their tokens ([9, 2, 200]).
            _rollout(
                6,
                [
                    ([1, 2], [-0.1]),
                    ([9, 2], [_NAN, _NAN]),
                    ([9, 2, 200, 201, 3], [_NAN]),
                    ([9, 2, 200, 7], [-0.3, -0.4]),
                ],
            ),
        ],
        metrics=[m.Metric("rollout/x", m.Mean(1.0))],
    )


def _planner(*, num_mtp_layers: int = 0) -> TrainingBatchPlanner:
    """A training batch planner of two prompts per step, so one group waits in it."""
    return TrainingBatchPlanner.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=64,
        num_prompts_per_train_step=2,
        dp_degree=1,
        num_mtp_layers=num_mtp_layers,
        per_sample_pad_multiple=1,
    )


def _store(
    group: RolloutGroup, *, num_mtp_layers: int = 0
) -> tuple[TrainingSampleGroup, list[TrainingSample]]:
    """`group`'s training sample group as a training batch planner keeps it, and its samples as
    the planner serves them."""
    training_batch_planner = _planner(num_mtp_layers=num_mtp_layers)
    training_batch_planner.add_group(rollout_group=group)
    [training_sample_group] = training_batch_planner._groups_for_next_batch
    return training_sample_group, training_batch_planner.get_training_samples(
        [sample.rollout_id for sample in training_sample_group.training_samples]
    )


def _packer(
    num_tokens: int, *, per_sample_pad_multiple: int, num_mtp_layers: int
) -> MicrobatchPacker:
    return MicrobatchPacker.Config(
        per_sample_pad_multiple=per_sample_pad_multiple, num_mtp_layers=num_mtp_layers
    ).build(
        num_tokens_per_microbatch_per_dp_rank=num_tokens,
        max_context_length=num_tokens,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
        vision_processor=VisionProcessor.Config(**QWEN3_5_VISION_PROCESSOR_KWARGS),
        build_mrope_positions=False,
    )


@pytest.mark.parametrize("num_mtp_layers", [0, 3])
@pytest.mark.parametrize("per_sample_pad_multiple", [1, 8])
def test_sample_token_counts_equal_the_packed_counts(
    num_mtp_layers: int, per_sample_pad_multiple: int
) -> None:
    group = _trainable_group()
    _, samples = _store(group, num_mtp_layers=num_mtp_layers)
    specs = [sample.spec() for sample in samples]
    packer = _packer(
        64,
        per_sample_pad_multiple=per_sample_pad_multiple,
        num_mtp_layers=num_mtp_layers,
    )

    # Rollouts 0 and 1 one sample each, rollouts 2 and 3 two each, rollout 4's sample dropped,
    # rollout 6's first and last (its middle one dropped).
    assert [spec.rollout_id.rollout_id for spec in specs] == [0, 1, 2, 2, 3, 3, 6, 6]
    assert [spec.rollout_id.turn_id for spec in specs[-2:]] == [0, 3]
    for spec, sample in zip(specs, samples, strict=True):
        assert spec == TrainingSampleSpec(
            rollout_id=sample.rollout_id,
            num_tokens=len(sample.token_ids),
            loss_token_counts=sample.loss_token_counts,
            routing_token_counts=sample.routing_token_counts,
            num_response_tokens=int(sample.loss_mask[1:].sum()),
            min_policy_version=sample.min_policy_version,
            image_hash_values=tuple(image.hash_value for image in sample.images),
        )
        microbatch = packer.pack([sample])
        # The packed loss count is a scalar without MTP layers (`get_mtp_token_counts`).
        assert list(sample.loss_token_counts) == (
            microbatch.loss_token_counts.reshape(-1).tolist()
        )
        assert list(sample.routing_token_counts) == (
            microbatch.routing_token_counts.tolist()
        )
    if num_mtp_layers == 3:
        # Rollout 0: prompt [1], completion c0..c4 with NaN logprobs at c0 and c2. Labels
        # c0..c4 train at [F, T, F, T, T]; depth d counts the labels from c_d on.
        assert (specs[0].loss_token_counts, specs[0].routing_token_counts) == (
            (3, 3, 2, 2),
            (5, 4, 3, 2),
        )
    # The planner keeps every trainable sample of each rollout (rollout 5 is dropped), in order.
    trained = {spec.rollout_id for spec in specs}
    builder = TrainingSampleBuilder.Config().build(num_mtp_layers=num_mtp_layers)
    expected = [
        sample
        for rollout in group.rollouts
        if rollout.rollout_id != 5
        for sample in builder.rollout_to_training_samples(rollout)
        if sample.rollout_id in trained
    ]
    _assert_samples_equal(samples, expected)


@pytest.mark.parametrize("dp_degree", [1, 2])
def test_plan_global_counts_equal_the_packed_microbatches(dp_degree: int) -> None:
    training_batch_planner = TrainingBatchPlanner.Config(
        rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=32,
        max_context_length=32,
        num_prompts_per_train_step=1,
        dp_degree=dp_degree,
        per_sample_pad_multiple=8,
        num_mtp_layers=3,
    )
    plan, _ = training_batch_planner.add_group(rollout_group=_trainable_group())

    assert plan is not None
    packer = _packer(32, per_sample_pad_multiple=8, num_mtp_layers=3)
    microbatches = [
        packer.pack(
            training_batch_planner.get_training_samples(
                [spec.rollout_id for spec in microbatch_specs]
            )
        )
        for group_specs in plan.microbatch_groups
        for row in group_specs
        for microbatch_specs in row
    ]
    assert torch.equal(
        plan.global_loss_token_counts,
        torch.stack([microbatch.loss_token_counts for microbatch in microbatches]).sum(
            0
        ),
    )
    assert torch.equal(
        plan.global_routing_token_counts,
        torch.stack(
            [microbatch.routing_token_counts for microbatch in microbatches]
        ).sum(0),
    )
    assert plan.global_loss_token_counts.dtype == torch.int64


def test_the_planner_keeps_the_builders_filters_and_metrics() -> None:
    training_sample_group, _ = _store(_trainable_group())

    assert m.MetricsProcessor._aggregate_metrics(training_sample_group.metrics) == {
        "rollout/x/mean": 1.0,
        "rollout_reward/group_zero_std_frac/mean": 0.0,
        "training_sample_builder/num_rollouts_dropped/empty_turn/sum": 1.0,
        "training_sample_builder/num_samples_dropped_no_valid_tokens/sum": 2.0,
        "training_sample_builder/num_training_samples/sum": 8.0,
        # Rollout 5 is dropped, so its advantage (4) is not counted.
        **m.MetricsProcessor._aggregate_metrics(
            [m.Metric("advantage", m.SummaryStats.from_list([-1.0, 0, 1, 2, 3, 5]))]
        ),
        "training_sample_builder/zero_advantage_frac/mean": 1 / 6,
        "rollout/branches_per_rollout/mean": 10 / 6,
        "rollout/branches_per_rollout/max": 3.0,
        "rollout/min_policy_version/min": 0.0,
        "rollout/max_policy_version/max": 4.0,
    }


def test_a_plan_reports_the_nan_logprob_share_of_its_completion_labels() -> None:
    training_batch_planner = TrainingBatchPlanner.Config(
        rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=64,
        num_prompts_per_train_step=1,
        dp_degree=1,
        num_mtp_layers=0,
        per_sample_pad_multiple=1,
    )
    plan, _ = training_batch_planner.add_group(rollout_group=_trainable_group())

    assert plan is not None
    # 3 of the 20 completion labels of the planned samples have NaN logprobs: rollout 0's 2
    # and rollout 1's 1.
    [nan_frac] = [
        metric
        for metric in plan.metrics
        if metric.key == "loss/generator_logprob_nan_frac"
    ]
    assert nan_frac.value.value == 3 / 20


def test_the_planner_keeps_nothing_of_failed_and_zero_std_groups() -> None:
    def store(group: RolloutGroup) -> list[str]:
        training_batch_planner = _planner()
        assert training_batch_planner.add_group(rollout_group=group) == (None, False)
        [training_sample_group] = training_batch_planner._groups_for_next_batch
        assert training_sample_group.training_samples == []
        assert training_batch_planner._training_samples_by_group_id == {}
        return sorted(
            key
            for key in m.MetricsProcessor._aggregate_metrics(
                training_sample_group.metrics
            )
            if key.startswith("training_sample_builder/")
        )

    assert store(RolloutGroup(group_id=1, rollouts=[])) == []
    # A first-turn prompt too long to generate from: that rollout is dropped, and the one left
    # teaches nothing alone (zero-std), so the group is dropped too.
    untrainable = RolloutGroup(
        group_id=2, rollouts=[_rollout(0, [([1, 2], [-0.1])]), _rollout(1, [([1], [])])]
    )
    assert store(untrainable) == [
        "training_sample_builder/num_groups_dropped_zero_std/sum",
        "training_sample_builder/num_rollouts_dropped/empty_turn/sum",
    ]
    zero_std = RolloutGroup(
        group_id=3,
        rollouts=[
            _rollout(rollout_id, [([1], [-0.1])], reward=1.0) for rollout_id in (0, 1)
        ],
    )
    assert store(zero_std) == [
        "training_sample_builder/num_groups_dropped_zero_std/sum"
    ]


def test_a_sample_without_loss_tokens_counts_none() -> None:
    """A sample counts what the loss trains on: a NaN logprob is a response token, not a loss
    token, and a sample's first token is no label."""
    loss_mask = np.array([True, False, True])
    logprobs = np.array([-0.1, 0.0, np.nan], dtype=np.float32)

    assert get_sample_token_counts(loss_mask, logprobs, num_mtp_layers=1) == (
        (0, 0),
        (2, 1),
    )
