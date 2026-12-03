# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `torchtitan.rl.transport.rdma_rollout_group`: a rollout worker registering a
large training group as RDMA objects, one per rollout and per distinct image file
(`register_rdma_rollout_group`), and a trainer DP replica leader reading the rollouts it trains
on back by ref (`read_rdma_rollout_groups`). Objects are `RDMAObject`s on the in-process
"loopback" torch transport backend (`test_rdma_object.py`)."""

from __future__ import annotations

import asyncio
import pickle
from dataclasses import dataclass, fields, replace

import numpy as np
import pytest
from renderers import PlaceholderRange

from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import Rollout, RolloutGroup, RolloutStatus, RolloutTurn
from torchtitan.rl.rollout.metrics import compute_rollout_metrics
from torchtitan.rl.rollout.types import PromptImage, RolloutGroupMetadata, RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder
from torchtitan.rl.transport.rdma_rollout_group import (
    RDMARolloutGroupRef,
    read_rdma_rollout_groups,
    register_rdma_rollout_group,
)

from tests.rl.unit_tests.cpu.transport.test_rdma_object import use_loopback_rdma


_IMAGE_BYTES = 1 << 20


@dataclass(kw_only=True, slots=True)
class _TurnWithTopkLogprobs(RolloutTurn):
    """A turn with one more per-token array, as score centering adds top-k logprobs."""

    completion_topk_logprobs: np.ndarray


def _group(
    *,
    group_id: int = 3,
    group_size: int = 8,
    with_image: bool = True,
    image_per_rollout: bool = False,
) -> RolloutGroup:
    """A scored group whose rollouts each read the same image file (or with
    `image_per_rollout`, their own file) into their own bytes."""
    rollouts = []
    for rollout_id in range(group_size):
        images = (
            (
                PromptImage(
                    hash_value=f"h{rollout_id}" if image_per_rollout else "h",
                    source_path="a.png",
                    grid_thw=(1, 2, 2),
                    # A copy per rollout, as each env reads the file.
                    data=bytes(bytearray(_IMAGE_BYTES)),
                ),
            )
            if with_image
            else ()
        )
        turn = _TurnWithTopkLogprobs(
            rollout_id=RolloutTurnID(
                group_id=group_id, rollout_id=rollout_id, turn_id=0
            ),
            prompt_prefix_len=0,
            prompt_delta_token_ids=np.arange(4, dtype=np.int32),
            prompt_delta_images=images,
            prompt_delta_image_placeholders=(
                (PlaceholderRange(offset=1, length=1),) if with_image else ()
            ),
            completion_token_ids=np.array([5, 6], dtype=np.int32),
            completion_logprobs=np.array([-0.5, -1.5], dtype=np.float32),
            completion_topk_logprobs=np.zeros((2, 4), dtype=np.float32),
            min_policy_version=1,
            max_policy_version=1,
            prompt_messages=[{"role": "user", "content": "sort: b a"}],
            completion_message={"role": "assistant", "content": "a b"},
            env_messages=[{"role": "tool", "content": "ok"}],
            env_rewards={"format": 1.0},
            metrics=[m.Metric("generator/queue_time_ms", m.Mean(2.0))],
        )
        rollouts.append(
            Rollout(
                group_id=group_id,
                rollout_id=rollout_id,
                status=RolloutStatus.COMPLETED,
                turns=[turn],
                reward=float(rollout_id),
                reward_breakdown={"correct": float(rollout_id)},
                advantage=float(rollout_id) - 3.5,
                logs={"finish": "stop"},
            )
        )
    return RolloutGroup(
        group_id=group_id,
        rollouts=rollouts,
        metrics=[m.Metric("worker/x", m.Mean(1.0))],
    )


@dataclass(kw_only=True, slots=True)
class _TurnWithTopkAndExperts(RolloutTurn):
    completion_topk_logprobs: np.ndarray
    routed_expert_ids: np.ndarray


def _multiturn_group(*, empty_completion: bool = True) -> RolloutGroup:
    """3 rollouts: one with an image and two turns, one with an empty completion (unless
    `empty_completion` is False: the batcher drops such a group), and turns that carry `[N, k]`
    top-k rows (a non-contiguous `[:, 1:]` view, as vLLM returns them) and a
    `uint8 [rows, 48, 8]` field, as router replay would."""
    rollouts = []
    for rollout_id in range(3):
        turns = []
        for turn_id in range(2 if rollout_id == 0 else 1):
            num_completion = 0 if rollout_id == 1 and empty_completion else 3 + turn_id
            topk = np.arange(num_completion * 5, dtype=np.float32).reshape(-1, 5)[:, 1:]
            with_image = rollout_id == 0 and turn_id == 0
            turns.append(
                _TurnWithTopkAndExperts(
                    rollout_id=RolloutTurnID(
                        group_id=9, rollout_id=rollout_id, turn_id=turn_id
                    ),
                    # Turn 1 continues turn 0's 4 prompt and 3 completion tokens.
                    prompt_prefix_len=7 * turn_id,
                    prompt_delta_token_ids=np.arange(4 + turn_id, dtype=np.int32),
                    prompt_delta_images=(
                        (
                            PromptImage(
                                hash_value="img",
                                source_path="a.png",
                                grid_thw=(1, 2, 2),
                                data=bytes(range(256)) * 3,
                            ),
                        )
                        if with_image
                        else ()
                    ),
                    prompt_delta_image_placeholders=(
                        (PlaceholderRange(offset=1, length=1),) if with_image else ()
                    ),
                    completion_token_ids=np.arange(num_completion, dtype=np.int32) + 10,
                    completion_logprobs=np.full(num_completion, -0.5, dtype=np.float32),
                    completion_topk_logprobs=topk,
                    routed_expert_ids=np.full(
                        (num_completion + 3, 48, 8), rollout_id, dtype=np.uint8
                    ),
                    min_policy_version=1,
                    max_policy_version=1,
                )
            )
        rollouts.append(
            Rollout(
                group_id=9,
                rollout_id=rollout_id,
                status=RolloutStatus.COMPLETED,
                turns=turns,
                reward=float(rollout_id),
                advantage=float(rollout_id) - 1.0,
            )
        )
    return RolloutGroup(group_id=9, rollouts=rollouts)


def _assert_rollouts_equal(actual: list[Rollout], expected: list[Rollout]) -> None:
    """Every field of every rollout and turn equal, arrays and image file bytes included."""
    assert len(actual) == len(expected)
    for rollout, expected_rollout in zip(actual, expected, strict=True):
        assert replace(rollout, turns=[]) == replace(expected_rollout, turns=[])
        for turn, expected_turn in zip(
            rollout.turns, expected_rollout.turns, strict=True
        ):
            assert type(turn) is type(expected_turn)
            for turn_field in fields(turn):
                value = getattr(turn, turn_field.name)
                expected_value = getattr(expected_turn, turn_field.name)
                if isinstance(value, np.ndarray):
                    assert value.dtype == expected_value.dtype
                    np.testing.assert_array_equal(value, expected_value)
                else:
                    # By repr: `m.Metric` compares by identity, and deserialized turns hold copies.
                    assert repr(value) == repr(expected_value)
            # `PromptImage.data` is in neither its equality nor its repr.
            assert [image.data for image in turn.prompt_delta_images] == [
                image.data for image in expected_turn.prompt_delta_images
            ]


def _register(group: RolloutGroup) -> RDMARolloutGroupRef:
    """`group` registered as RDMA objects on the "loopback" backend, as a rollout worker does."""
    ref = register_rdma_rollout_group(group, backend="loopback", min_bytes=1)
    assert ref is not None
    return ref


def _read(ref: RDMARolloutGroupRef) -> RolloutGroup:
    [read] = asyncio.run(read_rdma_rollout_groups([ref]))
    return read


def _register_and_read(
    group: RolloutGroup, *, rollout_ids: set[int] | None = None
) -> RolloutGroup:
    """Register `group` in a worker as RDMA objects, then read it (or only `rollout_ids`) back as a
    leader does."""
    ref = _register(group)
    return _read(ref if rollout_ids is None else ref.select(rollout_ids))


def test_a_kept_group_reads_back_whole_from_its_ref_alone(monkeypatch) -> None:
    """A leader gets only the ref; each rollout's object holds the rollout without its arrays,
    then the arrays, so it reads back every field of every rollout, arrays and image files
    included."""
    transport = use_loopback_rdma(monkeypatch)
    group = _multiturn_group()

    ref = _register(group)
    read = _read(ref)

    assert (read.group_id, read.metrics) == (9, [])
    _assert_rollouts_equal(read.rollouts, group.rollouts)
    assert read.rollouts[0].turns[0].completion_topk_logprobs.shape == (3, 4)
    assert ref.rollout_ids == (0, 1, 2)
    assert ref.rollout_image_hashes == (("img",), (), ())
    # One object per rollout, one per distinct image file.
    assert len(ref.rdma_objects()) == 3 + 1
    assert ref.num_bytes == sum(o.num_bytes for o in ref.rdma_objects())
    # The image file is in its own object, not in its rollout's.
    image_data = group.rollouts[0].turns[0].prompt_delta_images[0].data
    assert transport.value(ref.image_files["img"]) == image_data
    assert all(image_data not in transport.value(o) for o in ref.rollouts)


def test_a_kept_group_holds_each_image_file_once(monkeypatch) -> None:
    """Each rollout's env reads the image file into its own bytes; one object holds it."""
    use_loopback_rdma(monkeypatch)
    group = _group()
    assert len(pickle.dumps(group)) > 8 * _IMAGE_BYTES

    ref = _register(group)

    assert list(ref.image_files) == ["h"]
    assert ref.num_bytes < 2 * _IMAGE_BYTES


def test_select_keeps_only_the_named_rollouts_and_their_image_files(
    monkeypatch,
) -> None:
    use_loopback_rdma(monkeypatch)
    group = _group(group_size=3, image_per_rollout=True)
    ref = _register(group)

    selected = ref.select({0, 2})

    assert ref.select({0, 1, 2}) is ref
    assert (selected.group_id, selected.rollout_ids) == (3, (0, 2))
    assert list(selected.image_files) == ["h0", "h2"]
    assert selected.rollouts[1] is ref.rollouts[2]
    assert selected.num_bytes < ref.num_bytes - _IMAGE_BYTES
    read = _register_and_read(group, rollout_ids={0, 2})
    _assert_rollouts_equal(read.rollouts, [group.rollouts[0], group.rollouts[2]])


def test_a_read_group_builds_the_same_samples_as_the_group(monkeypatch) -> None:
    """Specs planned from the metadata (image files b"") build samples with the image files'
    bytes, taken from the rollouts read back."""
    use_loopback_rdma(monkeypatch)
    group = _multiturn_group(empty_completion=False)
    builder = TrainingSampleBuilder(TrainingSampleBuilder.Config())
    rollout_group_metadata = RolloutGroupMetadata.from_group(group)
    specs = builder.plan_training_samples(
        rollout_group=rollout_group_metadata.group,
        turn_lengths=rollout_group_metadata.turn_lengths,
        num_mtp_layers=0,
    ).training_sample_specs

    expected = builder.build_training_samples(
        training_sample_specs=specs, rollout_group=group
    )
    read = _register_and_read(group)
    samples = builder.build_training_samples(
        training_sample_specs=specs, rollout_group=read
    )
    image_data = {
        image.hash_value: image.data
        for rollout in group.rollouts
        for turn in rollout.turns
        for image in turn.prompt_delta_images
    }

    assert len(samples) == len(expected) > 0
    for sample, expected_sample in zip(samples, expected, strict=True):
        for sample_field in fields(sample):
            value = getattr(sample, sample_field.name)
            expected_value = getattr(expected_sample, sample_field.name)
            if isinstance(value, np.ndarray):
                assert value.dtype == expected_value.dtype
                np.testing.assert_array_equal(value, expected_value)
            else:
                assert value == expected_value
        # The image files' bytes (`PromptImage.data` is not in its equality).
        assert [image.data for image in sample.images] == [
            image_data[image.hash_value] for image in sample.images
        ]
    assert any(sample.images for sample in samples)


def test_a_leaders_rollouts_carry_no_group_metrics(monkeypatch) -> None:
    """A leader reads the selected rollouts, not the group's metrics, which reach the trainer
    with the step's plan."""
    use_loopback_rdma(monkeypatch)
    group = _group(group_size=3, with_image=False)
    # The rollout metrics a worker adds (`BaseRolloutWorker.run_and_record_group`).
    group.metrics.extend(compute_rollout_metrics("rollout", group.rollouts))

    read = _register_and_read(group, rollout_ids={0, 2})

    assert group.metrics
    assert read.metrics == []
    assert [rollout.rollout_id for rollout in read.rollouts] == [0, 2]


def test_a_leader_reads_only_its_rollouts_and_their_image_files(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    group = _multiturn_group()
    ref = _register(group)

    read = _read(ref.select({1, 2}))

    _assert_rollouts_equal(read.rollouts, group.rollouts[1:])
    # Rollouts 1 and 2; nothing of rollout 0 or its image file.
    assert transport.reads == [
        o.remote_buffer.slice(0, o.num_bytes) for o in ref.rollouts[1:]
    ]

    transport.reads.clear()
    read = _read(ref.select({0}))
    _assert_rollouts_equal(read.rollouts, group.rollouts[:1])
    # Rollout 0 and its image file.
    assert len(transport.reads) == 2


def test_a_group_under_the_threshold_allocates_nothing(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    group = _group(group_size=2)

    assert (
        register_rdma_rollout_group(
            group, backend="loopback", min_bytes=3 * _IMAGE_BYTES
        )
        is None
    )
    assert transport.registered == {}


def test_a_group_whose_rollout_fails_to_pickle_allocates_nothing(monkeypatch) -> None:
    """Every rollout is pickled before anything is allocated, so a failure leaves no object
    that nothing would drop."""
    transport = use_loopback_rdma(monkeypatch)
    group = _group(group_size=3, with_image=False)
    # Rollout 2's logs hold a value pickle rejects.
    group.rollouts[2] = replace(group.rollouts[2], logs={"callback": lambda: None})

    with pytest.raises((pickle.PicklingError, AttributeError)):
        register_rdma_rollout_group(group, backend="loopback", min_bytes=1)
    assert transport.registered == {}


def test_drop_returns_every_object_to_the_pool(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    group = _multiturn_group()
    ref = _register(group)
    num_registrations = len(transport.registered)

    asyncio.run(ref.drop())
    again = _register(group)

    # The same group again reuses every registration.
    assert len(transport.registered) == num_registrations
    assert {o.buffer_index for o in again.rdma_objects()} == {
        o.buffer_index for o in ref.rdma_objects()
    }


def test_reading_a_dropped_group_whose_objects_hold_another_group_raises(
    monkeypatch,
) -> None:
    """A read after the owner dropped a group and reused its registrations for another group
    must not return the other group's rollouts as this one's."""
    use_loopback_rdma(monkeypatch)
    ref = _register(_group(group_id=3, with_image=False))
    asyncio.run(ref.drop())
    _register(_group(group_id=4, with_image=False))

    with pytest.raises(
        AssertionError, match="group 3: read a rollout of another group"
    ):
        _read(ref)
