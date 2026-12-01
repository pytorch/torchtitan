# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `torchtitan.rl.transport.rdma_rollout_group`: a rollout worker keeping a large
training group serialized in a registered buffer (`keep_in_registered_buffer`) and a trainer DP
replica leader reading the rollouts it trains on back by ref (`read_rdma_rollout_groups`). Reads
go over `LoopbackTransport` (`test_torch_transport_rdma.py`), so no NIXL is needed."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, fields, replace

import numpy as np
import pytest
from renderers import PlaceholderRange

from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import Rollout, RolloutGroup, RolloutStatus, RolloutTurn
from torchtitan.rl.rollout.metrics import compute_rollout_metrics
from torchtitan.rl.rollout.rollout_group_store import (
    RolloutGroupStore,
    WorkerRolloutGroupRef,
)
from torchtitan.rl.rollout.types import PromptImage, RolloutGroupMetadata, RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder
from torchtitan.rl.transport.rdma_rollout_group import (
    _num_array_and_image_bytes,
    keep_in_registered_buffer,
    RDMARolloutGroupRef,
    read_rdma_rollout_groups,
)
from torchtitan.rl.transport.torch_transport_rdma import RDMAImageFiles

from tests.rl.unit_tests.cpu.transport.test_torch_transport_rdma import (
    image,
    image_prompt,
    loopback_buffers,
)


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


def _keep(group: RolloutGroup, buffers) -> RDMARolloutGroupRef:
    """`group` kept in a registered buffer from `buffers`, as a rollout worker keeps it."""
    ref = keep_in_registered_buffer(group, buffers=buffers, min_bytes=1)
    assert ref is not None
    return ref


def _keep_and_read(
    group: RolloutGroup, *, rollout_ids: set[int] | None = None
) -> RolloutGroup:
    """Keep `group` in a worker's registered buffer, then read it (or only `rollout_ids`) back
    as a leader does."""
    owner, reader = loopback_buffers()
    ref = _keep(group, owner)
    if rollout_ids is not None:
        ref = ref.select(rollout_ids)
    [read] = read_rdma_rollout_groups([ref], reader)
    return read


def test_a_kept_group_reads_back_whole_from_its_ref_alone() -> None:
    """A leader gets only the ref; the regions hold each rollout without its arrays, so it reads
    back every field of every rollout, arrays and image files included."""
    owner, reader = loopback_buffers()
    group = _multiturn_group()

    ref = _keep(group, owner)
    [read] = read_rdma_rollout_groups([ref], reader)

    assert (read.group_id, read.metrics) == (9, [])
    _assert_rollouts_equal(read.rollouts, group.rollouts)
    assert read.rollouts[0].turns[0].completion_topk_logprobs.shape == (3, 4)
    # Writable: the arrays are views of the reader's writable staging copy.
    assert read.rollouts[0].turns[0].completion_token_ids.flags.writeable
    assert ref.rollout_ids == (0, 1, 2)
    assert ref.rollout_image_hashes == (("img",), (), ())
    regions = ref.regions()
    assert len(regions) == 3 + 1  # one per rollout, one per distinct image
    # Each region's bytes start 64-byte aligned, right after its leading tag.
    assert all((region.offset + 16) % 64 == 0 for region in regions)
    assert ref.num_bytes == sum(region.num_bytes for region in regions)
    # The ref names byte ranges only: no rollout, turn or array layout in it.
    ref_bytes = pickle.dumps(replace(ref, buffer=None))
    assert b"RolloutTurn" not in ref_bytes and len(ref_bytes) < 1024


def test_a_kept_group_holds_each_image_file_once() -> None:
    """Each rollout's env reads the image file into its own bytes; the buffer keeps one copy."""
    group = _group()
    assert len(pickle.dumps(group)) > 8 * _IMAGE_BYTES
    owner, _ = loopback_buffers()

    ref = _keep(group, owner)

    assert list(ref.image_regions) == ["h"]
    assert ref.num_bytes < 2 * _IMAGE_BYTES


def test_select_keeps_only_the_named_rollouts_and_their_image_files() -> None:
    group = _group(group_size=3, image_per_rollout=True)
    owner, _ = loopback_buffers()
    ref = _keep(group, owner)

    selected = ref.select({0, 2})

    assert ref.select({0, 1, 2}) is ref
    assert (selected.group_id, selected.rollout_ids) == (3, (0, 2))
    assert list(selected.image_regions) == ["h0", "h2"]
    assert selected.rollout_regions[1] is ref.rollout_regions[2]
    assert selected.num_bytes < ref.num_bytes - _IMAGE_BYTES
    read = _keep_and_read(group, rollout_ids={0, 2})
    _assert_rollouts_equal(read.rollouts, [group.rollouts[0], group.rollouts[2]])


def test_a_read_group_builds_the_same_samples_as_the_group() -> None:
    """Specs planned from the metadata (image files b"") build samples with the image files'
    bytes, taken from the rollouts read back."""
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
    read = _keep_and_read(group)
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


def test_a_leaders_rollouts_carry_no_group_metrics() -> None:
    """A leader reads the selected rollouts, not the group's metrics, which reach the trainer
    with the step's plan."""
    group = _group(group_size=3, with_image=False)
    # The rollout metrics a worker adds (`BaseRolloutWorker.run_and_record_group`).
    group.metrics.extend(compute_rollout_metrics("rollout", group.rollouts))

    read = _keep_and_read(group, rollout_ids={0, 2})

    assert group.metrics
    assert read.metrics == []
    assert [rollout.rollout_id for rollout in read.rollouts] == [0, 2]


def test_a_leader_reads_only_its_rollouts_and_their_images() -> None:
    owner, reader = loopback_buffers()
    group = _multiturn_group()
    ref = _keep(group, owner)
    regions = ref.rollout_regions

    [read] = read_rdma_rollout_groups([ref.select({1, 2})], reader)

    _assert_rollouts_equal(read.rollouts, group.rollouts[1:])
    # Rollouts 1 and 2 are adjacent: one read covering both, nothing of rollout 0 or the image.
    assert reader._transport.read_ranges == [
        (
            regions[1].offset,
            regions[2].offset + regions[2].num_bytes - regions[1].offset,
        )
    ]

    reader._transport.read_ranges.clear()
    [read] = read_rdma_rollout_groups([ref.select({0})], reader)
    _assert_rollouts_equal(read.rollouts, group.rollouts[:1])
    # Rollout 0 and its image, not adjacent.
    assert len(reader._transport.read_ranges) == 2


def test_a_read_of_a_reused_buffer_raises_naming_both_tags() -> None:
    """A ref read after its buffer went to another group (a release-order bug) raises instead
    of returning the other group's bytes."""
    owner, reader = loopback_buffers()
    store = RolloutGroupStore(
        worker_rank=0, rdma_byte_buffers=owner, rdma_min_group_bytes=1
    )
    _, old = store.keep(_group(group_size=2))
    store.release([old.group_id])
    _, new = store.keep(_group(group_id=4, group_size=2))

    assert new.buffer.buffer_index == old.buffer.buffer_index
    with pytest.raises(RuntimeError, match=r"group 3 \(generation 1\).*\(4, 2\)"):
        read_rdma_rollout_groups([old], reader)


def test_a_file_read_after_a_serialized_group_reused_its_buffer_raises() -> None:
    """A smaller serialized group takes a released file's larger buffer. Its first region's tag
    starts at byte 48, and the group zeroes the bytes before it, where the file's head tag was: a
    late read of the file then raises instead of returning a file torn by the group's bytes."""
    owner, reader = loopback_buffers()
    group = _group(group_id=1, group_size=2)
    image_files = RDMAImageFiles(buffers=owner, min_bytes=1, group_id=1)
    stale = image_files.register(
        image_prompt(image("a", 4 * _num_array_and_image_bytes(group)))
    )
    image_files.release()
    ref = _keep(group, owner)

    assert owner.pool.num_registrations == 1
    [read] = read_rdma_rollout_groups([ref], reader)
    _assert_rollouts_equal(read.rollouts, group.rollouts)
    with pytest.raises(
        RuntimeError, match=r"group 1 \(generation 1\).* \(0, 0\) \.\.\."
    ):
        stale.read(reader)


def test_a_torn_region_raises() -> None:
    owner, reader = loopback_buffers()
    ref = _keep(_multiturn_group(), owner)
    region = ref.rollout_regions[1]
    tensor = owner.pool.buffer(ref.buffer.buffer_index).tensor
    tensor[region.offset + region.num_bytes - 1] += 1  # the trailing tag

    with pytest.raises(RuntimeError, match="reused the buffer"):
        read_rdma_rollout_groups([ref], reader)


def test_a_kept_group_writes_the_same_bytes_whatever_its_buffer_held(
    monkeypatch,
) -> None:
    """Alignment padding is zeroed, so a buffer reused from a larger group keeps none of that
    group's tags there; a stale read of its region would otherwise pass the tag check."""
    written = []
    for fill in (0, 0xFF):
        owner, _ = loopback_buffers()

        def allocate_filled(num_bytes: int, allocate=owner.allocate, fill=fill):
            tensor, buffer = allocate(num_bytes)
            tensor.numpy()[:] = fill
            return tensor, buffer

        monkeypatch.setattr(owner, "allocate", allocate_filled)
        ref = _keep(_multiturn_group(), owner)
        regions = [*ref.rollout_regions, *ref.image_regions.values()]
        end = max(region.offset + region.num_bytes for region in regions)
        written.append(owner.pool.buffer(ref.buffer.buffer_index).tensor.numpy()[:end])

    assert np.array_equal(*written)


def test_a_group_that_fails_to_serialize_returns_its_buffer_to_the_pool(
    monkeypatch,
) -> None:
    owner, _ = loopback_buffers()
    allocate = owner.allocate

    def allocate_too_small(num_bytes: int):
        tensor, buffer = allocate(num_bytes)
        return tensor[: num_bytes // 2], buffer

    monkeypatch.setattr(owner, "allocate", allocate_too_small)
    with pytest.raises(ValueError):
        keep_in_registered_buffer(_group(), buffers=owner, min_bytes=1)
    assert owner.pool.registered_bytes > 0
    assert owner.pool.bytes_in_use == 0


def test_a_store_keeps_large_groups_in_the_pool_and_reuses_released_buffers() -> None:
    owner, reader = loopback_buffers()
    group = _group(group_size=2)
    # The 2-rollout group's array and image bytes; the 1-rollout group's arrays are fewer.
    store = RolloutGroupStore(
        worker_rank=0,
        rdma_byte_buffers=owner,
        rdma_min_group_bytes=_num_array_and_image_bytes(group),
    )

    _, small = store.keep(_group(group_id=5, group_size=1))
    metadata, ref = store.keep(group)

    # The small group stays as it is: nothing registered for it.
    assert isinstance(small, WorkerRolloutGroupRef)
    assert owner._transport.num_registrations == 1
    assert isinstance(ref, RDMARolloutGroupRef) and ref.group_id == 3
    # The metadata for the batcher carries the metrics keeping the group added.
    metrics = {metric.key: metric.value for metric in metadata.group.metrics}
    assert metrics["rollout_worker/pool_registrations"].value == 1
    assert (
        metrics["rollout_worker/pool_bytes_in_use"].value == owner.pool.registered_bytes
    )
    [read] = read_rdma_rollout_groups([ref], reader)
    _assert_rollouts_equal(read.rollouts, group.rollouts)

    store.release([3, 77])  # 77 is on another worker
    store.release([3])  # already released: nothing to do
    assert owner.pool.free_bytes == owner.pool.registered_bytes
    _, again = store.keep(_group(group_size=2))
    assert again.buffer.buffer_index == ref.buffer.buffer_index
    assert owner._transport.num_registrations == 1
    assert owner._transport.num_unregistrations == 0


def test_a_store_logs_the_pool_with_each_group_when_only_image_files_use_it() -> None:
    """With only `rdma_min_image_bytes`, groups stay as they are, but the pool the image files
    use never shrinks, so each kept group logs it; each registration counts once."""
    owner, _ = loopback_buffers()
    store = RolloutGroupStore(
        worker_rank=0, rdma_byte_buffers=owner, rdma_min_group_bytes=None
    )
    _, handle = owner.allocate(4 << 20)
    owner.allocate(1 << 20)
    owner.release(handle)
    first = _group(group_id=1, group_size=1)
    assert isinstance(store.keep(first)[1], WorkerRolloutGroupRef)
    owner.allocate(4 << 20)  # reuses the released buffer
    second = _group(group_id=2, group_size=1)
    store.keep(second)

    def pool_metrics(group: RolloutGroup) -> dict[str, float]:
        return {
            metric.key: metric.value.value
            for metric in group.metrics
            if metric.key.startswith("rollout_worker/pool")
        }

    assert pool_metrics(first) == {
        "rollout_worker/pool_registrations": 2,
        "rollout_worker/pool_bytes": 5 << 20,
        "rollout_worker/pool_bytes_in_use": 1 << 20,
    }
    assert pool_metrics(second)["rollout_worker/pool_registrations"] == 0
