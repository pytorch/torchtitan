# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for batcher packing (fixed-bin LPT, FFD fallback) and image microbatches."""

import dataclasses
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from renderers import PlaceholderRange
from torchtitan.components.data.multimodal.mrope import get_mrope_positions
from torchtitan.components.data.multimodal.vision_processor import (
    PixelBudgetResize,
    VisionProcessor,
)
from torchtitan.components.renderer import hash_image_file
from torchtitan.models.common.attention.attention import (
    create_varlen_metadata_for_document,
)
from torchtitan.models.qwen3_5 import QWEN3_5_VISION_PROCESSOR_KWARGS
from torchtitan.rl.rollout.types import PromptImage, RolloutTurnID

from torchtitan.rl.trainer.batcher import Batcher
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleGroup,
)


def _make_samples(lengths: list[int]) -> list[TrainingSample]:
    return [
        TrainingSample(
            min_policy_version=0,
            max_policy_version=0,
            rollout_id=RolloutTurnID(group_id=0, rollout_id=index, turn_id=0),
            token_ids=np.arange(length + 1),
            loss_mask=np.array([False] + [True] * length),
            logprobs=np.zeros(length + 1, dtype=np.float32),
            advantage=np.zeros(length + 1, dtype=np.float32),
        )
        for index, length in enumerate(lengths)
    ]


def test_padding_workload_matches_existing_full_length_segments() -> None:
    batcher = Batcher.Config(max_num_documents=20, rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=60,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
    )
    long_samples = _make_samples([8] * 6)
    short_samples = _make_samples([1] * 20)

    assert batcher._attention_workload(long_samples) == 6 * 8**2 + 10**2 + 2**2
    assert batcher._attention_workload(short_samples) == 20 + 4 * 10**2
    assert batcher._attention_workload([]) == 6 * 10**2

    for samples in (long_samples, short_samples, []):
        microbatch = batcher._pack_training_samples(samples)
        num_padding_segments = int(
            ((microbatch.positions == 0) & microbatch.padding_mask).sum().item()
        )
        assert num_padding_segments <= 6


def test_lpt_uses_padding_workload_for_full_length_documents() -> None:
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=48,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
    )
    samples = _make_samples([8] * 3 + [2] * 16)

    assignments = batcher._assign_training_samples_to_microbatches(samples)

    assert [
        batcher._attention_workload(rank_samples)
        for row in assignments
        for rank_samples in row
    ] == [288, 264]
    assert sorted(
        sum(map(batcher.num_tokens_to_pack, rank_samples))
        for row in assignments
        for rank_samples in row
    ) == [26, 30]


def test_lpt_does_not_leave_a_full_length_document_in_an_expensive_bin() -> None:
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=20,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
    )
    samples = _make_samples([10, 5, 5, 5, 5])

    assignments = batcher._assign_training_samples_to_microbatches(samples)

    assert [
        batcher._attention_workload(rank_samples)
        for row in assignments
        for rank_samples in row
    ] == [150, 100]


def test_lpt_rebalances_ffd_bins_with_document_limit() -> None:
    batcher = Batcher.Config(max_num_documents=3, rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=4,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
    )
    samples = _make_samples([4, 4, 3, 3, 3, 3, 2, 2])

    assignments = batcher._assign_training_samples_to_microbatches(samples)

    assert [
        [batcher._attention_workload(rank_samples) for rank_samples in microbatch]
        for microbatch in assignments
    ] == [[26, 26], [22, 22]]
    assert all(
        len(rank_samples) <= 3
        and sum(map(batcher.num_tokens_to_pack, rank_samples)) <= 8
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
    batcher = Batcher.Config(max_num_documents=3, rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=6,
        max_context_length=3,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
    )
    samples = _make_samples([3] * 8 + [2] * 9)
    assert batcher._pack_with_lpt(samples, target_num_bins=7) is None

    assignments = batcher._assign_training_samples_to_microbatches(samples)

    assert len(assignments) == 7
    assert [
        sum(batcher.num_tokens_to_pack(sample) for sample in rank_samples)
        for (rank_samples,) in assignments
    ] == [6] * 7
    assert (
        sorted(len(rank_samples) for (rank_samples,) in assignments)
        == [2] * 4 + [3] * 3
    )


def test_three_pp_microbatches_balance_rank_costs_within_step() -> None:
    batcher = Batcher.Config(max_num_documents=1, rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=10,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
    )
    samples = _make_samples([10, 9, 8, 7, 6, 5])

    assignments = batcher._assign_training_samples_to_microbatches(
        samples, num_pp_microbatches=3
    )

    assert len(assignments) == 3
    workloads = [
        [batcher._attention_workload(rank_samples) for rank_samples in microbatch]
        for microbatch in assignments
    ]
    assert workloads == [[100, 82], [58, 68], [50, 52]]
    assert [sum(rank_workloads) for rank_workloads in zip(*workloads)] == [208, 202]


def test_packing_preserves_all_samples_and_capacity_constraints() -> None:
    rng = random.Random(42)
    for _ in range(40):
        pad_multiple = rng.choice([1, 2, 4, 8])
        seq_len = rng.randint(3, 12) * pad_multiple
        num_rows = rng.randint(1, 3)
        dp_degree = rng.randint(1, 4)
        num_pp_microbatches = rng.choice([1, 3])
        max_num_documents = rng.choice([None, 1, 3, 6])
        batcher = Batcher.Config(
            max_num_documents=max_num_documents,
            per_sample_pad_multiple=pad_multiple,
            rdma_min_tensor_bytes=None,
        ).build(
            num_tokens_per_microbatch_per_dp_rank=num_rows * seq_len,
            max_context_length=seq_len,
            num_prompts_per_train_step=1,
            dp_degree=dp_degree,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
        )
        samples = _make_samples(
            [rng.randint(1, seq_len) for _ in range(rng.randint(1, 30))]
        )

        assignments = batcher._assign_training_samples_to_microbatches(
            samples, num_pp_microbatches=num_pp_microbatches
        )

        assert len(assignments) % num_pp_microbatches == 0
        assert all(len(row) == dp_degree for row in assignments)
        for row in assignments:
            for rank_samples in row:
                assert sum(map(batcher.num_tokens_to_pack, rank_samples)) <= (
                    num_rows * seq_len
                )
                if max_num_documents is not None:
                    assert len(rank_samples) <= max_num_documents
                microbatch = batcher._pack_training_samples(rank_samples)
                assert int((~microbatch.padding_mask).sum()) == sum(
                    len(sample.token_ids) - 1 for sample in rank_samples
                )
        assert sorted(
            sample.rollout_id.rollout_id
            for row in assignments
            for rank_samples in row
            for sample in rank_samples
        ) == list(range(len(samples)))


@pytest.mark.parametrize("pad_multiple", [1, 4, 8])
def test_per_sample_padding_preserves_shifted_fields(pad_multiple) -> None:
    """Padding after the label shift must mask every padded RL target and field."""
    samples = _make_samples([5, 3])
    samples[0].token_ids = np.arange(10, 16)
    samples[1].token_ids = np.arange(20, 24)
    samples[0].logprobs = np.array([0, -1, -2, -np.inf, -4, -5], dtype=np.float64)
    samples[0].advantage = np.arange(6, dtype=np.float32)
    samples[0].loss_mask[1] = False
    batcher = Batcher.Config(
        per_sample_pad_multiple=pad_multiple, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=24,
        max_context_length=24,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=99,
        temperature=1.0,
        num_topk_logprobs=0,
    )
    microbatch = batcher._pack_training_samples(samples)
    valid = ~microbatch.padding_mask
    assert microbatch.input[valid].tolist() == [10, 11, 12, 13, 14, 20, 21, 22]
    assert microbatch.labels[valid].tolist() == [11, 12, 13, 14, 15, 21, 22, 23]
    expected_logprobs = [-1, -2, -torch.inf, -4, -5, 0, 0, 0]
    assert microbatch.generator_logprobs[valid].tolist() == expected_logprobs
    assert microbatch.advantages[valid].tolist() == [1, 2, 3, 4, 5, 0, 0, 0]
    assert microbatch.loss_mask[valid].tolist() == [False] + [True] * 7
    assert (microbatch.input[~valid] == 99).all()
    assert (microbatch.labels[~valid] == 99).all()
    assert not microbatch.loss_mask[~valid].any()
    assert not microbatch.generator_logprobs[~valid].any()
    assert not microbatch.advantages[~valid].any()
    assert microbatch.loss_token_count.tolist() == 6
    assert microbatch.routing_token_counts.tolist() == [8]
    lengths = {1: [5, 3], 4: [8, 4], 8: [8, 8]}[pad_multiple]
    assert [batcher.num_tokens_to_pack(sample) for sample in samples] == lengths
    assert microbatch.positions.tolist() == [
        position
        for length in (*lengths, 24 - sum(lengths))
        for position in range(length)
    ]
    # Equal total lengths can still shift advantages across sample boundaries.
    samples[0].advantage = samples[0].advantage[:-1]
    samples[1].advantage = np.pad(samples[1].advantage, (0, 1))
    with pytest.raises(ValueError, match="Segment fields must share one length"):
        batcher._pack_training_samples(samples)


def test_microbatch_carries_the_sampling_temperature_into_the_loss() -> None:
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=0.5,
        num_topk_logprobs=0,
    )
    microbatch = batcher._pack_training_samples(_make_samples([3]))

    temperature = microbatch.as_input_dict()["loss_kwargs"]["temperature"]
    assert temperature.dtype == torch.float32
    assert temperature.tolist() == [0.5] * 8


def test_microbatch_moves_loss_kwargs_with_the_model_inputs() -> None:
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
    )
    microbatch = batcher._pack_training_samples(_make_samples([3]))

    input_dict = microbatch.to_input_dict("meta")

    assert input_dict["input"].device.type == "meta"
    assert set(input_dict["loss_kwargs"]) == {
        "generator_logprobs",
        "temperature",
        "loss_mask",
        "advantages",
    }
    for value in input_dict["loss_kwargs"].values():
        assert value.device.type == "meta"


class _SizedSample:
    """Stands in for a TrainingSample in packing-only tests: packs `num_tokens` tokens."""

    __slots__ = ("num_tokens", "token_ids", "loss_mask", "min_policy_version", "images")

    def __init__(self, num_tokens: int) -> None:
        self.num_tokens = num_tokens
        # Read by image-affinity packing (`_pack_with_lpt`).
        self.images = ()
        # Read by the step's last batch for its metrics and policy versions.
        self.token_ids = range(num_tokens + 1)
        self.loss_mask = np.zeros(num_tokens + 1, dtype=bool)
        self.min_policy_version = 0


def _record_streamed_step(
    batcher: Batcher, groups: list[list[_SizedSample]]
) -> tuple[list[list[list[_SizedSample]]], list[list[list[_SizedSample]]]]:
    """Add one step's groups to a streaming batcher of `_SizedSample`s; return the streamed batches'
    rows and the step's last batch's rows, each `[num_rows][dp_degree]` bins, as packing assigns them.
    """
    batcher.num_tokens_to_pack = lambda sample: sample.num_tokens
    # Each packed microbatch keeps its bin, so the rows can be read back from the batches.
    batcher._pack_training_samples = lambda samples: SimpleNamespace(
        samples=samples,
        loss_token_count=0,
        routing_token_counts=torch.tensor([sum(s.num_tokens for s in samples)]),
    )
    streamed_rows: list[list[list[_SizedSample]]] = []
    last_rows: list[list[list[_SizedSample]]] = []
    for group_id, samples in enumerate(groups):
        batch, _ = batcher.add_training_samples(
            training_sample_group=TrainingSampleGroup(
                group_id=group_id, training_samples=samples, metrics=[]
            )
        )
        is_last_group = group_id == len(groups) - 1
        assert batch is None or batch.ends_step == is_last_group
        assert (batch is not None) or not is_last_group
        if batch is not None:
            rows = [
                [microbatch.samples for microbatch in row]
                for group in batch.microbatch_groups
                for row in group
            ]
            (last_rows if batch.ends_step else streamed_rows).extend(rows)
    return streamed_rows, last_rows


def _streaming_batcher(
    *,
    num_tokens_per_microbatch: int,
    max_context_length: int,
    num_groups: int,
    dp_degree: int,
    num_pp_microbatches: int = 1,
    max_num_documents: int | None = None,
) -> Batcher:
    return Batcher.Config(
        stream_microbatches=True,
        max_num_documents=max_num_documents,
        rdma_min_tensor_bytes=None,
    ).build(
        num_tokens_per_microbatch_per_dp_rank=num_tokens_per_microbatch,
        max_context_length=max_context_length,
        num_prompts_per_train_step=num_groups,
        dp_degree=dp_degree,
        num_pp_microbatches=num_pp_microbatches,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
    )


@pytest.mark.parametrize("num_pp_microbatches", [1, 2])
def test_streamed_packing_sends_each_sample_once_per_step(
    num_pp_microbatches: int,
) -> None:
    rng = random.Random(0)
    for _ in range(30):
        seq_len = rng.randint(4, 12)
        num_tokens_per_microbatch = seq_len * rng.randint(1, 3)
        dp_degree = rng.randint(1, 4)
        max_num_documents = rng.choice([None, 2, 4])
        num_groups = rng.randint(1, 6)
        batcher = _streaming_batcher(
            num_tokens_per_microbatch=num_tokens_per_microbatch,
            max_context_length=seq_len,
            num_groups=num_groups,
            dp_degree=dp_degree,
            num_pp_microbatches=num_pp_microbatches,
            max_num_documents=max_num_documents,
        )
        # Two steps on one batcher: the second must not repack the first step's samples.
        for _step in range(2):
            groups = [
                [
                    _SizedSample(rng.randint(1, seq_len))
                    for _ in range(rng.randint(1, 8))
                ]
                for _ in range(num_groups)
            ]
            streamed_rows, last_rows = _record_streamed_step(batcher, groups)
            rows = streamed_rows + last_rows
            assert len(streamed_rows) % num_pp_microbatches == 0
            assert len(last_rows) % num_pp_microbatches == 0
            assert all(len(row) == dp_degree for row in rows)
            for row in rows:
                for bin_ in row:
                    assert sum(s.num_tokens for s in bin_) <= num_tokens_per_microbatch
                    if max_num_documents is not None:
                        assert len(bin_) <= max_num_documents
            packed = [id(s) for row in rows for bin_ in row for s in bin_]
            assert sorted(packed) == sorted(id(s) for group in groups for s in group)
            assert batcher._groups_for_next_batch == []
            # Streamed batches carry no empty bin, and the step's last batch keeps at least
            # dp_degree * num_pp_microbatches samples (or every sample, if the step has fewer).
            assert all(bin_ for row in streamed_rows for bin_ in row)
            num_last_batch_samples = sum(len(bin_) for row in last_rows for bin_ in row)
            assert num_last_batch_samples >= min(
                num_pp_microbatches * dp_degree, len(packed)
            )


@pytest.mark.parametrize(
    ("lengths", "sent", "unsent"),
    [
        # The `_pack_ready_microbatches` docstring cases: dp_degree=2, 10 tokens per bin.
        ([6, 6, 4, 4, 5, 3], [4, 4, 6, 6], [3, 5]),
        # Sending both full bins would leave no sample for the step's last batch.
        ([6, 6, 4, 4], None, [4, 4, 6, 6]),
        # Sending 4 of the 5 bins would leave 1 sample; one group fewer leaves 3.
        ([9, 9, 9, 9, 9, 1], [1, 9, 9], [9, 9, 9]),
    ],
)
def test_streaming_sends_full_microbatch_groups_and_holds_back_a_sample_per_bin(
    lengths: list[int], sent: list[int] | None, unsent: list[int]
) -> None:
    batcher = _streaming_batcher(
        num_tokens_per_microbatch=10, max_context_length=10, num_groups=1, dp_degree=2
    )
    batcher.num_tokens_to_pack = lambda sample: sample.num_tokens
    batcher._unsent_training_samples = [_SizedSample(n) for n in lengths]
    sent_samples = []
    batcher._pack_one_training_batch = (
        lambda *, streamed_training_samples: sent_samples.append(
            streamed_training_samples
        )
    )

    batcher._pack_ready_microbatches()

    if sent is None:
        assert sent_samples == []
    else:
        assert sorted(s.num_tokens for s in sent_samples[0]) == sent
    assert sorted(s.num_tokens for s in batcher._unsent_training_samples) == unsent


_VISION_PROCESSOR = dataclasses.replace(
    VisionProcessor.Config(**QWEN3_5_VISION_PROCESSOR_KWARGS),
    resize=PixelBudgetResize.Config(min_pixels=32 * 32, max_pixels=64 * 64),
)


@pytest.fixture
def image_paths(tmp_path) -> list[str]:
    rng = np.random.default_rng(0)
    paths = []
    for name, (width, height) in (("a.png", (64, 32)), ("b.png", (32, 64))):
        path = tmp_path / name
        Image.fromarray(
            rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        ).save(path)
        paths.append(str(path))
    return paths


def _prompt_image(path: str, offset: int) -> tuple[PromptImage, PlaceholderRange]:
    """The image and placeholders the image-reference renderer gives the file at ``path``."""
    processor = _VISION_PROCESSOR.build()
    data = Path(path).read_bytes()
    width, height = Image.open(path).size
    grid_thw = processor.grid_thw(height, width)
    image = PromptImage(
        hash_value=hash_image_file(data),
        source_path=path,
        grid_thw=grid_thw,
        data=data,
    )
    length = processor.num_placeholder_tokens(grid_thw)
    return image, PlaceholderRange(offset=offset, length=length)


def _token_grid(image: PromptImage) -> tuple[int, int, int]:
    """``image``'s grid after the 2x2 spatial merge, as `get_mrope_positions` takes it."""
    t, h, w = image.grid_thw
    return t, h // 2, w // 2


def _image_sample(
    index: int, images: list[tuple[PromptImage, PlaceholderRange]], length: int
) -> TrainingSample:
    [sample] = _make_samples([length])
    return dataclasses.replace(
        sample,
        rollout_id=RolloutTurnID(group_id=0, rollout_id=index, turn_id=0),
        images=tuple(image for image, _ in images),
        image_placeholders=tuple(placeholder for _, placeholder in images),
    )


def test_microbatch_encodes_each_distinct_image_once(image_paths) -> None:
    batcher = Batcher.Config(
        build_mrope_positions=True, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=32,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        vision_processor=_VISION_PROCESSOR,
    )
    image_a, placeholder_a = _prompt_image(image_paths[0], offset=1)
    image_b, placeholder_b = _prompt_image(
        image_paths[1], offset=2 + placeholder_a.length
    )
    # Two samples of one group show image a; the second also shows image b; a third is text.
    samples = [
        _image_sample(0, [(image_a, placeholder_a)], 12),
        _image_sample(1, [(image_a, placeholder_a), (image_b, placeholder_b)], 16),
        _image_sample(2, [], 5),
    ]

    microbatch = batcher._pack_training_samples(samples)
    kwargs = microbatch.model_kwargs

    # The batcher ships the image files once each; moving the inputs to the trainer's
    # device turns them into the model's pixel_values.
    processor = _VISION_PROCESSOR.build()
    pixel_values = torch.cat(
        [
            processor.patchify(processor.resize_and_normalize(image.data)[0])[0]
            for image in (image_a, image_b)
        ]
    )
    grid_thw = torch.tensor([image_a.grid_thw, image_b.grid_thw])
    assert bytes(kwargs["image_files"].numpy()) == image_a.data + image_b.data
    assert kwargs["image_file_sizes"].tolist() == [
        len(image_a.data),
        len(image_b.data),
    ]
    input_dict = microbatch.preprocess_images().as_input_dict()
    assert "image_files" not in input_dict and "image_file_sizes" not in input_dict
    assert torch.equal(input_dict["pixel_values"], pixel_values)
    assert torch.equal(kwargs["grid_thw"], grid_thw)
    rows = kwargs["image_vision_bank_indices_T"].tolist()
    a_rows = list(range(placeholder_a.length))
    b_rows = list(
        range(placeholder_a.length, placeholder_a.length + placeholder_b.length)
    )
    expected = [-1] * 64
    expected[1 : 1 + placeholder_a.length] = a_rows
    expected[13 : 13 + placeholder_a.length] = a_rows
    start_b = 12 + placeholder_b.offset
    expected[start_b : start_b + placeholder_b.length] = b_rows
    assert rows == expected
    expected_mrope = torch.cat(
        [
            get_mrope_positions(12, [(1, _token_grid(image_a))]),
            get_mrope_positions(
                16,
                [
                    (1, _token_grid(image_a)),
                    (placeholder_b.offset, _token_grid(image_b)),
                ],
            ),
            torch.arange(5).unsqueeze(1).expand(5, 3),
            (torch.arange(64 - 33) % 32).unsqueeze(1).expand(64 - 33, 3),
        ]
    )
    assert torch.equal(kwargs["mrope_positions"], expected_mrope)


def _image_batcher(
    num_tokens: int = 16, *, build_mrope_positions: bool = True
) -> Batcher:
    return Batcher.Config(
        build_mrope_positions=build_mrope_positions, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=num_tokens,
        max_context_length=num_tokens,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        vision_processor=_VISION_PROCESSOR,
    )


def test_text_microbatch_with_a_vision_processor_has_no_image_inputs() -> None:
    batcher = _image_batcher()

    microbatch = batcher._pack_training_samples(_make_samples([5]))

    # The model uses the 1D positions and runs its dummy vision forward, as on every
    # rank without images.
    assert microbatch.model_kwargs == {}


def test_image_microbatch_without_mrope_positions(image_paths) -> None:
    """Without build_mrope_positions (a model whose image tokens take 1D positions, e.g.
    Muse Spark), an image microbatch carries no mrope_positions: the model uses positions."""
    image, placeholder = _prompt_image(image_paths[0], offset=1)
    batcher = _image_batcher(num_tokens=64, build_mrope_positions=False)

    microbatch = batcher._pack_training_samples(
        [_image_sample(0, [(image, placeholder)], 12)]
    )

    assert "mrope_positions" not in microbatch.model_kwargs
    assert "image_vision_bank_indices_T" in microbatch.model_kwargs


def test_image_grid_must_match_the_resized_image(image_paths) -> None:
    image, placeholder = _prompt_image(image_paths[0], offset=1)
    t, h, w = image.grid_thw
    # The renderer had another vision processor: another grid (and its placeholder
    # count) for the same image.
    image = dataclasses.replace(image, grid_thw=(t, h + 2, w))
    placeholder = PlaceholderRange(offset=1, length=t * (h + 2) * w // 4)
    batcher = _image_batcher(num_tokens=64)
    microbatch = batcher._pack_training_samples(
        [_image_sample(0, [(image, placeholder)], 12)]
    )

    # The trainer resizes the file and finds the batcher's vision processor's grid.
    with pytest.raises(ValueError, match="same vision processor"):
        microbatch.preprocess_images()


def test_placeholder_count_must_match_the_grid(image_paths) -> None:
    image, placeholder = _prompt_image(image_paths[0], offset=1)
    # Embedding rows follow the placeholder count, the vision encoder's embeddings the grid.
    placeholder = PlaceholderRange(offset=1, length=placeholder.length - 1)
    batcher = _image_batcher(num_tokens=64)

    with pytest.raises(ValueError, match="placeholders"):
        batcher._pack_training_samples([_image_sample(0, [(image, placeholder)], 12)])


def test_packing_keeps_samples_of_an_image_together(image_paths) -> None:
    # Two groups of three samples, one image per group: each group fits one microbatch.
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=64,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        vision_processor=_VISION_PROCESSOR,
    )
    images = [_prompt_image(path, offset=1) for path in image_paths]
    samples = []
    for group, image in enumerate(images):
        samples += [
            _image_sample(3 * group + index, [image], 18 + index * 2 - group)
            for index in range(3)
        ]

    [row] = batcher._assign_training_samples_to_microbatches(samples)

    hashes_per_microbatch = sorted(
        sorted({image.hash_value for sample in bin_ for image in sample.images})
        for bin_ in row
    )
    assert hashes_per_microbatch == sorted([[image.hash_value] for image, _ in images])


def test_token_budget_need_not_be_a_multiple_of_the_context() -> None:
    """A 2.5-context budget packs whole samples; padding positions wrap at the context."""
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=25,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
    )
    samples = _make_samples([10, 10, 4])

    assignments = batcher._assign_training_samples_to_microbatches(samples)
    microbatch = batcher._pack_training_samples(samples)
    metadata = create_varlen_metadata_for_document(
        microbatch.positions,
        padding_mask=microbatch.padding_mask,
        max_num_documents=3,
        max_context_length=10,
    )

    assert [len(rank_samples) for row in assignments for rank_samples in row] == [3]
    assert microbatch.input.shape == (25,)
    assert microbatch.positions.tolist()[20:] == [0, 1, 2, 3, 0]
    assert microbatch.padding_mask.tolist()[24] is True
    assert metadata.cu_seq_q.tolist() == [0, 10, 20, 24, 25, 25, 25]


def test_token_budget_must_fit_a_full_context_sample() -> None:
    with pytest.raises(ValueError, match="must be at least max_context_length"):
        Batcher.Config(rdma_min_tensor_bytes=None).build(
            num_tokens_per_microbatch_per_dp_rank=9,
            max_context_length=10,
            num_prompts_per_train_step=1,
            dp_degree=1,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
        )


def test_microbatch_ships_topk_rows_for_loss_tokens_only() -> None:
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=2,
    )
    first, second = _make_samples([3, 3])
    # Prompt, completion, env reply, completion: two loss tokens, so two top-k rows.
    first.loss_mask = np.array([False, True, False, True])
    first.topk_token_ids = np.array([[5, 6], [9, 4]], dtype=np.int32)
    first.topk_logprobs = np.array([[-0.1, -2.0], [-0.3, -4.0]], dtype=np.float32)
    second.loss_mask = np.array([False, False, True, True])
    second.topk_token_ids = np.array([[1, 2], [3, 7]], dtype=np.int32)
    second.topk_logprobs = np.array([[-0.5, -1.0], [-0.6, -1.1]], dtype=np.float32)

    microbatch = batcher._pack_training_samples([first, second])
    loss_kwargs = microbatch.to_input_dict("cpu")["loss_kwargs"]

    assert microbatch.generator_topk_token_ids.shape == (4, 2)
    # Shifted like generator_logprobs: row t holds the top-k that sampled labels[t].
    assert loss_kwargs["generator_topk_token_ids"].tolist() == (
        [[5, 6], [0, 0], [9, 4]] + [[0, 0], [1, 2], [3, 7]] + [[0, 0]] * 2
    )
    assert torch.equal(
        loss_kwargs["generator_topk_logprobs"],
        torch.tensor(
            [[-0.1, -2.0], [0.0, 0.0], [-0.3, -4.0]]
            + [[0.0, 0.0], [-0.5, -1.0], [-0.6, -1.1]]
            + [[0.0, 0.0]] * 2
        ),
    )
    # An empty bin ships no rows but still gives the loss [T, k], so every rank calls it alike.
    empty_microbatch = batcher._pack_training_samples([])
    assert empty_microbatch.generator_topk_token_ids.shape == (0, 2)
    empty_loss_kwargs = empty_microbatch.to_input_dict("cpu")["loss_kwargs"]
    assert empty_loss_kwargs["generator_topk_token_ids"].tolist() == [[0, 0]] * 8
    # A wrong row count shifts later rows, so packing checks each sample: 3 + 1 rows for
    # 2 + 2 loss tokens has the right total but is refused.
    first.topk_token_ids = np.array([[5, 6], [9, 4], [8, 8]], dtype=np.int32)
    first.topk_logprobs = np.zeros((3, 2), dtype=np.float32)
    second.topk_token_ids = second.topk_token_ids[:1]
    second.topk_logprobs = second.topk_logprobs[:1]
    with pytest.raises(ValueError, match="3 top-k rows for 2 loss tokens"):
        batcher._pack_training_samples([first, second])
