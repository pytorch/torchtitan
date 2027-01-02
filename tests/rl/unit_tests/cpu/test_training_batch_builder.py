# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for training batch builder packing (fixed-bin LPT, FFD fallback) and image microbatches."""

import dataclasses
import random
from pathlib import Path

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

from torchtitan.rl.trainer.losses.dapo import DAPOLoss
from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder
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
    training_batch_builder = TrainingBatchBuilder.Config(
        max_num_documents=20, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=60,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    long_samples = _make_samples([8] * 6)
    short_samples = _make_samples([1] * 20)

    assert (
        training_batch_builder._attention_workload(long_samples)
        == 6 * 8**2 + 10**2 + 2**2
    )
    assert training_batch_builder._attention_workload(short_samples) == 20 + 4 * 10**2
    assert training_batch_builder._attention_workload([]) == 6 * 10**2

    for samples in (long_samples, short_samples, []):
        microbatch = training_batch_builder._pack_training_samples(samples)
        num_padding_segments = int(
            ((microbatch.positions == 0) & microbatch.padding_mask).sum().item()
        )
        assert num_padding_segments <= 6


def test_lpt_uses_padding_workload_for_full_length_documents() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(
        rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=48,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([8] * 3 + [2] * 16)

    assignments = training_batch_builder._assign_training_samples_to_microbatches(
        samples
    )

    assert [
        training_batch_builder._attention_workload(rank_samples)
        for row in assignments
        for rank_samples in row
    ] == [288, 264]
    assert sorted(
        sum(map(training_batch_builder.num_tokens_to_pack, rank_samples))
        for row in assignments
        for rank_samples in row
    ) == [26, 30]


def test_lpt_does_not_leave_a_full_length_document_in_an_expensive_bin() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(
        rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=20,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([10, 5, 5, 5, 5])

    assignments = training_batch_builder._assign_training_samples_to_microbatches(
        samples
    )

    assert [
        training_batch_builder._attention_workload(rank_samples)
        for row in assignments
        for rank_samples in row
    ] == [150, 100]


def test_lpt_rebalances_ffd_bins_with_document_limit() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(
        max_num_documents=3, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=4,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([4, 4, 3, 3, 3, 3, 2, 2])

    assignments = training_batch_builder._assign_training_samples_to_microbatches(
        samples
    )

    assert [
        [
            training_batch_builder._attention_workload(rank_samples)
            for rank_samples in microbatch
        ]
        for microbatch in assignments
    ] == [[26, 26], [22, 22]]
    assert all(
        len(rank_samples) <= 3
        and sum(map(training_batch_builder.num_tokens_to_pack, rank_samples)) <= 8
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
    training_batch_builder = TrainingBatchBuilder.Config(
        max_num_documents=3, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=6,
        max_context_length=3,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([3] * 8 + [2] * 9)
    assert training_batch_builder._pack_with_lpt(samples, target_num_bins=7) is None

    assignments = training_batch_builder._assign_training_samples_to_microbatches(
        samples
    )

    assert len(assignments) == 7
    assert [
        sum(
            training_batch_builder.num_tokens_to_pack(sample) for sample in rank_samples
        )
        for (rank_samples,) in assignments
    ] == [6] * 7
    assert (
        sorted(len(rank_samples) for (rank_samples,) in assignments)
        == [2] * 4 + [3] * 3
    )


def test_three_pp_microbatches_balance_rank_costs_within_step() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(
        max_num_documents=1, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=10,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([10, 9, 8, 7, 6, 5])

    assignments = training_batch_builder._assign_training_samples_to_microbatches(
        samples, num_pp_microbatches=3
    )

    assert len(assignments) == 3
    workloads = [
        [
            training_batch_builder._attention_workload(rank_samples)
            for rank_samples in microbatch
        ]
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
        training_batch_builder = TrainingBatchBuilder.Config(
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
            replays_kept_sets=False,
        )
        samples = _make_samples(
            [rng.randint(1, seq_len) for _ in range(rng.randint(1, 30))]
        )

        assignments = training_batch_builder._assign_training_samples_to_microbatches(
            samples, num_pp_microbatches=num_pp_microbatches
        )

        assert len(assignments) % num_pp_microbatches == 0
        assert all(len(row) == dp_degree for row in assignments)
        for row in assignments:
            for rank_samples in row:
                assert sum(
                    map(training_batch_builder.num_tokens_to_pack, rank_samples)
                ) <= (num_rows * seq_len)
                if max_num_documents is not None:
                    assert len(rank_samples) <= max_num_documents
                microbatch = training_batch_builder._pack_training_samples(rank_samples)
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
    training_batch_builder = TrainingBatchBuilder.Config(
        per_sample_pad_multiple=pad_multiple, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=24,
        max_context_length=24,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=99,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    microbatch = training_batch_builder._pack_training_samples(samples)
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
    assert microbatch.loss_token_counts.tolist() == 6
    assert microbatch.routing_token_counts.tolist() == [8]
    lengths = {1: [5, 3], 4: [8, 4], 8: [8, 8]}[pad_multiple]
    assert [
        training_batch_builder.num_tokens_to_pack(sample) for sample in samples
    ] == lengths
    assert microbatch.positions.tolist() == [
        position
        for length in (*lengths, 24 - sum(lengths))
        for position in range(length)
    ]
    # Equal total lengths can still shift advantages across sample boundaries.
    samples[0].advantage = samples[0].advantage[:-1]
    samples[1].advantage = np.pad(samples[1].advantage, (0, 1))
    with pytest.raises(ValueError, match="Segment fields must share one length"):
        training_batch_builder._pack_training_samples(samples)


def test_microbatch_carries_the_sampling_temperature_into_the_loss() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(
        rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=0.5,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    microbatch = training_batch_builder._pack_training_samples(_make_samples([3]))

    temperature = microbatch.as_input_dict()["loss_kwargs"]["temperature"]
    assert temperature.dtype == torch.float32
    assert temperature.tolist() == [0.5] * 8


def test_microbatch_moves_loss_kwargs_with_the_model_inputs() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(
        rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    microbatch = training_batch_builder._pack_training_samples(_make_samples([3]))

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
    training_batch_builder = TrainingBatchBuilder.Config(
        rdma_min_tensor_bytes=None
    ).build(
        build_mrope_positions=True,
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=32,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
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

    microbatch = training_batch_builder._pack_training_samples(samples)
    kwargs = microbatch.model_kwargs

    # The training batch builder ships the image files once each; moving the inputs to the trainer's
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


def _image_training_batch_builder(
    num_tokens: int = 16, *, build_mrope_positions: bool = True
) -> TrainingBatchBuilder:
    return TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        build_mrope_positions=build_mrope_positions,
        num_tokens_per_microbatch_per_dp_rank=num_tokens,
        max_context_length=num_tokens,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
        vision_processor=_VISION_PROCESSOR,
    )


def test_text_microbatch_with_a_vision_processor_has_no_image_inputs() -> None:
    training_batch_builder = _image_training_batch_builder()

    microbatch = training_batch_builder._pack_training_samples(_make_samples([5]))

    # The model uses the 1D positions and runs its dummy vision forward, as on every
    # rank without images.
    assert microbatch.model_kwargs == {}


def test_image_microbatch_without_mrope_positions(image_paths) -> None:
    """Without build_mrope_positions (a model whose image tokens take 1D positions, e.g.
    Muse Spark), an image microbatch carries no mrope_positions: the model uses positions."""
    image, placeholder = _prompt_image(image_paths[0], offset=1)
    training_batch_builder = _image_training_batch_builder(
        num_tokens=64, build_mrope_positions=False
    )

    microbatch = training_batch_builder._pack_training_samples(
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
    training_batch_builder = _image_training_batch_builder(num_tokens=64)
    microbatch = training_batch_builder._pack_training_samples(
        [_image_sample(0, [(image, placeholder)], 12)]
    )

    # The trainer resizes the file and finds the training batch builder's vision processor's grid.
    with pytest.raises(ValueError, match="same vision processor"):
        microbatch.preprocess_images()


def test_placeholder_count_must_match_the_grid(image_paths) -> None:
    image, placeholder = _prompt_image(image_paths[0], offset=1)
    # Embedding rows follow the placeholder count, the vision encoder's embeddings the grid.
    placeholder = PlaceholderRange(offset=1, length=placeholder.length - 1)
    training_batch_builder = _image_training_batch_builder(num_tokens=64)

    with pytest.raises(ValueError, match="placeholders"):
        training_batch_builder._pack_training_samples(
            [_image_sample(0, [(image, placeholder)], 12)]
        )


def test_packing_keeps_samples_of_an_image_together(image_paths) -> None:
    # Two groups of three samples, one image per group: each group fits one microbatch.
    training_batch_builder = TrainingBatchBuilder.Config(
        rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=64,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
        vision_processor=_VISION_PROCESSOR,
    )
    images = [_prompt_image(path, offset=1) for path in image_paths]
    samples = []
    for group, image in enumerate(images):
        samples += [
            _image_sample(3 * group + index, [image], 18 + index * 2 - group)
            for index in range(3)
        ]

    [row] = training_batch_builder._assign_training_samples_to_microbatches(samples)

    hashes_per_microbatch = sorted(
        sorted({image.hash_value for sample in bin_ for image in sample.images})
        for bin_ in row
    )
    assert hashes_per_microbatch == sorted([[image.hash_value] for image, _ in images])


def test_token_budget_need_not_be_a_multiple_of_the_context() -> None:
    """A 2.5-context budget packs whole samples; padding positions wrap at the context."""
    training_batch_builder = TrainingBatchBuilder.Config(
        rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=25,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([10, 10, 4])

    assignments = training_batch_builder._assign_training_samples_to_microbatches(
        samples
    )
    microbatch = training_batch_builder._pack_training_samples(samples)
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
        TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
            num_tokens_per_microbatch_per_dp_rank=9,
            max_context_length=10,
            num_prompts_per_train_step=1,
            dp_degree=1,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
        )


def test_microbatch_ships_topk_rows_for_loss_tokens_only() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(
        rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=2,
        replays_kept_sets=False,
    )
    first, second = _make_samples([3, 3])
    # Prompt, completion, env reply, completion: two loss tokens, so two top-k rows.
    first.loss_mask = np.array([False, True, False, True])
    first.topk_token_ids = np.array([[5, 6], [9, 4]], dtype=np.int32)
    first.topk_logprobs = np.array([[-0.1, -2.0], [-0.3, -4.0]], dtype=np.float32)
    second.loss_mask = np.array([False, False, True, True])
    second.topk_token_ids = np.array([[1, 2], [3, 7]], dtype=np.int32)
    second.topk_logprobs = np.array([[-0.5, -1.0], [-0.6, -1.1]], dtype=np.float32)

    microbatch = training_batch_builder._pack_training_samples([first, second])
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
    empty_microbatch = training_batch_builder._pack_training_samples([])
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
        training_batch_builder._pack_training_samples([first, second])

    # With top-k/top-p sampling the rows are kept sets padded with -inf, which the loss
    # receives under its replay arguments. Labels: 1 and 3.
    training_batch_builder._replays_kept_sets = True
    first, second = _make_samples([3, 3])
    for sample in (first, second):
        sample.loss_mask = np.array([False, True, False, True])
        sample.topk_token_ids = np.array([[1, 0], [3, 4]], dtype=np.int32)
        sample.topk_logprobs = np.log(np.array([[1.0, 0.0], [0.75, 0.25]], np.float32))
    loss_kwargs = training_batch_builder._pack_training_samples(
        [first, second]
    ).to_input_dict("cpu")["loss_kwargs"]
    assert "generator_topk_logprobs" not in loss_kwargs
    assert loss_kwargs["generator_kept_logprobs"][0].tolist() == [0.0, -np.inf]
    assert loss_kwargs["generator_kept_token_ids"][2].tolist() == [3, 4]
    # A row that lost part of its kept set, or its label, would bias the replayed ratios.
    second.topk_logprobs = np.log(np.array([[1.0, 0.0], [0.75, 0.0]], np.float32))
    with pytest.raises(ValueError, match="not its token's whole kept set"):
        training_batch_builder._pack_training_samples([first, second])
    second.topk_logprobs = first.topk_logprobs
    second.topk_token_ids = np.array([[1, 0], [5, 4]], dtype=np.int32)
    with pytest.raises(ValueError, match="not its token's whole kept set"):
        training_batch_builder._pack_training_samples([first, second])
    # The loss drops a token with a non-finite generator logprob, so its row is not checked.
    second.logprobs[3] = np.nan
    training_batch_builder._pack_training_samples([first, second])

def test_skip_zero_advantage_samples_preserves_loss_and_gradients() -> None:
    """skip_zero_advantage_samples skips packing zero-advantage samples while
    preserving exact DAPOLoss loss/gradients and un-diluted non-loss metrics."""
    # Config guard: reject num_mtp_layers > 0.
    with pytest.raises(ValueError, match="num_mtp_layers > 0"):
        TrainingBatchBuilder.Config(num_mtp_layers=1, skip_zero_advantage_samples=True)

    def _make_sample(
        group_id: int,
        rollout_id: int,
        adv: float,
        *,
        length: int = 3,
        nan_last: bool = False,
        logprobs: np.ndarray | None = None,
    ) -> TrainingSample:
        if logprobs is None:
            lp = np.full(length + 1, -0.4, dtype=np.float32)
            lp[0] = 0.0
            if nan_last:
                lp[-1] = np.nan
        else:
            lp = logprobs
        return TrainingSample(
            rollout_id=RolloutTurnID(
                group_id=group_id, rollout_id=rollout_id, turn_id=0
            ),
            token_ids=np.arange(10, 10 + length + 1, dtype=np.int64),
            logprobs=lp,
            loss_mask=np.array([False] + [True] * length, dtype=bool),
            advantage=np.array([0.0] + [adv] * length, dtype=np.float32),
            min_policy_version=group_id,
            max_policy_version=group_id,
        )

    def _build_batch(
        skip_zero: bool,
        groups: list[TrainingSampleGroup],
        *,
        dp_degree: int = 1,
        num_pp_microbatches: int = 1,
    ):
        builder = TrainingBatchBuilder.Config(
            rdma_min_tensor_bytes=None,
            skip_zero_advantage_samples=skip_zero,
        ).build(
            num_tokens_per_microbatch_per_dp_rank=8,
            max_context_length=8,
            num_prompts_per_train_step=len(groups),
            dp_degree=dp_degree,
            num_pp_microbatches=num_pp_microbatches,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
        )
        batch = None
        for g in groups:
            batch, _ = builder.add_training_samples(training_sample_group=g)
        assert batch is not None
        return batch

    # Build on-policy generator logprobs for the embedding model so loss/ratio_mean == 1.0.
    loss_fn = DAPOLoss.Config(global_vocab_size=32).build()
    torch.manual_seed(0)
    emb = torch.nn.Embedding(32, 32)
    with torch.no_grad():
        on_policy_logits = emb(torch.tensor([10, 11, 12], dtype=torch.int64))
        on_policy_lsm = torch.log_softmax(on_policy_logits, dim=-1)
        on_policy_lp = np.array(
            [
                0.0,
                on_policy_lsm[0, 11].item(),
                on_policy_lsm[1, 12].item(),
                on_policy_lsm[2, 13].item(),
            ],
            dtype=np.float32,
        )
        expected_entropy = -(on_policy_lsm.exp() * on_policy_lsm).sum(-1).mean().item()

    # Group 0 has 1 active + 1 zero-advantage sample (with 1 non-finite logprob);
    # Group 1 is entirely zero-advantage (2 samples).
    groups = [
        TrainingSampleGroup(
            group_id=0,
            training_samples=[
                _make_sample(0, 0, 1.0, logprobs=on_policy_lp),
                _make_sample(0, 1, 0.0, nan_last=True),
            ],
            metrics=[],
        ),
        TrainingSampleGroup(
            group_id=1,
            training_samples=[
                _make_sample(1, 0, 0.0, logprobs=on_policy_lp),
                _make_sample(1, 1, 0.0, logprobs=on_policy_lp),
            ],
            metrics=[],
        ),
    ]
    full_batch = _build_batch(False, groups)
    skip_batch = _build_batch(True, groups)

    # global_loss_token_counts stays equal to N_packed (3), not N_total (11),
    # while skipping 3 of 4 samples halves packed microbatches (2 -> 1).
    assert int(full_batch.global_loss_token_counts.item()) == 11
    assert int(skip_batch.global_loss_token_counts.item()) == 3
    assert len(skip_batch.microbatch_groups) < len(full_batch.microbatch_groups)
    skip_metric = {
        metric.key: metric.value.value
        for metric in skip_batch.metrics
        if metric.key
        in (
            "train_batch/num_samples_skipped_zero_advantage",
            "loss/generator_logprob_nan_frac",
        )
    }
    assert skip_metric["train_batch/num_samples_skipped_zero_advantage"] == 3.0
    full_nan_frac = next(
        metric.value.value
        for metric in full_batch.metrics
        if metric.key == "loss/generator_logprob_nan_frac"
    )
    assert skip_metric["loss/generator_logprob_nan_frac"] == pytest.approx(
        full_nan_frac
    )

    # Exact DAPOLoss value & grad parity AND un-diluted loss/ratio_mean + trainer/entropy/mean.
    def _run_loss(batch):
        emb.zero_grad()
        total_loss = torch.zeros(())
        ratio_mean = torch.zeros(())
        entropy_mean = torch.zeros(())
        for group in batch.microbatch_groups:
            for row in group:
                for mb in row:
                    logits = emb(mb.input)
                    loss_val, metrics_dict = loss_fn(
                        logits,
                        mb.labels,
                        batch.global_loss_token_counts,
                        generator_logprobs=mb.generator_logprobs,
                        temperature=mb.temperature,
                        advantages=mb.advantages,
                        loss_mask=mb.loss_mask,
                    )
                    loss_val.backward()
                    total_loss = total_loss + loss_val.detach()
                    ratio_mean = ratio_mean + metrics_dict["loss/ratio_mean"]
                    entropy_mean = entropy_mean + metrics_dict["trainer/entropy/mean"]
        assert emb.weight.grad is not None
        return (
            total_loss,
            emb.weight.grad.clone(),
            ratio_mean.item(),
            entropy_mean.item(),
        )

    full_loss, full_grad, _, _ = _run_loss(full_batch)
    skip_loss, skip_grad, skip_ratio, skip_entropy = _run_loss(skip_batch)
    torch.testing.assert_close(skip_loss, full_loss, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(skip_grad, full_grad, rtol=1e-6, atol=1e-6)
    assert skip_ratio == pytest.approx(1.0, abs=1e-5)
    assert skip_entropy == pytest.approx(expected_entropy, abs=1e-5)

    # Degenerate all-zero-advantage step on multi-DP + PP: picks cheapest sample,
    # keeps group_ids & min_policy_versions, zero grad, and un-diluted metrics.
    all_zero_groups = [
        TrainingSampleGroup(
            group_id=5,
            training_samples=[
                _make_sample(5, 0, 0.0, length=6),
                _make_sample(5, 1, 0.0, length=3, logprobs=on_policy_lp),
            ],
            metrics=[],
        ),
        TrainingSampleGroup(
            group_id=6,
            training_samples=[_make_sample(6, 0, 0.0, length=5)],
            metrics=[],
        ),
    ]
    zero_batch = _build_batch(True, all_zero_groups, dp_degree=2, num_pp_microbatches=2)
    assert zero_batch.group_ids == [5, 6]
    assert zero_batch.min_policy_versions == [5]
    assert int(zero_batch.global_loss_token_counts.item()) == 3
    assert len(zero_batch.microbatch_groups) == 1
    assert len(zero_batch.microbatch_groups[0]) == 2
    assert len(zero_batch.microbatch_groups[0][0]) == 2
    zero_loss, zero_grad, zero_ratio, zero_entropy = _run_loss(zero_batch)
    assert zero_loss.item() == 0.0
    assert torch.count_nonzero(zero_grad).item() == 0
    assert zero_ratio == pytest.approx(1.0, abs=1e-5)
    assert zero_entropy == pytest.approx(expected_entropy, abs=1e-5)
