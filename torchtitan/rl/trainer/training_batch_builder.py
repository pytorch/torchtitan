# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How each trainer rank gets its microbatches: the DP replica's leader takes the training
samples in its batch plan from the rollout workers that built and keep them
(`read_training_samples`), then packs (`MicrobatchPacker`) and broadcasts each microbatch group
to the replica's other ranks as the engine takes it (`MicrobatchGroups`). The planner made the
plan from the samples' specs alone (`TrainingBatchPlanner`).

    controller --batch plan--> leader (pipeline stage 0, CP and TP rank 0)
    leader:       read samples (one call per worker) -> engine.forward_backward(microbatch_groups)
                                                          each group it takes: pack -> broadcast
    other ranks:                                        engine.forward_backward(microbatch_groups)
                                                          each group it takes: receive

Every rank of a replica trains on the same microbatches, so packing once per replica instead of
once per rank saves the pp * cp * tp - 1 other ranks' CPU, and they need no samples. Each group's
per-token tensors go by their own broadcasts on the replica group, over NCCL in GPU runs, and the
rest of its microbatches in one object broadcast (`broadcast_object_and_tensors`). Image files
travel in the object; every rank turns them into pixel values itself. With
`BaseRolloutWorker.Config.rdma_min_tensor_bytes` set, each worker's reply is one RDMA object of
all of the samples the leader takes from it, which the leader reads in one read
(`RDMAObject.read`).

When the next step's plan is already queued as this step's forward/backward starts (off-policy
runs), the controller has each leader start reading the next step's samples right after it
(`Trainer.start_reading_training_samples`), so the reads overlap the optimizer step.
"""

import asyncio
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torchtitan.components.data.multimodal.mrope import get_mrope_positions

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.data.padding import (
    append_padded_segment,
    pack_microbatch_fields,
)
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from torchtitan.config import Configurable
from torchtitan.models.common.mtp import get_mtp_token_counts
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.rollout.training_sample_builder import (
    TrainingSample,
    TrainingSampleSpec,
)
from torchtitan.rl.rollout.types import PromptImage, RolloutTurnID
from torchtitan.rl.transport import broadcast_object_and_tensors
from torchtitan.rl.transport.rdma_object import RDMAObject


@dataclass(kw_only=True, slots=True)
class TrainingMicrobatch(TokenizedTrainingMicrobatch):
    """Packed training microbatch for the RL trainer.

    Each training_sample's raw tokens (length N) are split into
    ``token_ids = raw[:-1]`` and ``labels = raw[1:]`` (both length
    N-1), matching the pre-training dataloader convention.

    With images, ``model_kwargs`` holds each distinct image of the microbatch once
    (`MicrobatchPacker._pack_image_inputs`, whose example draws the dedup):

        from the packer          image_files, image_file_sizes   the files, concatenated
                                 grid_thw                        one row per distinct image
                                 image_vision_bank_indices_T     each token's row in the image
                                                                 embeddings, -1 for text
                                 mrope_positions                 with build_mrope_positions
        after preprocess_images  pixel_values replaces image_files and image_file_sizes
    """

    generator_logprobs: torch.Tensor  # [T]
    temperature: torch.Tensor  # [T]
    loss_mask: torch.Tensor  # [T]
    advantages: torch.Tensor  # [T]
    generator_topk_token_ids: torch.Tensor | None = None  # [num_loss_tokens, k]
    """One row per True in loss_mask; `to_input_dict` expands them to [T, k] for the loss."""
    generator_topk_logprobs: torch.Tensor | None = None  # [num_loss_tokens, k]
    replays_kept_sets: bool = False
    """Whether the top-k rows are kept sets (top-k/top-p sampling), padded with -inf, which the
    loss replays: it receives them as ``generator_kept_token_ids`` and
    ``generator_kept_logprobs``."""
    vision_processor: VisionProcessor.Config | None = None
    """How `preprocess_images` turns ``model_kwargs["image_files"]`` into
    ``pixel_values``. None without images."""

    def preprocess_images(self) -> "TrainingMicrobatch":
        """This microbatch with its image files turned into pixel values, as the generator's
        `_preprocess_images` does for a request; unchanged without images.

        The packer ships each distinct image file once, concatenated into one uint8 tensor
        (``image_files``, split by ``image_file_sizes``): a Geometry3K file is ~15 KB, its
        float32 pixel values ~2.4 MB. Each trainer rank calls this on each microbatch it packs
        (the DP replica's leader) or receives (the other ranks) (`MicrobatchGroups`), and
        each file becomes pixel values on the CPU, as in the SFT dataloader (`VisionProcessor.resize_and_normalize`, then `patchify_all`).
        """
        if "image_files" not in self.model_kwargs:
            return self
        assert self.vision_processor is not None
        processor = self.vision_processor.build()
        model_kwargs = dict(self.model_kwargs)
        image_files = model_kwargs.pop("image_files")
        file_sizes = model_kwargs.pop("image_file_sizes")
        pixel_values, grid_thw = processor.patchify_all(
            [
                processor.resize_and_normalize(file.numpy().tobytes())[0]
                for file in image_files.split(file_sizes.tolist())
            ]
        )
        # Placeholders and M-RoPE positions follow the prompts' grids (from the file
        # headers), the pixel values the decoded images.
        prompt_grid_thw = model_kwargs["grid_thw"]
        if not torch.equal(grid_thw, prompt_grid_thw):
            index = int((grid_thw != prompt_grid_thw).any(-1).nonzero()[0])
            raise ValueError(
                f"Image file {index} resizes to grid {grid_thw[index].tolist()}, but its "
                f"prompt has {prompt_grid_thw[index].tolist()}; the renderer and the "
                "trainer must use the same vision processor."
            )
        model_kwargs["pixel_values"] = pixel_values
        return replace(self, model_kwargs=model_kwargs)

    def as_input_dict(self) -> dict[str, Any]:
        """Return the model inputs plus the per-token RL loss arguments.

        ``preprocess_inputs`` shards ``loss_kwargs`` like the labels and
        returns them separately for the loss. Top-k rows stay one per loss
        token until ``to_input_dict``.
        """
        loss_kwargs = {
            "generator_logprobs": self.generator_logprobs,
            "temperature": self.temperature,
            "loss_mask": self.loss_mask,
            "advantages": self.advantages,
        }
        if self.generator_topk_token_ids is not None:
            token_ids_key, logprobs_key = self._row_keys()
            loss_kwargs[token_ids_key] = self.generator_topk_token_ids
            loss_kwargs[logprobs_key] = self.generator_topk_logprobs
        # Explicit base call: zero-argument super() fails in slots=True dataclasses.
        return {
            **TokenizedTrainingMicrobatch.as_input_dict(self),
            "loss_kwargs": loss_kwargs,
        }

    def to_input_dict(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> dict[str, Any]:
        """Move the inputs to ``device``, then expand the top-k to one row per token.

        Expanding after the move copies only the loss-token rows to ``device``.

        Example:

            loss_mask                = [False, True, True, False]
            generator_topk_token_ids = [[5, 6], [7, 8]]
            # -> generator_topk_token_ids = [[0, 0], [5, 6], [7, 8], [0, 0]]
        """
        if self.generator_topk_token_ids is not None:
            # masked_scatter_ ignores surplus rows; check while the mask is on the host (no sync).
            assert self.generator_topk_token_ids.shape[0] == int(self.loss_mask.sum())
        input_dict = TokenizedTrainingMicrobatch.to_input_dict(
            self, device, non_blocking=non_blocking
        )
        if self.generator_topk_token_ids is not None:
            loss_kwargs = input_dict["loss_kwargs"]
            loss_mask = loss_kwargs["loss_mask"].unsqueeze(-1)
            for key in self._row_keys():
                loss_rows = loss_kwargs[key]
                rows = loss_rows.new_zeros(loss_mask.shape[0], loss_rows.shape[1])
                # masked_scatter_, unlike indexing with the mask, needs no host sync on CUDA.
                loss_kwargs[key] = rows.masked_scatter_(loss_mask, loss_rows)
        return input_dict

    def _row_keys(self) -> tuple[str, str]:
        """The loss's keyword arguments for the top-k rows."""
        if self.replays_kept_sets:
            return "generator_kept_token_ids", "generator_kept_logprobs"
        return "generator_topk_token_ids", "generator_topk_logprobs"


# Per-field pad values + dtypes for a packed row.
_PAD_VALUES: dict[str, int | float | bool] = {
    "input_ids": 0,  # overwritten with pad_id in __init__-bound builds
    "labels": 0,
    "generator_logprobs": 0.0,
    "loss_mask": False,
    "advantages": 0.0,
}
_DTYPES: dict[str, torch.dtype] = {
    "input_ids": torch.int64,
    "labels": torch.int64,
    "generator_logprobs": torch.float32,
    "loss_mask": torch.bool,
    "advantages": torch.float32,
}


# TODO(async-rl): move the image path (`_pack_image_inputs`, the `images` branches) into a
#   `MicrobatchPacker` subclass for images, which `Trainer.Config.microbatch_packer` selects.
class MicrobatchPacker(Configurable):
    """Pack training samples into one DP rank's fixed-size `TrainingMicrobatch`.

    The bytes half of batching: the training batch planner plans which samples share a microbatch
    from their specs (`TrainingBatchPlan`), and each trainer DP replica's leader packs each
    microbatch of its batch plan here from the samples it reads (`MicrobatchGroups`).

    Example:
        packer = MicrobatchPacker.Config().build(
            num_tokens_per_microbatch_per_dp_rank=8,
            max_context_length=8,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
            vision_processor=None,
            build_mrope_positions=False,
        )
        packer.pack([sample_a, sample_b]).input  # [8]: both samples, then padding
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        per_sample_pad_multiple: int = 1
        """Pad each sample to this multiple after shifting labels, before packing.
        1 leaves lengths unchanged. Used by flex attention in batch-invariant mode
        so that block boundaries align regardless of batch composition."""
        num_mtp_layers: int = 0
        """Model-derived MTP depth used while preparing token counts."""


        def __post_init__(self) -> None:
            if self.num_mtp_layers < 0:
                raise ValueError("num_mtp_layers must be non-negative")
            if self.per_sample_pad_multiple < 1:
                raise ValueError("per_sample_pad_multiple must be positive")

    def __init__(
        self,
        config: Config,
        *,
        num_tokens_per_microbatch_per_dp_rank: int,
        max_context_length: int,
        pad_id: int,
        temperature: float,
        num_topk_logprobs: int,
        replays_kept_sets: bool,
        vision_processor: VisionProcessor.Config | None,
        build_mrope_positions: bool,
    ) -> None:
        """``build_mrope_positions``: give microbatches with images 3D M-RoPE positions
        (``mrope_positions``), for a trainer model whose image tokens take them
        (`MultimodalModel.Config.uses_mrope_positions`); the controller sets it."""
        self._num_tokens_per_microbatch = num_tokens_per_microbatch_per_dp_rank
        self._max_context_length = max_context_length
        self._pad_id = pad_id
        self._temperature = temperature
        self._per_sample_pad_multiple = config.per_sample_pad_multiple
        self._num_mtp_layers = config.num_mtp_layers
        self._num_topk_logprobs = num_topk_logprobs
        self._replays_kept_sets = replays_kept_sets
        self._build_mrope_positions = build_mrope_positions
        self._vision_processor = (
            None if vision_processor is None else vision_processor.build()
        )

    def pack(self, training_samples: list[TrainingSample]) -> TrainingMicrobatch:
        """Concatenate samples into one fixed-size local microbatch.

        - Labels and logits are shifted
        -`positions` restart at 0 per sample

        Example:

            # Two three-token samples in an eight-token local microbatch.
            input_ids = [10, 11, 20, 21, 0, 0, 0, 0]
            labels    = [11, 12, 21, 22, 0, 0, 0, 0]
            positions = [ 0,  1,  0,  1, 0, 1, 2, 3]
        """
        pad_values = {**_PAD_VALUES, "input_ids": self._pad_id, "labels": self._pad_id}
        packed_fields: dict[str, list[np.ndarray]] = {
            key: [] for key in (*pad_values, "positions", "padding_mask")
        }
        sample_lens: list[int] = []

        # Shift labels/logits and pad to per_sample_pad_multiple.
        for training_sample in training_samples:
            sample = {
                "input_ids": training_sample.token_ids[:-1],
                "labels": training_sample.token_ids[1:],
                "generator_logprobs": training_sample.logprobs[1:],
                "loss_mask": training_sample.loss_mask[1:],
                "advantages": training_sample.advantage[1:],
            }
            sample_len = append_padded_segment(
                packed_fields,
                sample,
                per_sample_pad_multiple=self._per_sample_pad_multiple,
                pad_values=pad_values,
                padding_mask=None,
            )
            sample_lens.append(sample_len)

        packed = pack_microbatch_fields(
            packed_fields,
            num_tokens=self._num_tokens_per_microbatch,
            max_context_length=self._max_context_length,
            fill_values=pad_values,
            dtypes=_DTYPES,
            pin_memory=False,
        )
        generator_logprobs = packed["generator_logprobs"]
        loss_mask = packed["loss_mask"]
        topk_token_ids = topk_logprobs = None
        if self._num_topk_logprobs > 0:
            for training_sample in training_samples:
                # to_input_dict scatters one row per True in loss_mask; a wrong count shifts later rows.
                # The rows need no [1:] shift like the fields above: a sample's first token is a
                # prompt token, which has no row.
                num_loss_tokens = int(training_sample.loss_mask[1:].sum())
                num_rows = (
                    0
                    if training_sample.topk_token_ids is None
                    else len(training_sample.topk_token_ids)
                )
                if num_rows != num_loss_tokens:
                    # TODO: drop only this rollout (a TrainingSampleBuilder drop reason) instead: this
                    # raise ends the run. Not done yet: a mismatch means a generator or Verifiers
                    # bug, and none is known.
                    raise ValueError(
                        f"{training_sample.rollout_id.to_string()} has {num_rows} top-k rows "
                        f"for {num_loss_tokens} loss tokens"
                    )
                if self._replays_kept_sets:
                    _check_kept_sets(training_sample)
            # The [0, k] seed gives an empty microbatch [0, k] rows; np.concatenate rejects an empty list.
            k = self._num_topk_logprobs
            topk_token_ids = torch.from_numpy(
                np.concatenate(
                    [np.zeros((0, k), dtype=np.int32)]
                    + [sample.topk_token_ids for sample in training_samples],
                    dtype=np.int32,
                )
            )
            topk_logprobs = torch.from_numpy(
                np.concatenate(
                    [np.zeros((0, k), dtype=np.float32)]
                    + [sample.topk_logprobs for sample in training_samples],
                    dtype=np.float32,
                )
            )
        positions_tensor = packed["positions"]
        padding_mask_tensor = packed["padding_mask"]
        loss_token_counts, routing_token_counts = get_mtp_token_counts(
            target_mask=loss_mask & torch.isfinite(generator_logprobs),
            positions=positions_tensor,
            padding_mask=padding_mask_tensor,
            num_mtp_layers=self._num_mtp_layers,
        )
        model_kwargs = {}
        vision_processor = None
        if any(sample.images for sample in training_samples):
            # The controller gives the packer the renderer's vision processor.
            assert self._vision_processor is not None
            model_kwargs = self._pack_image_inputs(
                training_samples,
                processor=self._vision_processor,
                sample_lens=sample_lens,
                positions=positions_tensor,
            )
            vision_processor = self._vision_processor.config
        return TrainingMicrobatch(
            input=packed["input_ids"],
            labels=packed["labels"],
            positions=positions_tensor,
            generator_logprobs=generator_logprobs,
            # TODO: support per-turn temperature: record it on each RolloutTurn and carry it
            # per token like generator_logprobs, instead of the run's sampling temperature.
            temperature=torch.full_like(generator_logprobs, self._temperature),
            loss_mask=loss_mask,
            advantages=packed["advantages"],
            padding_mask=padding_mask_tensor,
            loss_token_counts=loss_token_counts,
            routing_token_counts=routing_token_counts,
            model_kwargs=model_kwargs,
            vision_processor=vision_processor,
            generator_topk_token_ids=topk_token_ids,
            generator_topk_logprobs=topk_logprobs,
            replays_kept_sets=self._replays_kept_sets,
        )

    def _pack_image_inputs(
        self,
        training_samples: list[TrainingSample],
        *,
        processor: VisionProcessor,
        sample_lens: list[int],
        positions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Build a packed microbatch's image model inputs: each distinct image file once, its
        grid, each placeholder token's row in the image embeddings (-1 for text), and with
        `build_mrope_positions` 3D M-RoPE positions.

        The samples of a GRPO group show the same images. They are deduped in two steps: the
        training batch planner plans a group's samples into the same microbatch (step 1), then the
        packer ships and the trainer encodes each distinct image of a microbatch once (step 2,
        here). Example: one step of 2 groups x 2 samples on 2 DP ranks, image k in group g0 and
        image m in group g1, each placeholder token drawn as its image's letter:

            samples       a0: t k k k t t     a1: t k k k t t t      (group g0)
                          b0: t m m t t       b1: t m m t t t        (group g1)

            1. `_pack_with_lpt` picks each sample's microbatch, preferring one that already
               holds the sample's image:
                          rank 0: [a0 a1]  rank 1: [b0 b1]     k and m each encoded once
               instead of rank 0: [a0 b0]  rank 1: [a1 b1]     k and m each encoded on both ranks

            2. This method builds rank 0's image inputs. The image embeddings (the model's
               "vision bank") are the vision encoder's output for the microbatch's distinct
               images, stacked in order, one row per image token; each token gets its row:
                          tokens       t  k k k  t  t | t  k k k  t  t  t | pad
                          rows        -1  0 1 2 -1 -1 |-1  0 1 2 -1 -1 -1 |  -1   image_vision_bank_indices_T
                          image_files  [file k]    each distinct image (by hash) once, ~15 KB
                          grid_thw     [grid of k]

            3. `TrainingMicrobatch.preprocess_images`, on the trainer: file k ->
               resize_and_normalize -> patchify_all -> pixel_values (~2.4 MB of float32),
               once per distinct image.

            4. The model encodes k once into embedding rows [e0 e1 e2], and each placeholder
               token takes its row: tokens 1 and 7 both take e0 (`gather_vision_embeds`).

        Placement follows the renderer's placeholder ranges, not the token ids: the policy can
        sample the placeholder id in a completion, where it is text. ``mrope_positions`` (with
        `build_mrope_positions`) restart per sample, like ``positions``; text and padding repeat
        the 1D position on all three axes. Without images the model uses ``positions`` (the
        same values) and runs its dummy vision forward, so every DP rank still runs the encoder.

        Args:
            training_samples: The packed samples, in packing order.
            processor: The vision processor the renderer computed the grids with.
            sample_lens: Packed length of each sample (input tokens + alignment padding).
            positions: The microbatch's packed 1D positions, padding included.
        """
        merge = processor.config.spatial_merge_size
        bank_rows = np.full(len(positions), -1, dtype=np.int64)
        bank_start_by_hash: dict[str, int] = {}
        # Each distinct image of the microbatch once, in the order of their embedding rows:
        # the trainer encodes these, and every placeholder token takes its row.
        distinct_images: list[PromptImage] = []
        num_bank_rows = 0
        mrope_positions = (
            positions.unsqueeze(1).repeat(1, 3) if self._build_mrope_positions else None
        )
        start = 0
        for training_sample, sample_len in zip(
            training_samples, sample_lens, strict=True
        ):
            for image, placeholder in zip(
                training_sample.images, training_sample.image_placeholders, strict=True
            ):
                # A run's embedding rows follow its placeholder count, the vision encoder's
                # embeddings the grid, and the gather does not check that they agree.
                num_tokens = processor.num_placeholder_tokens(image.grid_thw)
                if placeholder.length != num_tokens:
                    raise ValueError(
                        f"Image {image.hash_value} ({image.source_path}): grid {image.grid_thw} "
                        f"gives {num_tokens} tokens, but the prompt has "
                        f"{placeholder.length} placeholders; the renderer and the trainer "
                        "must use the same vision processor."
                    )
                if image.hash_value not in bank_start_by_hash:
                    bank_start_by_hash[image.hash_value] = num_bank_rows
                    distinct_images.append(image)
                    num_bank_rows += num_tokens
                bank_start = bank_start_by_hash[image.hash_value]
                token = start + placeholder.offset
                bank_rows[token : token + num_tokens] = np.arange(
                    bank_start, bank_start + num_tokens
                )
            if training_sample.images and mrope_positions is not None:
                mrope_positions[start : start + sample_len] = get_mrope_positions(
                    sample_len,
                    [
                        (placeholder.offset, (t, h // merge, w // merge))
                        for (t, h, w), placeholder in zip(
                            (image.grid_thw for image in training_sample.images),
                            training_sample.image_placeholders,
                            strict=True,
                        )
                    ],
                )
            start += sample_len
        image_inputs = {
            # The image files, concatenated; `TrainingMicrobatch.preprocess_images` turns
            # them into pixel values on the trainer.
            "image_files": torch.frombuffer(
                bytearray(b"".join(image.data for image in distinct_images)),
                dtype=torch.uint8,
            ),
            "image_file_sizes": torch.tensor(
                [len(image.data) for image in distinct_images], dtype=torch.int64
            ),
            "grid_thw": torch.tensor(
                [image.grid_thw for image in distinct_images], dtype=torch.int64
            ),
            "image_vision_bank_indices_T": torch.from_numpy(bank_rows),
        }
        if mrope_positions is not None:
            image_inputs["mrope_positions"] = mrope_positions
        return image_inputs


def _check_kept_sets(training_sample: TrainingSample) -> None:
    """Raise unless each scored loss token's row is its whole kept set; a row that lost a kept
    token (e.g. an engine keeping ties past top_k) would bias the replayed ratios silently.

        label 3, ids [3, 4, 0], logprobs [log .75, log .25, -inf]   OK
        label 3, ids [3, 4, 0], logprobs [log .75, -inf, -inf]      raises: mass .75
        label 3, ids [5, 4, 0], logprobs [log .75, log .25, -inf]   raises: no label
        generator logprob NaN (the loss drops the token)            not checked
    """
    if training_sample.topk_token_ids is None:  # no loss tokens
        return

    loss_mask = training_sample.loss_mask[1:]
    labels = training_sample.token_ids[1:][loss_mask]
    scored = np.isfinite(training_sample.logprobs[1:][loss_mask])
    kept = training_sample.topk_logprobs != -np.inf
    label_counts = ((training_sample.topk_token_ids == labels[:, None]) & kept).sum(-1)
    log_mass = np.logaddexp.reduce(training_sample.topk_logprobs, axis=-1)

    # Rows are fp32 logprobs renormalized over the kept set: 1e-3 leaves room for rounding.
    is_bad = scored & ((label_counts != 1) | (np.abs(log_mass) > 1e-3))
    if is_bad.any():
        row = int(np.flatnonzero(is_bad)[0])
        raise ValueError(
            f"{training_sample.rollout_id.to_string()}: a top-k row is not its token's whole "
            f"kept set ({int(is_bad.sum())} rows). First, loss token {row}: label {labels[row]} "
            f"kept {label_counts[row]} times (needs 1), mass {np.exp(log_mass[row]):.6f} (needs 1)"
        )


def _check_token_counts(
    microbatch: TrainingMicrobatch,
    training_samples: list[TrainingSample],
    *,
    name: str,
) -> None:
    """Raise unless `microbatch`'s token counts are its samples' own counts summed
    (`TrainingSample.loss_token_counts`, `routing_token_counts`). The planner sums the same
    counts into the step's loss normalizer (`TrainingBatchPlan.global_loss_token_counts`), so a
    sample that packs to other counts than it carries would scale the loss silently."""
    for kind, packed_counts, sample_counts in (
        (
            "loss",
            microbatch.loss_token_counts,
            [sample.loss_token_counts for sample in training_samples],
        ),
        (
            "routing",
            microbatch.routing_token_counts,
            [sample.routing_token_counts for sample in training_samples],
        ),
    ):
        packed = packed_counts.reshape(-1).tolist()
        planned = (
            np.array(sample_counts, dtype=np.int64).reshape(-1, len(packed)).sum(0)
        )
        if packed != planned.tolist():
            raise ValueError(
                f"{name} packs {kind} token counts {packed}, but its samples' counts sum to "
                f"{planned.tolist()}"
            )


async def read_training_samples(
    rollout_workers: Sequence[Any],
    batch_plan: list[list[list[TrainingSampleSpec]]],
) -> list[list[list[TrainingSample]]]:
    """Every training sample of a DP replica's batch plan
    (`TrainingBatchPlan.microbatch_groups_for_dp_rank`), laid out like it ([group][microbatch] ->
    samples), from the rollout worker that keeps it (`rollout_workers[spec.worker_rank]`): one
    `get_training_samples` call per worker, all in flight together, and one read per RDMA reply
    (`RDMAObject.read`).

    Example:
        # specs: a and c kept by worker 3, b by worker 1, d by worker 0
        await read_training_samples(rollout_workers, batch_plan)
        # three calls at once: worker 3 returns [a, c], worker 1 [b], worker 0 [d]
    """
    sample_ids_by_worker_rank: dict[int, list[RolloutTurnID]] = {}
    for microbatch_group in batch_plan:
        for microbatch_specs in microbatch_group:
            for spec in microbatch_specs:
                sample_ids_by_worker_rank.setdefault(spec.worker_rank, []).append(
                    spec.rollout_id
                )

    async def take(
        worker_rank: int, sample_ids: list[RolloutTurnID]
    ) -> list[TrainingSample]:
        reply = await rollout_workers[worker_rank].get_training_samples.call_one(
            sample_ids=sample_ids
        )
        if isinstance(reply, RDMAObject):
            return await reply.read()
        return reply

    replies = await asyncio.gather(
        *(
            take(worker_rank, sample_ids)
            for worker_rank, sample_ids in sample_ids_by_worker_rank.items()
        )
    )
    samples_by_id = {
        sample.rollout_id: sample for samples in replies for sample in samples
    }
    return [
        [
            [samples_by_id.pop(spec.rollout_id) for spec in microbatch_specs]
            for microbatch_specs in microbatch_group
        ]
        for microbatch_group in batch_plan
    ]


# The per-token tensors that go by their own broadcasts, on the device. The rest of each
# microbatch goes in the object broadcast: loss_mask (`to_input_dict` checks it on the host),
# padding_mask, the token counts and model_kwargs (image files).
_BROADCAST_FIELDS = (
    "input",
    "labels",
    "positions",
    "generator_logprobs",
    "temperature",
    "advantages",
    "generator_topk_token_ids",
    "generator_topk_logprobs",
)


_TIME_NAMES = ("read_training_samples", "pack_microbatches", "broadcast_microbatches")


def _preprocess_images(
    microbatches: list[TrainingMicrobatch],
) -> list[TrainingMicrobatch]:
    return [microbatch.preprocess_images() for microbatch in microbatches]


class MicrobatchGroups:
    """This rank's microbatch groups for one step, built one group at a time as
    `TrainingEngine.forward_backward` iterates them: the leader packs group i and broadcasts it on
    the replica group (`build_dp_replica_group`), and every rank turns its image files into pixel
    values. A replica of one rank (no group) keeps its packed microbatches.

    Each rank receives group i + 1 (the leader packs and broadcasts it) before it hands group i to
    the engine, and a thread turns group i + 1's image files into pixel values while the engine
    trains on group i: on the engine's thread, decoding would hold back the forward/backward.
    With `preprocess_microbatch_groups_lazily`, the engine takes group i + 1 after it has queued
    group i's forward/backward, so building it overlaps that work on the GPU:

        this thread:  receive 0, receive 1 | queue fwd/bwd 0 | receive 2 | queue fwd/bwd 1 | ...
        pool thread:     images 0, images 1 ..................| images 2 ...............
        GPU:                               | fwd/bwd 0 .......................| fwd/bwd 1 ...

    Without it, the engine takes every group before its first forward, as from a list. One pass
    only (as `RDMAMicrobatchPrefetcher` on main).

    `training_samples` are the leader's (`read_training_samples`), None on the other ranks. A
    leader whose read failed passes `read_error`, and a leader that fails to pack group k
    broadcasts its error at group k, so that every rank of the replica raises there. `times` is
    set once the pass ends: the leader's seconds for each name in `_TIME_NAMES`, on every rank
    (under PP, the last stage reports them).
    """

    def __init__(
        self,
        training_samples: list[list[list[TrainingSample]]] | None,
        *,
        num_microbatch_groups: int,
        microbatch_packer: MicrobatchPacker,
        replica_group: dist.ProcessGroup | None,
        device: torch.device,
        read_s: float = 0.0,
        read_error: BaseException | None = None,
    ) -> None:
        self._training_samples = training_samples
        self._num_microbatch_groups = num_microbatch_groups
        self._microbatch_packer = microbatch_packer
        self._replica_group = replica_group
        self._device = device
        self._read_s = read_s
        self._read_error = read_error
        self._is_leader = training_samples is not None or read_error is not None
        self._pack_s = self._broadcast_s = 0.0
        self.times: dict[str, float] | None = None
        # The broadcasts run on their own stream: broadcast_object_list reads the object's size
        # on the host (`.item()`), which on the compute stream would wait for the forward/backward
        # queued before it.
        self._broadcast_stream = (
            torch.Stream(device=device)
            if replica_group is not None and device.type != "cpu"
            else None
        )

    def __len__(self) -> int:
        return self._num_microbatch_groups

    def __iter__(self) -> Iterator[list[TrainingMicrobatch]]:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preprocess_images")
        preprocessing: deque[Future[list[TrainingMicrobatch]]] = deque()
        num_received = 0
        try:
            for index in range(self._num_microbatch_groups):
                # The span is what the engine waits for this group.
                with sl.log_trace_span("wait_for_microbatch"):
                    # Receive up to group index + 1, so that the thread preprocesses it while the
                    # engine trains on this group.
                    while num_received < min(index + 2, self._num_microbatch_groups):
                        microbatches = self._receive(num_received)
                        preprocessing.append(
                            pool.submit(_preprocess_images, microbatches)
                        )
                        num_received += 1
                    microbatch_group = preprocessing.popleft().result()
                yield microbatch_group
        finally:
            # On a failed step, the queued group is cancelled; the running one finishes.
            pool.shutdown(cancel_futures=True)
        times = [self._read_s, self._pack_s, self._broadcast_s]
        if self._replica_group is not None:
            with self._on_broadcast_stream():
                times_tensor = torch.tensor(times, device=self._device)
                dist.broadcast(times_tensor, group=self._replica_group, group_src=0)
                times = times_tensor.tolist()
        self.times = dict(zip(_TIME_NAMES, times, strict=True))

    def _on_broadcast_stream(self) -> AbstractContextManager:
        stream = self._broadcast_stream
        return stream if stream is not None else nullcontext()

    def _receive(self, index: int) -> list[TrainingMicrobatch]:
        """Group `index` on this rank: packed by the leader, then broadcast on the replica group."""
        microbatches: Any = None
        if self._is_leader:
            start = time.perf_counter()
            microbatches = self._pack(index)
            self._pack_s += time.perf_counter() - start
        if self._replica_group is not None:
            start = time.perf_counter()
            microbatches = self._broadcast(index, microbatches)
            self._broadcast_s += time.perf_counter() - start
        return microbatches

    def _pack(self, index: int) -> list[TrainingMicrobatch]:
        """The leader's microbatches of group `index`, each checked against its samples' token
        counts. On an error (or a failed read) the leader broadcasts it, so that the other ranks
        raise it at this group too, then raises it."""
        try:
            if self._read_error is not None:
                raise self._read_error
            assert self._training_samples is not None
            microbatches = []
            for position, samples in enumerate(self._training_samples[index]):
                microbatches.append(self._microbatch_packer.pack(samples))
                name = f"microbatch {position} of microbatch group {index}"
                _check_token_counts(microbatches[-1], samples, name=name)
            self._training_samples[index] = []
        except Exception as error:
            if self._replica_group is not None:  # The other ranks raise it too.
                message = f"{type(error).__name__}: {error}"
                broadcast_object_and_tensors(
                    message, group=self._replica_group, device=self._device
                )
            raise
        return microbatches

    def _broadcast(self, index: int, microbatches: Any) -> list[TrainingMicrobatch]:
        """Group `index` from the leader, which passes its packed `microbatches`, to every rank
        of the replica. The `_BROADCAST_FIELDS` tensors arrive on the device."""
        tensors: list[torch.Tensor] = []
        if self._is_leader:
            # The tensors go by their own broadcasts, with empty placeholders in the object.
            tensors = [
                getattr(microbatch, name)
                for microbatch in microbatches
                for name in _BROADCAST_FIELDS
                if getattr(microbatch, name) is not None
            ]
            microbatches = [
                replace(
                    microbatch,
                    **{
                        name: getattr(microbatch, name).new_empty(0)
                        for name in _BROADCAST_FIELDS
                        if getattr(microbatch, name) is not None
                    },
                )
                for microbatch in microbatches
            ]
        assert self._replica_group is not None
        with self._on_broadcast_stream():
            microbatches, tensors = broadcast_object_and_tensors(
                microbatches, tensors, group=self._replica_group, device=self._device
            )
        if self._broadcast_stream is not None:
            # The forward reads them on the compute stream.
            compute_stream = torch.accelerator.current_stream(self._device)
            compute_stream.wait_stream(self._broadcast_stream)
            for tensor in tensors:
                tensor.record_stream(compute_stream)
        if isinstance(microbatches, str):
            raise RuntimeError(
                "The DP replica's leader failed to read or pack microbatch group "
                f"{index}: {microbatches}"
            )
        received = iter(tensors)
        return [
            replace(
                microbatch,
                **{
                    name: next(received)
                    for name in _BROADCAST_FIELDS
                    if getattr(microbatch, name) is not None
                },
            )
            for microbatch in microbatches
        ]
