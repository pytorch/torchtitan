# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Collects trainable `TrainingSample`s until a group-count training batch is ready, then packs it.
`TrainingBatchBuilder` packs a `TrainingBatch` of `[num_microbatches][dp_degree]`
`TrainingMicrobatch`es;
"""

import asyncio
import heapq
import itertools
import logging
import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from torchtitan.components.data.balancing import packed_attention_cost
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
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import PromptImage, RolloutGroup
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleBuilder,
    TrainingSampleGroup,
)
from torchtitan.rl.transport.rdma_microbatch import RDMAMicrobatch
from torchtitan.tools.utils import round_up

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, slots=True)
class TrainingMicrobatch(TokenizedTrainingMicrobatch):
    """Packed training microbatch for the RL trainer.

    Each training_sample's raw tokens (length N) are split into
    ``token_ids = raw[:-1]`` and ``labels = raw[1:]`` (both length
    N-1), matching the pre-training dataloader convention.

    With images, ``model_kwargs`` holds each distinct image of the microbatch once
    (`TrainingBatchBuilder._pack_image_inputs`, whose example draws the dedup):

        from the builder         image_files, image_file_sizes   the files, concatenated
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
    allow_shared_prefixes: bool = False
    """True when ``share_prompt=True`` packed shared prompt prefixes in this microbatch."""
    vision_processor: VisionProcessor.Config | None = None
    """How `preprocess_images` turns ``model_kwargs["image_files"]`` into
    ``pixel_values``. None without images."""

    def preprocess_images(self) -> "TrainingMicrobatch":
        """This microbatch with its image files turned into pixel values, as the generator's
        `_preprocess_images` does for a request; unchanged without images.

        The training batch builder ships each distinct image file once, concatenated into one uint8
        tensor (``image_files``, split by ``image_file_sizes``): a Geometry3K file is ~15 KB, its
        float32 pixel values ~2.4 MB. The trainer calls this on each microbatch it receives (on the
        read-ahead thread with RDMA), and each file becomes pixel values on the CPU, as in the SFT
        dataloader (`VisionProcessor.resize_and_normalize`, then `patchify_all`).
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
        result = {
            **TokenizedTrainingMicrobatch.as_input_dict(self),
            "loss_kwargs": loss_kwargs,
        }
        if self.allow_shared_prefixes:
            result["allow_shared_prefixes"] = True
        return result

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


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    """Packed microbatches for one optimizer step.

    Example:
        # 5 training samples, effective length 5 each; 2 rows/rank, dp_degree=1
        # next-fit rows -> [[s5, s5], [s5, s5], [s5]] = 3 rows; rows_per_microbatch = 2 * 1 = 2
        # -> 2 microbatches (3 rows padded to 4 with one pad-only row), one per
        #    group without pipeline parallelism:
        #    microbatch_groups = [[[TrainingMicrobatch(input=[20])]],
        #                         [[TrainingMicrobatch(input=[20])]]]
        # The second microbatch contains one real row and one pad row.
        # global_loss_token_counts = per-objective loss-token counts
        # global_routing_token_counts = per-depth non-padding token counts
    """

    # [num_groups][num_microbatches_per_group][dp_degree]; under PP, each group runs as one
    # pipeline step. RDMAMicrobatches unless `rdma_min_tensor_bytes` is None.
    microbatch_groups: (
        list[list[list[TrainingMicrobatch]]] | list[list[list[RDMAMicrobatch]]]
    )
    global_loss_token_counts: torch.Tensor
    global_routing_token_counts: torch.Tensor
    metrics: list[m.Metric]
    group_ids: list[int]
    """Every consumed rollout group, including metric-only groups."""
    # one per packed training_sample; trainer computes policy_age at consume time
    min_policy_versions: list[int]


_MAX_CONSECUTIVE_UNTRAINABLE_BATCHES = 10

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


def assign_sorted_bins_to_dp_ranks(
    workloads: list[int], *, dp_degree: int, num_pp_microbatches: int
) -> list[list[int]]:
    """Assign D-wide rows of sorted bins to DP ranks within each G step.

    ``workloads`` is ordered from highest to lowest attention cost. For each
    row of D bins, give the heaviest bin to the rank with the lowest cost
    accumulated in this G step, the next to the next-lowest rank, and so on.
    Rank totals reset for the next G step; every rank receives exactly one
    bin from each of its M rows. This is a greedy heuristic: it does not
    guarantee a smaller maximum rank cost than alternating zig-zag. For M=1,
    keep the original global zig-zag rank order.

    Example:
        # D=2, M=3; the bins are already sorted by attention cost.
        assign_sorted_bins_to_dp_ranks(
            [20, 10, 9, 8, 7, 1], dp_degree=2, num_pp_microbatches=3
        )
        # -> [[0, 1], [3, 2], [5, 4]] (bin indices per rank, per row)
        # Rank totals are [29, 26], versus [35, 20] for zig-zag.
    """
    assert dp_degree > 0 and num_pp_microbatches > 0
    num_bins_per_step = dp_degree * num_pp_microbatches
    assert len(workloads) % num_bins_per_step == 0

    assignments: list[list[int]] = []
    for step_start in range(0, len(workloads), num_bins_per_step):
        rank_workloads = [0] * dp_degree
        for microbatch in range(num_pp_microbatches):
            row_start = step_start + microbatch * dp_degree
            rank_assignments = [0] * dp_degree
            # Preserve the original global zig-zag when M=1, and break ties
            # with the original within-step zig-zag when M>1.
            if num_pp_microbatches == 1:
                tie_direction = -1 if step_start // num_bins_per_step % 2 else 1
            else:
                tie_direction = -1 if microbatch % 2 else 1
            ranks_by_workload = sorted(
                range(dp_degree),
                key=lambda rank: (rank_workloads[rank], tie_direction * rank),
            )
            for offset, rank in enumerate(ranks_by_workload):
                bin_index = row_start + offset
                rank_assignments[rank] = bin_index
                rank_workloads[rank] += workloads[bin_index]
            assignments.append(rank_assignments)

    return assignments


class TrainingBatchBuilder(Configurable):
    """Accumulate `num_prompts_per_train_step` groups and packs
    `[num_microbatches][dp_degree]` flat `TrainingMicrobatch`es.

    Example:
        # num_prompts_per_train_step=2, dp_degree=2, 256 tokens/rank
        # The trigger is 2 trainable GROUPS, regardless of how many samples/tokens each contains.
        training_batch_builder = TrainingBatchBuilder.Config().build(
            num_tokens_per_microbatch_per_dp_rank=256,
            max_context_length=128,
            num_prompts_per_train_step=2,
            dp_degree=2,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
        )
        pending, _ = training_batch_builder.add_training_samples(training_sample_group=group0)
        batch, _ = training_batch_builder.add_training_samples(training_sample_group=group1)
        # pending is None; batch.microbatch_groups: [num_groups][1][2 ranks];
        # each RDMAMicrobatch reads back a TrainingMicrobatch with input: [256 tokens]

    With `rdma_min_tensor_bytes` set, it returns `RDMAMicrobatch`es read over NIXL.

    With `vision_processor` (`Controller.Config.vision_processor`, the one the renderer and
    the generator use), it packs the samples' images as model inputs: each image token's row
    in the image embeddings, and with `build_mrope_positions` M-RoPE positions.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        num_mtp_layers: int = 0
        """Model-derived MTP depth used while preparing token counts."""
        per_sample_pad_multiple: int = 1
        """Pad each sample to this multiple after shifting labels, before packing.
        1 leaves lengths unchanged. Used by flex attention in batch-invariant mode
        so that block boundaries align regardless of batch composition."""
        max_num_documents: int | None = None
        """Maximum non-padding document segments per local trainer microbatch.

        When unset, the trainer uses the microbatch token capacity as the
        CUDA-graph-safe metadata bound without imposing a tighter packing cap.
        """
        share_prompt: bool = False
        """Pack each GRPO prompt once per microbatch; its samples attend to that copy.

        Requires varlen full attention (and GDN on Qwen3.5) with ``max_num_documents=None``
        and ``per_sample_pad_multiple=1``, on a model that uses ``Decoder.preprocess_inputs``
        or Qwen3.5's (Kimi K2.7, Kimi K3, Muse Glimmer and Muse Spark don't), without
        context parallelism.
        """
        rdma_min_tensor_bytes: int | None = 1024
        """Send microbatch tensors of at least this many bytes as RDMA buffers (`RDMAMicrobatch`),
        not in the RPC message:
            None: every tensor in the message.
            1024 (default): tensors >= 1 KiB stay in the builder actor; token counts (8 B) and empty
            tensors go in the message.
        1 KiB because a read costs far more than sending a few bytes. Requires NIXL
        (`scripts/install_rl_env.sh`)."""
        training_sample_builder: TrainingSampleBuilder.Config = field(
            default_factory=TrainingSampleBuilder.Config
        )

        def __post_init__(self) -> None:
            if self.num_mtp_layers < 0:
                raise ValueError("num_mtp_layers must be non-negative")
            if self.per_sample_pad_multiple < 1:
                raise ValueError("per_sample_pad_multiple must be positive")
            if self.max_num_documents is not None and self.max_num_documents <= 0:
                raise ValueError("max_num_documents must be positive")
            if self.share_prompt and self.max_num_documents is not None:
                raise ValueError(
                    "share_prompt needs data-dependent attention metadata, so it "
                    "cannot be combined with max_num_documents."
                )
            if self.share_prompt and self.per_sample_pad_multiple > 1:
                raise ValueError(
                    "share_prompt does not support per_sample_pad_multiple > 1 yet."
                )
            if self.share_prompt and self.num_mtp_layers > 0:
                raise ValueError(
                    "share_prompt does not support num_mtp_layers > 0 yet."
                )
            if (
                self.rdma_min_tensor_bytes is not None
                and self.rdma_min_tensor_bytes < 1
            ):
                raise ValueError(
                    "rdma_min_tensor_bytes must be None or >= 1 (transports reject empty tensors), "
                    f"got {self.rdma_min_tensor_bytes}"
                )

    def __init__(
        self,
        config: Config,
        *,
        num_tokens_per_microbatch_per_dp_rank: int,
        max_context_length: int,
        num_prompts_per_train_step: int,
        dp_degree: int,
        num_pp_microbatches: int = 1,
        pad_id: int,
        temperature: float,
        num_topk_logprobs: int,
        replays_kept_sets: bool,
        vision_processor: VisionProcessor.Config | None = None,
        build_mrope_positions: bool = False,
    ) -> None:
        """``build_mrope_positions``: give microbatches with images 3D M-RoPE positions
        (``mrope_positions``), for a trainer model whose image tokens take them
        (`MultimodalModel.Config.uses_mrope_positions`); the controller sets it."""
        self._training_sample_builder = config.training_sample_builder.build()
        self.seq_len = max_context_length
        if num_tokens_per_microbatch_per_dp_rank < max_context_length:
            raise ValueError(
                "num_tokens_per_microbatch_per_dp_rank "
                f"({num_tokens_per_microbatch_per_dp_rank}) must be at least "
                f"max_context_length ({max_context_length})."
            )
        self._num_tokens_per_microbatch = num_tokens_per_microbatch_per_dp_rank
        self.pad_id = pad_id
        self._temperature = temperature
        self._num_topk_logprobs = num_topk_logprobs
        self._replays_kept_sets = replays_kept_sets
        self._per_sample_pad_multiple = config.per_sample_pad_multiple
        self._max_num_documents = config.max_num_documents
        self._share_prompt = config.share_prompt
        self._num_mtp_layers = config.num_mtp_layers
        self._build_mrope_positions = build_mrope_positions
        self._num_prompts_per_train_step = num_prompts_per_train_step
        self._dp_degree = dp_degree
        # Trainer PP runs this many consecutive microbatches per pipeline step.
        self._num_pp_microbatches = num_pp_microbatches
        self._groups_for_next_batch: list[TrainingSampleGroup] = []
        self._num_consecutive_zero_output_groups = 0
        self._rdma_min_tensor_bytes = config.rdma_min_tensor_bytes
        if self._rdma_min_tensor_bytes is not None:
            RDMAMicrobatch.start_owner()
        # Batches that trainer ranks may still read, oldest first; their pool ranges are reused only after drop().
        self._batches_being_read: deque[list[list[list[RDMAMicrobatch]]]] = deque()
        self._num_batches_registered = 0
        self._vision_processor = (
            None if vision_processor is None else vision_processor.build()
        )

    def _record_untrainable_groups(self, *, group_is_trainable: bool) -> None:
        """Fail when consecutive groups cannot contribute one training sample.

        Each ``num_prompts_per_train_step`` consecutive untrainable groups
        represents one complete untrainable batch. For a target of 8 groups,
        warn after each block of 8 and fail after 10 such batches (80 groups).
        Any trainable group resets the count.
        """
        # A useful group proves the pipeline is making progress, even before
        # enough useful groups have accumulated to form a complete batch.
        if group_is_trainable:
            self._num_consecutive_zero_output_groups = 0
            return

        self._num_consecutive_zero_output_groups += 1
        # Report once per group count that would normally produce a training step.
        if self._num_consecutive_zero_output_groups % self._num_prompts_per_train_step:
            return

        num_untrainable_batches = (
            self._num_consecutive_zero_output_groups // self._num_prompts_per_train_step
        )
        logger.warning(
            "Consecutive untrainable batches: %d/%d (%d rollout groups "
            "produced no trainable samples).",
            num_untrainable_batches,
            _MAX_CONSECUTIVE_UNTRAINABLE_BATCHES,
            self._num_consecutive_zero_output_groups,
        )
        if num_untrainable_batches < _MAX_CONSECUTIVE_UNTRAINABLE_BATCHES:
            return

        raise RuntimeError(
            f"{num_untrainable_batches} consecutive untrainable batches "
            f"({self._num_consecutive_zero_output_groups} rollout groups); "
            "check reward diversity and training-sample filters."
        )

    def add_group(
        self, *, rollout_group: RolloutGroup
    ) -> tuple[TrainingBatch | None, bool]:
        """Build one rollout group's training samples and add them; see `add_training_samples`."""
        with sl.log_trace_span("training_sample_builder"):
            training_sample_group = self._training_sample_builder.build_from_group(
                rollout_group=rollout_group
            )
        with sl.log_trace_span("training_batch_builder_pack"):
            return self.add_training_samples(
                training_sample_group=training_sample_group
            )

    def add_training_samples(
        self, *, training_sample_group: TrainingSampleGroup
    ) -> tuple[TrainingBatch | None, bool]:
        """Add one group and report whether any samples survive training batch builder filtering.

        Args:
            training_sample_group: One rollout group's trainable samples plus rollout metrics.

        Example:
            training_batch_builder = TrainingBatchBuilder.Config().build(
                num_tokens_per_microbatch_per_dp_rank=16384,
                max_context_length=2048,
                num_prompts_per_train_step=2,
                dp_degree=1,
                pad_id=0,
                temperature=1.0,
                num_topk_logprobs=0,
                replays_kept_sets=False,
            )
            training_batch_builder.add_training_samples(training_sample_group=group0)  # -> (None, True)
            training_batch_builder.add_training_samples(training_sample_group=group1)  # -> (TrainingBatch, True)
        """
        # Drop samples longer than seq_len, the model's context length
        samples = training_sample_group.training_samples
        kept = [s for s in samples if self.num_tokens_to_pack(s) <= self.seq_len]
        num_dropped = len(samples) - len(kept)
        if num_dropped:
            logger.warning(
                "TrainingBatchBuilder dropped %d/%d sample(s) exceeding seq_len=%d.",
                num_dropped,
                len(samples),
                self.seq_len,
            )
            training_sample_group = replace(
                training_sample_group,
                training_samples=kept,
                metrics=[
                    *training_sample_group.metrics,
                    m.Metric(
                        "training_batch_builder/num_samples_dropped_oversized",
                        m.Sum(float(num_dropped)),
                    ),
                ],
            )

        group_is_trainable = bool(training_sample_group.training_samples)
        # Keep every group, including groups made empty by rollout, builder, or
        # training batch builder filtering. Empty groups do not count toward the trainable-group
        # target, but they ride with the next training batch so its `group_ids`
        # covers every terminal input. The controller commits those IDs only
        # at the optimizer/checkpoint boundary; dropping an empty group here would
        # leave its dataloader entry pending forever.
        self._groups_for_next_batch.append(training_sample_group)
        self._record_untrainable_groups(group_is_trainable=group_is_trainable)
        num_trainable_groups = sum(
            bool(group.training_samples) for group in self._groups_for_next_batch
        )
        if num_trainable_groups < self._num_prompts_per_train_step:
            return None, group_is_trainable  # accumulate until one full batch is ready
        batch = self._pack_one_training_batch()
        if self._rdma_min_tensor_bytes is None:
            return batch, group_is_trainable

        # Trainer ranks read these tensors from this process. Microbatch indices
        # count rows across groups, in training order.
        microbatch_indices = itertools.count()
        rdma_microbatch_groups = [
            [
                [
                    RDMAMicrobatch.register(
                        microbatch,
                        min_bytes=self._rdma_min_tensor_bytes,
                        batch_index=self._num_batches_registered,
                        dp_rank=dp_rank,
                        microbatch_index=microbatch_index,
                    )
                    for dp_rank, microbatch in enumerate(row)
                ]
                for row, microbatch_index in zip(group, microbatch_indices)
            ]
            for group in batch.microbatch_groups
        ]
        self._num_batches_registered += 1
        self._batches_being_read.append(rdma_microbatch_groups)
        return (
            replace(batch, microbatch_groups=rdma_microbatch_groups),
            group_is_trainable,
        )

    async def maybe_release_oldest_batch(self) -> None:
        """Return the oldest batch's pool ranges for reuse; a no-op when `rdma_min_tensor_bytes` is None.

        Call once per trained batch, in training order, only after every rank's `forward_backward` returned:
        reused ranges would give in-flight reads newer data.
        """
        if self._rdma_min_tensor_bytes is None:
            return
        rdma_microbatch_groups = self._batches_being_read.popleft()
        await asyncio.gather(
            *(
                rdma_microbatch.drop()
                for group in rdma_microbatch_groups
                for row in group
                for rdma_microbatch in row
            )
        )

    def _pack_one_training_batch(self) -> TrainingBatch:
        """Pack the oldest accumulated groups (up to `num_prompts_per_train_step` trainable groups) into one batch."""
        (
            training_samples,
            metrics,
            num_rollout_groups,
            num_metric_only_groups,
            group_ids,
        ) = self._take_groups()
        assignments = self._assign_training_samples_to_microbatches(
            training_samples, num_pp_microbatches=self._num_pp_microbatches
        )
        microbatches = [
            [self._pack_training_samples(samples) for samples in rank_assignments]
            for rank_assignments in assignments
        ]
        global_loss_token_counts: torch.Tensor | None = None
        global_routing_token_counts: torch.Tensor | None = None
        for rank_microbatches in microbatches:
            for microbatch in rank_microbatches:
                if global_loss_token_counts is None:
                    global_loss_token_counts = torch.zeros_like(
                        microbatch.loss_token_counts
                    )
                    global_routing_token_counts = torch.zeros_like(
                        microbatch.routing_token_counts
                    )
                global_loss_token_counts.add_(microbatch.loss_token_counts)
                assert global_routing_token_counts is not None
                global_routing_token_counts.add_(microbatch.routing_token_counts)
        assert global_loss_token_counts is not None
        assert global_routing_token_counts is not None
        num_global_loss_tokens = int(global_loss_token_counts.reshape(-1)[0].item())
        num_response_tokens = sum(
            int(microbatch.loss_mask.sum().item())
            for rank_microbatches in microbatches
            for microbatch in rank_microbatches
        )
        num_pp_microbatches = self._num_pp_microbatches
        num_packed_real_tokens = int(global_routing_token_counts[0].item())
        return TrainingBatch(
            microbatch_groups=[
                microbatches[start : start + num_pp_microbatches]
                for start in range(0, len(microbatches), num_pp_microbatches)
            ],
            global_loss_token_counts=global_loss_token_counts,
            global_routing_token_counts=global_routing_token_counts,
            metrics=[
                *metrics,
                # Keep this response-level metric exact without adding a second
                # token-count field to TrainingBatch.
                m.Metric(
                    "loss/generator_logprob_nan_frac",
                    m.NoReduce(
                        (num_response_tokens - num_global_loss_tokens)
                        / max(num_response_tokens, 1)
                    ),
                ),
                *self._packing_metrics(
                    assignments,
                    training_samples,
                    num_rollout_groups,
                    num_metric_only_groups,
                    num_packed_real_tokens=num_packed_real_tokens,
                ),
            ],
            group_ids=group_ids,
            # Trainer computes policy_age from these at consume time (faithful to what it trains on).
            # min_policy_version is the oldest version this training_sample was sampled under.
            min_policy_versions=[
                training_sample.min_policy_version
                for training_sample in training_samples
            ],
        )

    def _take_groups(
        self,
    ) -> tuple[list[TrainingSample], list[m.Metric], int, int, list[int]]:
        """Pop accumulated groups oldest-first until `num_prompts_per_train_step` are taken."""
        taken_training_samples: list[TrainingSample] = []
        taken_metrics: list[m.Metric] = []
        num_trainable_groups = 0
        cut = 0
        for group in self._groups_for_next_batch:
            if num_trainable_groups >= self._num_prompts_per_train_step:
                break
            cut += 1
            taken_metrics.extend(group.metrics)
            if group.training_samples:
                num_trainable_groups += 1

        # Pack in group-id order so on-policy runs stay reproducible whatever the finish order.
        taken_groups = sorted(
            self._groups_for_next_batch[:cut], key=lambda taken: taken.group_id
        )
        for group in taken_groups:
            taken_training_samples.extend(group.training_samples)

        # surplus carried over
        self._groups_for_next_batch = self._groups_for_next_batch[cut:]
        num_metric_only_groups: int = cut - num_trainable_groups

        return (
            taken_training_samples,
            taken_metrics,
            num_trainable_groups,
            num_metric_only_groups,
            [group.group_id for group in taken_groups],
        )

    def _assign_training_samples_to_microbatches(
        self,
        training_samples: list[TrainingSample],
        *,
        num_pp_microbatches: int = 1,
    ) -> list[list[list[TrainingSample]]]:
        """Pack samples into an FFD-derived grid and balance its attention work.

        T is the token capacity per DP rank, D the DP degree, and M the number
        of PP microbatches per scheduling step. First-fit decreasing (FFD)
        determines B bins subject to T and max_num_documents. Each step has
        M * D slots, so G = ceil(B / (M * D)) steps form a ``[G][M][D]`` grid.
        Try longest-processing-time (LPT) packing: place longest samples first,
        preferring a feasible bin that already holds one of the sample's images,
        then the one with the highest padding-aware attention work, breaking
        ties by fewer packed tokens. If any
        sample cannot fit, discard the partial LPT assignment and reuse FFD,
        splitting its bins to fill the extra slots where possible (the FFD
        fallback ignores image affinity). Both paths
        have the same grid size and therefore the same total padding fraction.

        Sort the bins by padding-aware attention cost (see
        ``_attention_workload``), group consecutive bins into D-wide rows, and
        greedily assign each row's heaviest bin to the rank with the least
        cumulative cost in its G step. This heuristic does not guarantee an
        optimal or zig-zag-dominating maximum rank cost. With M=1 it preserves
        the original alternating rank order between G steps.

        This method returns the first two grid axes flattened as
        ``[G * M][D]``; the trainer runs each M consecutive microbatches as
        one pipeline step.
        """
        num_tokens_per_rank = self._num_tokens_per_microbatch

        # Step 1: find the bin count with FFD, retaining its fallback packing.
        ordered_chunks = sorted(
            self._split_into_chunks(training_samples),
            key=self._num_tokens_to_pack_chunk,
            reverse=True,
        )
        ffd_bins = self._first_fit_decreasing_chunks(ordered_chunks)

        # Step 2: make the [G][M][D] grid rectangular.
        num_bins_per_step = num_pp_microbatches * self._dp_degree
        assert num_bins_per_step > 0
        target_num_bins = (
            math.ceil(len(ffd_bins) / num_bins_per_step) * num_bins_per_step
        )

        # Step 3: repack across the entire grid, preserving the FFD bin count.
        bins = self._pack_with_lpt(ordered_chunks, target_num_bins=target_num_bins)
        if bins is None:
            bins = ffd_bins
            self._expand_bins_by_splitting(bins, target_num_bins=target_num_bins)

        # Step 4: estimate attention work, including tail padding.
        workloads = [self._attention_workload(bin_) for bin_ in bins]
        sorted_bin_indices = sorted(
            range(len(bins)), key=workloads.__getitem__, reverse=True
        )

        # Steps 5-6: keep adjacent bins together and balance their rank totals.
        bin_indices_by_rank = assign_sorted_bins_to_dp_ranks(
            [workloads[index] for index in sorted_bin_indices],
            dp_degree=self._dp_degree,
            num_pp_microbatches=num_pp_microbatches,
        )
        return [
            [bins[sorted_bin_indices[index]] for index in rank_indices]
            for rank_indices in bin_indices_by_rank
        ]

    def _first_fit_decreasing_chunks(
        self, ordered_chunks: list[list[TrainingSample]]
    ) -> list[list[TrainingSample]]:
        num_tokens_per_rank = self._num_tokens_per_microbatch
        ffd_bins: list[list[TrainingSample]] = []
        ffd_bin_num_tokens: list[int] = []

        for chunk in ordered_chunks:
            num_tokens = self._num_tokens_to_pack_chunk(chunk)
            destination = next(
                (
                    index
                    for index, bin_ in enumerate(ffd_bins)
                    if ffd_bin_num_tokens[index] + num_tokens <= num_tokens_per_rank
                    and (
                        self._max_num_documents is None
                        or len(bin_) + len(chunk) <= self._max_num_documents
                    )
                ),
                None,
            )
            if destination is None:
                ffd_bins.append([])
                ffd_bin_num_tokens.append(0)
                destination = len(ffd_bins) - 1

            ffd_bins[destination].extend(chunk)
            ffd_bin_num_tokens[destination] += num_tokens
        return ffd_bins

    def _attention_workload(self, training_samples: list[TrainingSample]) -> int:
        """Estimate document and tail-padding attention as squared lengths.

        ``packed_attention_cost`` of the bin's samples: padding positions reset
        at ``seq_len``, so even an empty bin costs
        ``(T // seq_len) * seq_len**2 + (T % seq_len)**2``.
        """
        # TODO(rl): Account for hybrid sliding-window or linear-attention layers, and for
        #   vision encoder work (distinct images per bin), which image affinity concentrates.
        if not self._share_prompt:
            return packed_attention_cost(
                [self.num_tokens_to_pack(sample) for sample in training_samples],
                num_tokens=self._num_tokens_per_microbatch,
                max_context_length=self.seq_len,
            )
        prompt_groups = self._group_by_prompt(training_samples)
        documents_workload = 0
        packed_tokens = 0
        for prompt_group in prompt_groups:
            shared = self._num_shared_tokens(prompt_group)
            packed_tokens += self._num_tokens_to_pack_chunk(prompt_group)
            documents_workload += shared**2 + sum(
                self.num_tokens_to_pack(sample) ** 2 - shared**2
                for sample in prompt_group
            )
        # No documents: packed_attention_cost then returns just the padding tail's cost.
        padding_workload = packed_attention_cost(
            [],
            num_tokens=max(self._num_tokens_per_microbatch - packed_tokens, 0),
            max_context_length=self.seq_len,
        )
        return documents_workload + padding_workload

    def _pack_with_lpt(
        self,
        ordered_chunks: list[list[TrainingSample]],
        *,
        target_num_bins: int,
    ) -> list[list[TrainingSample]] | None:
        """Put longest chunks first into a feasible bin that already holds one of their
        images, else into the highest-workload feasible bin.

        Image affinity lets the trainer encode the images of a GRPO group in fewer
        microbatches (step 1 in `_pack_image_inputs`'s example).
        Adding a sample cannot increase padding-aware attention work. Break
        workload ties by fewer packed tokens to spread full-length documents
        whose work exactly replaces one padding segment.
        Return None if token or document capacity blocks a sample; the caller
        then discards this partial assignment and uses the FFD fallback.
        """
        num_tokens_per_bin = self._num_tokens_per_microbatch
        bins: list[list[TrainingSample]] = [[] for _ in range(target_num_bins)]
        bin_num_tokens = [0] * target_num_bins
        bin_workloads = [self._attention_workload([])] * target_num_bins
        bin_image_hashes: list[set[str]] = [set() for _ in range(target_num_bins)]

        for chunk in ordered_chunks:
            num_tokens = self._num_tokens_to_pack_chunk(chunk)
            image_hashes = {
                image.hash_value for sample in chunk for image in sample.images
            }
            destination = max(
                (
                    index
                    for index, bin_ in enumerate(bins)
                    if bin_num_tokens[index] + num_tokens <= num_tokens_per_bin
                    and (
                        self._max_num_documents is None
                        or len(bin_) + len(chunk) <= self._max_num_documents
                    )
                ),
                # False for every bin when a sample has no images, so text samples pick
                # the same bin as before.
                key=lambda index: (
                    not image_hashes.isdisjoint(bin_image_hashes[index]),
                    bin_workloads[index],
                    -bin_num_tokens[index],
                ),
                default=None,
            )
            if destination is None:
                return None

            bins[destination].extend(chunk)
            bin_num_tokens[destination] += num_tokens
            bin_workloads[destination] = self._attention_workload(bins[destination])
            bin_image_hashes[destination] |= image_hashes

        return bins

    def _expand_bins_by_splitting(
        self,
        bins: list[list[TrainingSample]],
        *,
        target_num_bins: int,
    ) -> None:
        """Fill extra FFD grid slots from multi-sample bins when this lowers cost.

        A max-heap tracks each bin with more than one sample by attention
        workload. For every required bin, move a sample from the current
        heaviest donor only if it reduces the higher of the two bins' estimated
        costs, including padding. Filling stops at the new bin's
        token or document limit. Keeping one sample in every donor avoids
        replacing one empty bin with another.

        Every successful inner-loop iteration moves one sample. The outer loop
        either appends a non-empty bin or stops and pads the remaining slots, so
        neither loop can stall when no further redistribution is possible.
        """
        num_tokens_per_bin = self._num_tokens_per_microbatch
        donor_heap = [
            (-self._attention_workload(bin_), -len(bin_), index)
            for index, bin_ in enumerate(bins)
            if len(bin_) > 1
        ]
        heapq.heapify(donor_heap)

        while len(bins) < target_num_bins:
            new_bin: list[TrainingSample] = []
            new_bin_num_tokens = 0
            skipped_donors: list[tuple[int, int, int]] = []

            while donor_heap and (
                self._max_num_documents is None
                or len(new_bin) < self._max_num_documents
            ):
                negative_workload, _, donor_index = heapq.heappop(donor_heap)
                donor = bins[donor_index]
                donor_workload = -negative_workload
                new_bin_workload = self._attention_workload(new_bin)
                current_max_workload = max(donor_workload, new_bin_workload)
                best_move: tuple[int, int, int, int] | None = None
                for sample_index, sample in enumerate(donor):
                    num_tokens = self.num_tokens_to_pack(sample)
                    if new_bin_num_tokens + num_tokens > num_tokens_per_bin:
                        continue
                    donor_after = self._attention_workload(
                        donor[:sample_index] + donor[sample_index + 1 :]
                    )
                    new_bin_after = self._attention_workload([*new_bin, sample])
                    max_after = max(donor_after, new_bin_after)
                    if max_after >= current_max_workload:
                        continue
                    move = (max_after, -num_tokens, sample_index, donor_after)
                    if best_move is None or move < best_move:
                        best_move = move

                if best_move is None:
                    skipped_donors.append((negative_workload, -len(donor), donor_index))
                    continue

                _, negative_num_tokens, sample_index, donor_after = best_move
                num_tokens = -negative_num_tokens
                sample = donor[sample_index]
                donor.pop(sample_index)
                new_bin.append(sample)
                new_bin_num_tokens += num_tokens

                if len(donor) > 1:
                    heapq.heappush(
                        donor_heap,
                        (-donor_after, -len(donor), donor_index),
                    )

                # Filling the new bin can make a previously skipped move useful.
                for donor_entry in skipped_donors:
                    heapq.heappush(donor_heap, donor_entry)
                skipped_donors.clear()

            for donor_entry in skipped_donors:
                heapq.heappush(donor_heap, donor_entry)

            if not new_bin:
                break

            bins.append(new_bin)
            if len(new_bin) > 1:
                heapq.heappush(
                    donor_heap,
                    (-self._attention_workload(new_bin), -len(new_bin), len(bins) - 1),
                )

        bins.extend([] for _ in range(target_num_bins - len(bins)))

    def num_tokens_to_pack(self, training_sample: TrainingSample) -> int:
        """Tokens this training_sample contributes to a packed input.

        The loss-target split drops the last token (``input_ids = raw[:-1]``), and batch-invariant
        mode rounds the length up to ``per_sample_pad_multiple``.

        Example:

            # token_ids of length 6, per_sample_pad_multiple=1     -> 5
            # token_ids of length 6, per_sample_pad_multiple=8     -> 8
        """
        num_tokens = len(training_sample.token_ids) - 1
        return round_up(num_tokens, self._per_sample_pad_multiple)

    @staticmethod
    def _prompt_length(training_sample: TrainingSample) -> int:
        """Tokens before the first loss token (0 when all tokens are masked, e.g. overlong)."""
        loss_positions = np.flatnonzero(training_sample.loss_mask)
        return int(loss_positions[0]) if loss_positions.size else 0

    def _group_by_prompt(
        self, training_samples: list[TrainingSample]
    ) -> list[list[TrainingSample]]:
        """Group samples by shared initial prompt tokens when ``share_prompt`` is enabled."""
        if not self._share_prompt:
            return [[training_sample] for training_sample in training_samples]
        samples_by_prompt: dict[bytes, list[TrainingSample]] = {}
        solo: list[list[TrainingSample]] = []
        for training_sample in training_samples:
            prompt_len = self._prompt_length(training_sample)
            if prompt_len <= 1 or training_sample.images:
                solo.append([training_sample])
                continue
            key = np.asarray(training_sample.token_ids[:prompt_len]).tobytes()
            samples_by_prompt.setdefault(key, []).append(training_sample)
        return list(samples_by_prompt.values()) + solo

    def _num_shared_tokens(self, chunk: list[TrainingSample]) -> int:
        """Input tokens packed once per prompt group: prompt minus its last token."""
        if not self._share_prompt or len(chunk) <= 1 or chunk[0].images:
            return 0
        return max(self._prompt_length(chunk[0]) - 1, 0)

    def _num_tokens_to_pack_chunk(self, chunk: list[TrainingSample]) -> int:
        """Tokens packed for a chunk sharing one prompt."""
        num_shared = self._num_shared_tokens(chunk)
        return num_shared + sum(
            self.num_tokens_to_pack(sample) - num_shared for sample in chunk
        )

    def _split_into_chunks(
        self, training_samples: list[TrainingSample]
    ) -> list[list[TrainingSample]]:
        """Split each prompt group into microbatch-sized chunks via FFD."""
        if not self._share_prompt:
            return [[sample] for sample in training_samples]
        cap = self._num_tokens_per_microbatch
        chunks: list[list[TrainingSample]] = []
        for prompt_group in self._group_by_prompt(training_samples):
            if len(prompt_group) == 1:
                chunks.append(prompt_group)
                continue
            num_shared = max(self._prompt_length(prompt_group[0]) - 1, 0)
            group_chunks: list[list[TrainingSample]] = []
            group_chunk_tokens: list[int] = []
            for sample in sorted(
                prompt_group, key=self.num_tokens_to_pack, reverse=True
            ):
                new_tokens = self.num_tokens_to_pack(sample) - num_shared
                destination = next(
                    (
                        i
                        for i, used in enumerate(group_chunk_tokens)
                        if used + new_tokens <= cap
                    ),
                    None,
                )
                if destination is None:
                    group_chunks.append([sample])
                    group_chunk_tokens.append(num_shared + new_tokens)
                else:
                    group_chunks[destination].append(sample)
                    group_chunk_tokens[destination] += new_tokens
            chunks.extend(group_chunks)
        return chunks

    # TODO(async-rl): make packing pluggable -- a `Packer` protocol on `TrainingBatchBuilder.Config` (e.g. `TextPacker`)
    #   so callers swap logic per modality, and move the image path (`_pack_image_inputs`, the
    #   `images` branches) into an image packer.
    def _pack_training_samples(
        self, training_samples: list[TrainingSample]
    ) -> TrainingMicrobatch:
        """Concatenate samples into one fixed-size local microbatch.

        - Labels and logits are shifted
        - `positions` restart at 0 per sample (or at the shared prefix length when ``share_prompt=True``)

        Example:

            # Two three-token samples in an eight-token local microbatch.
            input_ids = [10, 11, 20, 21, 0, 0, 0, 0]
            labels    = [11, 12, 21, 22, 0, 0, 0, 0]
            positions = [ 0,  1,  0,  1, 0, 1, 2, 3]
        """
        pad_values = {**_PAD_VALUES, "input_ids": self.pad_id, "labels": self.pad_id}
        packed_fields: dict[str, list[np.ndarray]] = {
            key: [] for key in (*pad_values, "positions", "padding_mask")
        }
        sample_lens: list[int] = []

        # Only the first sample of each prompt group packs the shared prompt prefix.
        ordered_samples: list[TrainingSample] = []
        start_offsets: list[int] = []
        for prompt_group in self._group_by_prompt(training_samples):
            num_shared = self._num_shared_tokens(prompt_group)
            ordered_samples.extend(prompt_group)
            start_offsets.extend([0] + [num_shared] * (len(prompt_group) - 1))
        training_samples = ordered_samples

        # Shift labels/logits and pad to per_sample_pad_multiple.
        for training_sample, start in zip(ordered_samples, start_offsets, strict=True):
            sample = {
                "input_ids": training_sample.token_ids[:-1][start:],
                "labels": training_sample.token_ids[1:][start:],
                "generator_logprobs": training_sample.logprobs[1:][start:],
                "loss_mask": training_sample.loss_mask[1:][start:],
                "advantages": training_sample.advantage[1:][start:],
            }
            sample_len = append_padded_segment(
                packed_fields,
                sample,
                per_sample_pad_multiple=self._per_sample_pad_multiple,
                pad_values=pad_values,
                padding_mask=None,
                position_offset=start,
            )
            sample_lens.append(sample_len)

        packed = pack_microbatch_fields(
            packed_fields,
            num_tokens=self._num_tokens_per_microbatch,
            max_context_length=self.seq_len,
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
                    # raise escapes `add_group` and ends the run. Not done yet: a mismatch means a
                    # generator or Verifiers bug, and none is known.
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
            # The controller gives the training batch builder the renderer's vision processor.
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
            allow_shared_prefixes=self._share_prompt,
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

        The samples of a GRPO group show the same images. The training batch builder dedups them in
        two steps: it packs a group's samples into the same microbatch (step 1), then ships and
        encodes each distinct image of a microbatch once (step 2, here). Example: one step of 2
        groups x 2 samples on 2 DP ranks, image k in group g0 and image m in group g1, each
        placeholder token drawn as its image's letter:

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

    def _padding_fraction(
        self,
        *,
        num_microbatches: int,
        num_packed_real_tokens: int,
    ) -> float:
        num_tokens_per_rank = self._num_tokens_per_microbatch
        total_slots = num_microbatches * self._dp_degree * num_tokens_per_rank
        return (total_slots - num_packed_real_tokens) / total_slots

    def _packing_metrics(
        self,
        assignments: list[list[list[TrainingSample]]],
        training_samples: list[TrainingSample],
        num_rollout_groups: int,
        num_metric_only_groups: int,
        *,
        num_packed_real_tokens: int,
    ) -> list[m.Metric]:
        """Per-training-batch packing + count metrics. (policy age is logged at trainer consume time.)"""
        padding_frac = self._padding_fraction(
            num_microbatches=len(assignments),
            num_packed_real_tokens=num_packed_real_tokens,
        )
        share_metrics: list[m.Metric] = []
        if self._share_prompt:
            num_unshared = sum(len(sample.token_ids) - 1 for sample in training_samples)
            if num_unshared > 0:
                share_metrics.append(
                    m.Metric(
                        "train_batch/share_prompt_saved_token_frac",
                        m.NoReduce(1.0 - num_packed_real_tokens / num_unshared),
                    )
                )
        image_metrics = []
        if self._vision_processor is not None:
            # Images the trainer encodes (once per microbatch) vs images the samples show.
            num_encoded_images = sum(
                len({image.hash_value for sample in bin_ for image in sample.images})
                for row in assignments
                for bin_ in row
            )
            image_metrics = [
                m.Metric(
                    "train_batch/num_sample_images",
                    m.NoReduce(
                        float(sum(len(sample.images) for sample in training_samples))
                    ),
                ),
                m.Metric(
                    "train_batch/num_encoded_images",
                    m.NoReduce(float(num_encoded_images)),
                ),
            ]
        return [
            *image_metrics,
            *share_metrics,
            m.Metric(
                "train_batch/padding_frac",
                m.NoReduce(padding_frac),
            ),
            m.Metric(
                "train_batch/num_microbatches",
                m.NoReduce(float(len(assignments))),
            ),
            m.Metric(
                "train_batch/num_rollout_groups", m.NoReduce(float(num_rollout_groups))
            ),
            m.Metric(
                "train_batch/num_metric_only_groups",
                m.NoReduce(float(num_metric_only_groups)),
            ),
            m.Metric(
                "train_batch/num_training_samples",
                m.NoReduce(float(len(training_samples))),
            ),
        ]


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
