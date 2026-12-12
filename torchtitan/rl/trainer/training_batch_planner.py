# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Plans training steps from the training samples' specs (`TrainingBatchPlanner`). Each trainer
DP replica's leader then reads and packs its part of the plan (`read_training_samples`,
`MicrobatchGroups`).

    TrainingBatchPlanner:  group -> its training samples, kept here -> specs (`TrainingSampleSpec`)
                           specs -> plan the batch -> TrainingBatchPlan
    replica leader:        batch plan -> take its samples from the planner (by RDMA, one
                           `RDMAObject` per reply) -> `MicrobatchPacker.pack`
"""

import heapq
import logging
import math
from dataclasses import dataclass, field, replace

import torch

from torchtitan.components.data.balancing import packed_attention_cost
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.config import Configurable
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import RolloutGroup, RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleBuilder,
    TrainingSampleGroup,
    TrainingSampleSpec,
)
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import RDMAObject
from torchtitan.tools.utils import round_up

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainingBatchPlan:
    """One optimizer step, decided from specs alone: which training samples each microbatch
    packs, the step's global token counts, and the step's rollout groups and metrics.

    Example:
        # 2 DP ranks, one microbatch group of one microbatch, 3 samples from rollout groups 7 and 9
        TrainingBatchPlan(
            microbatch_groups=[[[[spec_a, spec_c], [spec_b]]]],
            global_loss_token_counts=tensor(41),
            global_routing_token_counts=tensor([60]),
            metrics=[...],
            group_ids=[7, 8, 9],          # rollout group 8 had no training sample
            trainable_group_ids=[7, 9],
            min_policy_versions=[3, 3, 4],
        )
    """

    microbatch_groups: list[list[list[list[TrainingSampleSpec]]]]
    """[num_groups][num_microbatches_per_group][dp_degree] -> the microbatch's specs, in packing
    order. Under PP, each group runs as one pipeline step; DP rank d trains the entries at
    index d."""
    global_loss_token_counts: torch.Tensor
    """int64: the specs' loss-token counts summed, a scalar without MTP layers, else
    [1 + num_mtp_layers] (as `get_mtp_token_counts` makes them). Each spec has its sample's
    counts (`TrainingSample.loss_token_counts`), so this equals the packed microbatches' counts
    summed."""
    global_routing_token_counts: torch.Tensor
    """int64 [1 + num_mtp_layers]: the specs' routing-token counts summed."""
    metrics: list[m.Metric]
    """The taken groups' metrics plus the step's packing metrics."""
    group_ids: list[int]
    """Every taken rollout group, including metric-only groups."""
    trainable_group_ids: list[int]
    """The groups in `group_ids` with training samples."""
    min_policy_versions: list[int]
    """One per planned sample: the oldest policy version it was sampled under."""

    def microbatch_groups_for_dp_rank(
        self, dp_rank: int
    ) -> list[list[list[TrainingSampleSpec]]]:
        """DP rank `dp_rank`'s part of the plan, which its replica's leader reads and packs
        (`read_training_samples`): [num_groups][num_microbatches_per_group] -> the microbatch's
        specs. In the class example, DP rank 1's part is `[[[spec_b]]]`."""
        return [[row[dp_rank] for row in group] for group in self.microbatch_groups]


_MAX_CONSECUTIVE_UNTRAINABLE_BATCHES = 10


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


class TrainingBatchPlanner(Configurable):
    """Accumulate `num_prompts_per_train_step` trainable groups and plan one step of
    `[num_microbatches][dp_degree]` microbatches from their training samples' specs.

    It builds each group's training samples and keeps those of a trainable group until a trainer
    DP replica's leader takes its batch plan's samples from here (`get_training_samples`) to pack
    them (`read_training_samples`), or the controller releases the group (`release_groups`).
    Planning reads only the samples' specs (`TrainingSample.spec`: lengths, token counts, no
    bytes):

        add_group:  build the samples -> drop oversized ones -> keep the rest
        when num_prompts_per_train_step trainable groups:
                    plan (their specs) -> TrainingBatchPlan

    Example:
        # num_prompts_per_train_step=2, dp_degree=2, 256 tokens/rank
        # The trigger is 2 trainable GROUPS, regardless of how many samples/tokens each contains.
        training_batch_planner = TrainingBatchPlanner.Config().build(
            num_tokens_per_microbatch_per_dp_rank=256,
            max_context_length=128,
            num_prompts_per_train_step=2,
            dp_degree=2,
            per_sample_pad_multiple=1,
            num_mtp_layers=0,
        )
        pending, _ = training_batch_planner.add_group(rollout_group=rollout_group_0)
        batch, _ = training_batch_planner.add_group(rollout_group=rollout_group_1)
        # pending is None; batch.microbatch_groups: [num_groups][1][2 ranks] -> specs
        training_batch_planner.get_training_samples(sample_ids)  # a leader takes its samples
        await training_batch_planner.release_groups(batch.trainable_group_ids)  # after the step

    With `rdma_min_tensor_bytes` set, it sends each leader's samples as one RDMA object
    (`RDMAObject.register`), which the leader reads over NIXL, and drops it on release.

    `vision_processor` (`Controller.Config.vision_processor`) only tells it whether to log how
    many images the planned microbatches encode. `per_sample_pad_multiple` and `num_mtp_layers`
    are the trainer's (`Trainer.Config.microbatch_packer`), so the plan pads and counts as the
    leaders pack.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        max_num_documents: int | None = None
        """Maximum non-padding document segments per local trainer microbatch.

        When unset, the trainer uses the microbatch token capacity as the
        CUDA-graph-safe metadata bound without imposing a tighter packing cap.
        """
        rdma_min_tensor_bytes: int | None = 1024
        """Send the training samples of a `get_training_samples` reply to a DP replica leader by
        RDMA, as one RDMA object (`RDMAObject.register`), and their arrays of at least this
        many bytes out of band, so that the leader views them in its read buffer:
            None: the samples in the reply, by value.
            1024 (default): the leader reads every sample in one read; arrays >= 1 KiB are views
            of the read buffer, smaller ones (e.g. a short sample's loss mask) are unpickled.
        1 KiB because a view saves little on a few bytes. Requires NIXL
        (`scripts/install_rl_env.sh`)."""

        training_sample_builder: TrainingSampleBuilder.Config = field(
            default_factory=TrainingSampleBuilder.Config
        )
        """How a scored rollout group becomes training samples: its filters, e.g.
        `drop_zero_std_reward_groups` (`add_group`)."""

        def __post_init__(self) -> None:
            if self.max_num_documents is not None and self.max_num_documents <= 0:
                raise ValueError("max_num_documents must be positive")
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
        per_sample_pad_multiple: int,
        num_mtp_layers: int,
        num_pp_microbatches: int = 1,
        vision_processor: VisionProcessor.Config | None = None,
    ) -> None:
        self._training_sample_builder = config.training_sample_builder.build(
            num_mtp_layers=num_mtp_layers
        )
        self._rdma_min_tensor_bytes = config.rdma_min_tensor_bytes
        if self._rdma_min_tensor_bytes is not None:
            rdma_object.start_owner()
        # group id -> sample id -> sample, for each trainable group until it is released; a
        # leader takes the samples it trains on out (`get_training_samples`).
        self._training_samples_by_group_id: dict[
            int, dict[RolloutTurnID, TrainingSample]
        ] = {}
        # Each RDMA reply of `get_training_samples`, with the groups its samples came from that
        # are not released yet.
        self._rdma_replies: list[tuple[RDMAObject, set[int]]] = []
        self.seq_len = max_context_length
        if num_tokens_per_microbatch_per_dp_rank < max_context_length:
            raise ValueError(
                "num_tokens_per_microbatch_per_dp_rank "
                f"({num_tokens_per_microbatch_per_dp_rank}) must be at least "
                f"max_context_length ({max_context_length})."
            )
        self._num_tokens_per_microbatch = num_tokens_per_microbatch_per_dp_rank
        self._per_sample_pad_multiple = per_sample_pad_multiple
        self._max_num_documents = config.max_num_documents
        self._num_mtp_layers = num_mtp_layers
        self._num_prompts_per_train_step = num_prompts_per_train_step
        self._dp_degree = dp_degree
        # Trainer PP runs this many consecutive microbatches per pipeline step.
        self._num_pp_microbatches = num_pp_microbatches
        self._groups_for_next_batch: list[TrainingSampleGroup] = []
        self._num_consecutive_zero_output_groups = 0
        self._logs_image_metrics = vision_processor is not None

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
    ) -> tuple[TrainingBatchPlan | None, bool]:
        """Build one rollout group's training samples (`TrainingSampleBuilder.build_from_group`),
        drop those longer than the context, and report whether any are left (the group is
        trainable). A trainable group's samples stay here until a leader takes them
        (`get_training_samples`) or the controller releases the group (`release_groups`).

        Example:
            training_batch_planner = TrainingBatchPlanner.Config().build(
                num_tokens_per_microbatch_per_dp_rank=16384,
                max_context_length=2048,
                num_prompts_per_train_step=2,
                dp_degree=1,
                per_sample_pad_multiple=1,
                num_mtp_layers=0,
            )
            training_batch_planner.add_group(rollout_group=rollout_group_0)  # -> (None, True)
            training_batch_planner.add_group(
                rollout_group=rollout_group_1
            )  # -> (TrainingBatchPlan, True)

        Raises:
            Whatever building a sample raises, e.g. `ValueError` for a turn that breaks the
            `split_prompt` contract.
        """
        with sl.log_trace_span("training_sample_builder"):
            training_sample_group = self._training_sample_builder.build_from_group(
                rollout_group=rollout_group
            )
        # Drop samples longer than seq_len, the model's context length
        samples = training_sample_group.training_samples
        kept = [
            sample
            for sample in samples
            if self.num_tokens_to_pack(sample) <= self.seq_len
        ]
        num_dropped = len(samples) - len(kept)
        if num_dropped:
            logger.warning(
                "TrainingBatchPlanner dropped %d/%d sample(s) exceeding seq_len=%d.",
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
                        "training_batch_planner/num_samples_dropped_oversized",
                        m.Sum(float(num_dropped)),
                    ),
                ],
            )

        group_is_trainable = bool(kept)
        if group_is_trainable:
            self._training_samples_by_group_id[rollout_group.group_id] = {
                sample.rollout_id: sample for sample in kept
            }
        # Keep every group, including groups made empty by rollout, builder, or
        # training batch planner filtering. Empty groups do not count toward the trainable-group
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
        with sl.log_trace_span("training_batch_planner_plan"):
            return self._plan_one_training_batch(), group_is_trainable

    def get_training_samples(
        self, sample_ids: list[RolloutTurnID]
    ) -> list[TrainingSample] | RDMAObject:
        """Take the training samples kept here with these ids out, in that order, for a trainer
        DP replica leader (`read_training_samples`): as values, or with
        `rdma_min_tensor_bytes` set as one RDMA object of all of them, which the leader reads
        (`RDMAObject.read`).

        Served once: each leader asks only for the samples it trains on, so a second request for
        one raises `KeyError`.
        """
        training_samples = [
            self._training_samples_by_group_id[sample_id.group_id].pop(sample_id)
            for sample_id in sample_ids
        ]
        if self._rdma_min_tensor_bytes is None:
            return training_samples
        reply = RDMAObject.register(
            training_samples, min_buffer_bytes=self._rdma_min_tensor_bytes
        )
        self._rdma_replies.append(
            (reply, {sample_id.group_id for sample_id in sample_ids})
        )
        return reply

    async def release_groups(self, group_ids: list[int]) -> None:
        """Drop the training samples still kept for these trained groups, and each RDMA reply
        whose groups are all released, returning its pool range; the controller calls it after
        their step's weight pull, when every leader has read their samples. A reply with a group
        not released yet stays: a leader may still be reading it."""
        for group_id in group_ids:
            del self._training_samples_by_group_id[group_id]
        released = set(group_ids)
        kept_replies = []
        for reply, unreleased_group_ids in self._rdma_replies:
            unreleased_group_ids -= released
            if unreleased_group_ids:
                kept_replies.append((reply, unreleased_group_ids))
            else:
                await reply.drop()
        self._rdma_replies = kept_replies

    def _plan_one_training_batch(self) -> TrainingBatchPlan:
        """Plan the oldest accumulated groups (up to `num_prompts_per_train_step` trainable groups)
        into one step from their specs alone."""
        (
            training_sample_specs,
            metrics,
            num_metric_only_groups,
            group_ids,
            trainable_group_ids,
        ) = self._take_groups()
        num_rollout_groups = len(trainable_group_ids)
        assignments = self._assign_training_samples_to_microbatches(
            training_sample_specs, num_pp_microbatches=self._num_pp_microbatches
        )
        # Integer sums, so equal to the packed microbatches' counts summed in any order.
        num_depths = self._num_mtp_layers + 1
        loss_token_counts = [
            sum(spec.loss_token_counts[depth] for spec in training_sample_specs)
            for depth in range(num_depths)
        ]
        # A scalar without MTP layers, as `get_mtp_token_counts` makes it.
        global_loss_token_counts = torch.tensor(
            loss_token_counts if self._num_mtp_layers else loss_token_counts[0],
            dtype=torch.int64,
        )
        global_routing_token_counts = torch.tensor(
            [
                sum(spec.routing_token_counts[depth] for spec in training_sample_specs)
                for depth in range(num_depths)
            ],
            dtype=torch.int64,
        )
        num_global_loss_tokens = int(global_loss_token_counts.reshape(-1)[0])
        num_response_tokens = sum(
            spec.num_response_tokens for spec in training_sample_specs
        )
        num_pp_microbatches = self._num_pp_microbatches
        metrics = [
            *metrics,
            # Keep this response-level metric exact without adding a second
            # token-count field to TrainingBatchPlan.
            m.Metric(
                "loss/generator_logprob_nan_frac",
                m.NoReduce(
                    (num_response_tokens - num_global_loss_tokens)
                    / max(num_response_tokens, 1)
                ),
            ),
            *self._packing_metrics(
                assignments,
                training_sample_specs,
                num_rollout_groups,
                num_metric_only_groups,
            ),
        ]
        return TrainingBatchPlan(
            microbatch_groups=[
                assignments[start : start + num_pp_microbatches]
                for start in range(0, len(assignments), num_pp_microbatches)
            ],
            global_loss_token_counts=global_loss_token_counts,
            global_routing_token_counts=global_routing_token_counts,
            metrics=metrics,
            group_ids=group_ids,
            trainable_group_ids=trainable_group_ids,
            # Trainer computes policy_age from these at consume time (faithful to what it trains on).
            # min_policy_version is the oldest version this sample was sampled under.
            min_policy_versions=[
                spec.min_policy_version for spec in training_sample_specs
            ],
        )

    def _take_groups(
        self,
    ) -> tuple[list[TrainingSampleSpec], list[m.Metric], int, list[int], list[int]]:
        """Pop accumulated groups oldest-first until `num_prompts_per_train_step` are taken."""
        taken_training_sample_specs: list[TrainingSampleSpec] = []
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
            taken_training_sample_specs.extend(
                sample.spec() for sample in group.training_samples
            )

        # surplus carried over
        self._groups_for_next_batch = self._groups_for_next_batch[cut:]
        num_metric_only_groups: int = cut - num_trainable_groups

        return (
            taken_training_sample_specs,
            taken_metrics,
            num_metric_only_groups,
            [group.group_id for group in taken_groups],
            [group.group_id for group in taken_groups if group.training_samples],
        )

    def _assign_training_samples_to_microbatches(
        self,
        specs: list[TrainingSampleSpec],
        *,
        num_pp_microbatches: int = 1,
    ) -> list[list[list[TrainingSampleSpec]]]:
        """Pack samples (their specs) into an FFD-derived grid and balance its attention work.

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
        ordered_specs = sorted(
            specs,
            key=self.num_tokens_to_pack,
            reverse=True,
        )
        ffd_bins: list[list[TrainingSampleSpec]] = []
        ffd_bin_num_tokens: list[int] = []

        for spec in ordered_specs:
            num_tokens = self.num_tokens_to_pack(spec)
            destination = next(
                (
                    index
                    for index, bin_ in enumerate(ffd_bins)
                    if ffd_bin_num_tokens[index] + num_tokens <= num_tokens_per_rank
                    and (
                        self._max_num_documents is None
                        or len(bin_) < self._max_num_documents
                    )
                ),
                None,
            )
            if destination is None:
                ffd_bins.append([])
                ffd_bin_num_tokens.append(0)
                destination = len(ffd_bins) - 1

            ffd_bins[destination].append(spec)
            ffd_bin_num_tokens[destination] += num_tokens

        # Step 2: make the [G][M][D] grid rectangular.
        num_bins_per_step = num_pp_microbatches * self._dp_degree
        assert num_bins_per_step > 0
        target_num_bins = (
            math.ceil(len(ffd_bins) / num_bins_per_step) * num_bins_per_step
        )

        # Step 3: repack across the entire grid, preserving the FFD bin count.
        bins = self._pack_with_lpt(ordered_specs, target_num_bins=target_num_bins)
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

    def _attention_workload(self, specs: list[TrainingSampleSpec]) -> int:
        """Estimate document and tail-padding attention as squared lengths.

        ``packed_attention_cost`` of the bin's samples: padding positions reset
        at ``seq_len``, so even an empty bin costs
        ``(T // seq_len) * seq_len**2 + (T % seq_len)**2``.
        """
        # TODO(rl): Account for hybrid sliding-window or linear-attention layers, and for
        #   vision encoder work (distinct images per bin), which image affinity concentrates.
        return packed_attention_cost(
            [self.num_tokens_to_pack(spec) for spec in specs],
            num_tokens=self._num_tokens_per_microbatch,
            max_context_length=self.seq_len,
        )

    def _pack_with_lpt(
        self,
        ordered_specs: list[TrainingSampleSpec],
        *,
        target_num_bins: int,
    ) -> list[list[TrainingSampleSpec]] | None:
        """Put longest samples first into a feasible bin that already holds one of their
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
        bins: list[list[TrainingSampleSpec]] = [[] for _ in range(target_num_bins)]
        bin_num_tokens = [0] * target_num_bins
        bin_workloads = [self._attention_workload([])] * target_num_bins
        bin_image_hashes: list[set[str]] = [set() for _ in range(target_num_bins)]

        for spec in ordered_specs:
            num_tokens = self.num_tokens_to_pack(spec)
            image_hashes = set(spec.image_hash_values)
            destination = max(
                (
                    index
                    for index, bin_ in enumerate(bins)
                    if bin_num_tokens[index] + num_tokens <= num_tokens_per_bin
                    and (
                        self._max_num_documents is None
                        or len(bin_) < self._max_num_documents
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

            bins[destination].append(spec)
            bin_num_tokens[destination] += num_tokens
            bin_workloads[destination] = self._attention_workload(bins[destination])
            bin_image_hashes[destination] |= image_hashes

        return bins

    def _expand_bins_by_splitting(
        self,
        bins: list[list[TrainingSampleSpec]],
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
            new_bin: list[TrainingSampleSpec] = []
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
                for spec_index, spec in enumerate(donor):
                    num_tokens = self.num_tokens_to_pack(spec)
                    if new_bin_num_tokens + num_tokens > num_tokens_per_bin:
                        continue
                    donor_after = self._attention_workload(
                        donor[:spec_index] + donor[spec_index + 1 :]
                    )
                    new_bin_after = self._attention_workload([*new_bin, spec])
                    max_after = max(donor_after, new_bin_after)
                    if max_after >= current_max_workload:
                        continue
                    move = (max_after, -num_tokens, spec_index, donor_after)
                    if best_move is None or move < best_move:
                        best_move = move

                if best_move is None:
                    skipped_donors.append((negative_workload, -len(donor), donor_index))
                    continue

                _, negative_num_tokens, spec_index, donor_after = best_move
                num_tokens = -negative_num_tokens
                spec = donor[spec_index]
                donor.pop(spec_index)
                new_bin.append(spec)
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

    def num_tokens_to_pack(self, spec: TrainingSample | TrainingSampleSpec) -> int:
        """Number of tokens the sample (or the sample `spec` describes) takes in a packed input.

        The loss-target split drops the last token (``input_ids = raw[:-1]``), and batch-invariant
        mode rounds the length up to ``per_sample_pad_multiple``.

        Example:

            # spec.num_tokens=6, per_sample_pad_multiple=1     -> 5
            # spec.num_tokens=6, per_sample_pad_multiple=8     -> 8
        """
        num_tokens = spec.num_tokens - 1
        return round_up(num_tokens, self._per_sample_pad_multiple)

    def _padding_fraction(
        self,
        *,
        num_microbatches: int,
        specs: list[TrainingSampleSpec],
    ) -> float:
        num_tokens_per_rank = self._num_tokens_per_microbatch
        total_slots = num_microbatches * self._dp_degree * num_tokens_per_rank
        num_real_tokens = sum(spec.num_tokens - 1 for spec in specs)
        return (total_slots - num_real_tokens) / total_slots

    def _packing_metrics(
        self,
        assignments: list[list[list[TrainingSampleSpec]]],
        specs: list[TrainingSampleSpec],
        num_rollout_groups: int,
        num_metric_only_groups: int,
    ) -> list[m.Metric]:
        """Per-training-batch packing + count metrics. (policy age is logged at trainer consume time.)"""
        padding_frac = self._padding_fraction(
            num_microbatches=len(assignments),
            specs=specs,
        )
        image_metrics = []
        if self._logs_image_metrics:
            # Images the trainer encodes (once per microbatch) vs images the samples show.
            num_encoded_images = sum(
                len(
                    {
                        hash_value
                        for spec in bin_
                        for hash_value in spec.image_hash_values
                    }
                )
                for row in assignments
                for bin_ in row
            )
            image_metrics = [
                m.Metric(
                    "train_batch/num_sample_images",
                    m.NoReduce(
                        float(sum(len(spec.image_hash_values) for spec in specs))
                    ),
                ),
                m.Metric(
                    "train_batch/num_encoded_images",
                    m.NoReduce(float(num_encoded_images)),
                ),
            ]
        return [
            *image_metrics,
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
                m.NoReduce(float(len(specs))),
            ),
        ]
