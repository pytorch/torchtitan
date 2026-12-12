# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Converts one generated rollout group into trainable training_samples, on the rollout worker
that ran the group (`BaseRolloutWorker.store_training_samples`).

RolloutGroup -> rollout filter -> group filters -> rollout_to_training_samples -> sample filters
    -> TrainingSampleGroup

Each sample carries its token counts, counted once as it is built (`get_sample_token_counts`).
The worker keeps each sample and sends its spec instead (`TrainingSample.spec`): what the
training batch planner plans from.
"""

import logging
import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Generic, TypeVar

import numpy as np
import torch
from renderers import PlaceholderRange

from torchtitan.config import Configurable
from torchtitan.models.common.mtp import get_mtp_token_counts
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import Rollout, RolloutGroup
from torchtitan.rl.rollout.types import PromptImage, RolloutTurnID

logger = logging.getLogger(__name__)

# `TrainingSample` where the samples are built, `TrainingSampleSpec` once they leave the worker.
SampleT = TypeVar("SampleT", "TrainingSample", "TrainingSampleSpec")


@dataclass(kw_only=True, slots=True)
class TrainingSample:
    """A trainable token sequence from a rollout.

    Per-token fields are numpy arrays, like `RolloutTurn`'s:
    - not lists: a full GC walks every entry of a list, but doesn't track numpy arrays;
    - not tensors: the turns are already numpy, so the rollout worker builds a sample with no
      conversion; a trainer DP replica's leader converts once, when it packs the microbatch
      (`MicrobatchPacker.pack`).

    Example:
        # Turn 0: prompt P0 -> assistant A0 -> env reply E0
        # Turn 1: prompt [P0, A0, E0] -> assistant A1
        TrainingSample(
            rollout_id=RolloutTurnID(group_id=3, rollout_id=1, turn_id=1),
            min_policy_version=7,
            max_policy_version=9,            # weights updated during rollout
            token_ids=np.array(P0 + A0 + E0 + A1),
            loss_mask=np.array([False]*len(P0) + [True]*len(A0) + [False]*len(E0) + [True]*len(A1)),
            logprobs=np.array([0.0]*len(P0) + logprobs_A0 + [0.0]*len(E0) + logprobs_A1, dtype=np.float32),
            advantage=np.array([0.0]*len(P0) + [adv]*len(A0) + [0.0]*len(E0) + [adv]*len(A1), dtype=np.float32),
            loss_token_counts=(len(A0) + len(A1),),  # without MTP layers or NaN logprobs
            routing_token_counts=(len(P0 + A0 + E0 + A1) - 1,),
        )
    """

    min_policy_version: int
    """Oldest policy version among this branch's trained turns."""
    max_policy_version: int
    """Newest policy version among this branch's trained turns."""
    rollout_id: RolloutTurnID
    """This sample identifier."""
    token_ids: np.ndarray  # int64
    """[L] packed prompt + completions + env replies."""
    loss_mask: np.ndarray  # bool
    """[L] True on assistant tokens to train."""
    logprobs: np.ndarray  # float32
    """[L] generator logprobs; 0.0 where loss_mask is False."""
    advantage: np.ndarray  # float32
    """[L] advantage on assistant tokens, 0.0 elsewhere."""
    loss_token_counts: tuple[int, ...]
    """[1 + num_mtp_layers] loss tokens at each MTP depth (`get_sample_token_counts`)."""
    routing_token_counts: tuple[int, ...]
    """[1 + num_mtp_layers] non-padding tokens at each MTP depth (`get_sample_token_counts`)."""
    images: tuple[PromptImage, ...] = ()
    """Every image in `token_ids`: the last turn's prompt images (images only appear in
    prompts, and that prompt is a prefix of `token_ids`)."""
    image_placeholders: tuple[PlaceholderRange, ...] = ()
    """Where each of `images` sits in `token_ids` (see `Prompt.image_placeholders`)."""
    topk_token_ids: np.ndarray | None = None  # int32
    """[num_loss_tokens, k] generator top-k token ids, one row per True in loss_mask. None
    unless `RequestSampling.num_topk_logprobs` > 0."""
    topk_logprobs: np.ndarray | None = None  # float32
    """[num_loss_tokens, k] generator logprobs of `topk_token_ids`."""

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def image_hash_values(self) -> tuple[str, ...]:
        return tuple(image.hash_value for image in self.images)

    def spec(self, *, worker_rank: int) -> "TrainingSampleSpec":
        """What the training batch planner plans from, without the arrays. `worker_rank` is the
        rollout worker that keeps the sample."""
        return TrainingSampleSpec(
            rollout_id=self.rollout_id,
            worker_rank=worker_rank,
            num_tokens=self.num_tokens,
            loss_token_counts=self.loss_token_counts,
            routing_token_counts=self.routing_token_counts,
            num_response_tokens=int(self.loss_mask[1:].sum()),
            min_policy_version=self.min_policy_version,
            image_hash_values=self.image_hash_values,
        )


@dataclass(frozen=True, slots=True)
class TrainingSampleGroup(Generic[SampleT]):
    """The training samples + metrics built from one rollout group: the samples themselves
    (`TrainingSampleBuilder.build_from_group`), or their specs, which the rollout worker that
    built and keeps them returns (`BaseRolloutWorker.store_training_samples`).

    Example:
        TrainingSampleGroup(group_id=3, training_samples=[], metrics=[failure_metric])
        # -> failed / filtered / zero-std / validation group; metrics still reach the logger
        TrainingSampleGroup(group_id=4, training_samples=[spec_a, spec_b], metrics=[...])
        # -> samples a and b kept in rollout worker spec_a.worker_rank
    """

    group_id: int
    training_samples: list[SampleT]
    metrics: list[m.Metric]


def get_sample_token_counts(
    loss_mask: np.ndarray, logprobs: np.ndarray, *, num_mtp_layers: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """[1 + num_mtp_layers] loss and routing token counts of one sample (`TrainingSample`'s
    `loss_mask` and `logprobs`), as `MicrobatchPacker.pack` counts a packed microbatch with
    `get_mtp_token_counts`. A microbatch's counts are its samples' counts summed: MTP shifts stay
    within a sample.

    The loss trains on a label (`token_ids[1:]`) in a completion whose generator logprob is
    finite (`loss_mask & isfinite(logprobs)`).

    Example:
        # The single-turn sample prompt [1, 2] -> completion [3, 4, 5], logprob of 4 NaN:
        get_sample_token_counts(loss_mask, logprobs, num_mtp_layers=0)
        # -> ((2,), (4,)): loss labels 3 and 5; routing labels 2, 3, 4, 5
    """
    num_labels = len(loss_mask) - 1
    # Padding (never counted) after a sample of fewer labels than MTP layers, so that
    # `get_mtp_token_counts` can shift by every depth, as within a packed microbatch.
    num_positions = max(num_labels, num_mtp_layers)
    target_mask = torch.zeros(num_positions, dtype=torch.bool)
    target_mask[:num_labels] = torch.from_numpy(
        loss_mask[1:] & np.isfinite(logprobs[1:])
    )
    loss_token_counts, routing_token_counts = get_mtp_token_counts(
        target_mask=target_mask,
        positions=torch.arange(num_positions),
        padding_mask=torch.arange(num_positions) >= num_labels,
        num_mtp_layers=num_mtp_layers,
    )
    # The loss count is a scalar without MTP layers (`get_mtp_token_counts`).
    return (
        tuple(loss_token_counts.reshape(-1).tolist()),
        tuple(routing_token_counts.tolist()),
    )


@dataclass(frozen=True, slots=True)
class TrainingSampleSpec:
    """What the training batch planner reads of a `TrainingSample` (`TrainingSample.spec`): its
    length, token counts, oldest policy version and images, and where it is. The planner plans
    bins and global token counts from specs alone, without the arrays; a rollout worker that
    keeps a sample sends its spec instead of the sample.

    Example:
        # The single-turn sample prompt [1, 2] -> completion [3, 4, 5], logprob of 4 NaN, kept
        # in rollout worker 2:
        TrainingSampleSpec(
            rollout_id=RolloutTurnID(group_id=3, rollout_id=1, turn_id=0),
            worker_rank=2,
            num_tokens=5,                 # len(token_ids)
            loss_token_counts=(2,),       # labels 3 and 5: completion, finite logprob
            routing_token_counts=(4,),    # labels 2, 3, 4, 5
            num_response_tokens=3,        # labels 3, 4, 5
            min_policy_version=7,
        )
    """

    rollout_id: RolloutTurnID
    """The sample's id, `TrainingSample.rollout_id`: its rollout and the turn it begins at."""
    worker_rank: int
    """The rollout worker that keeps the sample, by its index in the whole pool
    (`RolloutWorkersHandle.by_worker`). A trainer DP replica leader takes the sample from there
    (`get_training_samples`). An index, not the actor handle: pickling a handle costs ~1.7 ms,
    and a plan has one spec per sample. Stable for the run; see the TODO on
    `RolloutWorkersHandle`."""
    num_tokens: int
    """`TrainingSample.num_tokens`."""
    loss_token_counts: tuple[int, ...]
    """`TrainingSample.loss_token_counts`."""
    routing_token_counts: tuple[int, ...]
    """`TrainingSample.routing_token_counts`."""
    num_response_tokens: int
    """Completion labels, finite logprob or not; only the planner's
    `loss/generator_logprob_nan_frac` reads it."""
    min_policy_version: int
    """`TrainingSample.min_policy_version`."""
    image_hash_values: tuple[str, ...] = ()
    """`TrainingSample.image_hash_values`, by which the planner puts samples that show the same
    image into one microbatch."""


def _select_rollouts_to_train(
    rollouts: list[Rollout],
) -> tuple[list[Rollout], list[m.Metric]]:
    """Keep the rollouts that can train, and count the dropped ones by reason.

    Drop reasons, in the order checked:
    - untrainable: a status that never trains, e.g. ERROR_INFRA
    - empty_turn: no turn, or a turn with no completion tokens (a rollouter bug)
    - no_advantage: a trainable rollout with no advantage (a rollouter bug)
    """
    rollouts_to_train: list[Rollout] = []
    num_rollouts_dropped: Counter[str] = Counter()
    for rollout in rollouts:
        # Rollout tagged as untrainable, e.g. due to ERROR_INFRA
        if not rollout.status.is_trainable():
            num_rollouts_dropped["untrainable"] += 1
            continue

        # Sanity check: filter a rollout with no turn, or a turn with no completion.
        if not rollout.turns or any(
            len(turn.completion_token_ids) == 0 for turn in rollout.turns
        ):
            logger.warning(
                "rollout %s/rollout=%d has no turn, or a turn with no completion; dropping it",
                rollout.group_id,
                rollout.rollout_id,
            )
            num_rollouts_dropped["empty_turn"] += 1
            continue

        # Sanity check: the rollouter fills an advantage for every trainable rollout.
        if rollout.advantage is None:
            logger.warning(
                "rollout %s/rollout=%d is trainable but has no advantage; dropping it",
                rollout.group_id,
                rollout.rollout_id,
            )
            num_rollouts_dropped["no_advantage"] += 1
            continue

        rollouts_to_train.append(rollout)

    # One key per reason, e.g. training_sample_builder/num_rollouts_dropped/empty_turn.
    metrics = [
        m.Metric(
            f"training_sample_builder/num_rollouts_dropped/{reason}",
            m.Sum(float(count)),
        )
        for reason, count in num_rollouts_dropped.items()
    ]
    return rollouts_to_train, metrics


@dataclass(kw_only=True, slots=True)
class _SampleInProgress:
    """A training_sample being built: per field, a list of chunks that `to_training_sample` concatenates
    once, e.g. token_ids = [prompt0, completion0, prompt_delta1, completion1]."""

    rollout_id: RolloutTurnID
    min_policy_version: int
    max_policy_version: int
    token_ids: list[np.ndarray] = field(default_factory=list)
    loss_mask: list[np.ndarray] = field(default_factory=list)
    logprobs: list[np.ndarray] = field(default_factory=list)
    advantage: list[np.ndarray] = field(default_factory=list)
    images: tuple[PromptImage, ...] = ()
    image_placeholders: tuple[PlaceholderRange, ...] = ()
    topk_token_ids: list[np.ndarray] = field(default_factory=list)
    topk_logprobs: list[np.ndarray] = field(default_factory=list)

    def to_training_sample(self, *, num_mtp_layers: int) -> TrainingSample:
        loss_mask = np.concatenate(self.loss_mask)
        logprobs = np.concatenate(self.logprobs, dtype=np.float32)
        loss_token_counts, routing_token_counts = get_sample_token_counts(
            loss_mask, logprobs, num_mtp_layers=num_mtp_layers
        )
        return TrainingSample(
            rollout_id=self.rollout_id,
            min_policy_version=self.min_policy_version,
            max_policy_version=self.max_policy_version,
            token_ids=np.concatenate(self.token_ids, dtype=np.int64),
            loss_mask=loss_mask,
            logprobs=logprobs,
            advantage=np.concatenate(self.advantage),
            loss_token_counts=loss_token_counts,
            routing_token_counts=routing_token_counts,
            images=self.images,
            image_placeholders=self.image_placeholders,
            topk_token_ids=(
                np.concatenate(self.topk_token_ids) if self.topk_token_ids else None
            ),
            topk_logprobs=(
                np.concatenate(self.topk_logprobs) if self.topk_logprobs else None
            ),
        )


class TrainingSampleBuilder(Configurable):
    """Build trainable samples and metrics the trainer consumes from rollout groups, on the rollout
    worker that ran each group.

    `num_mtp_layers` is the trainer's (`MicrobatchPacker.Config.num_mtp_layers`): each sample's
    token counts cover every MTP depth (`get_sample_token_counts`).

    Example:
        builder = config.rollouter.worker.training_sample_builder.build(num_mtp_layers=0)
        output = builder.build_from_group(rollout_group=rollout_group)
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        """TrainingSample builder filtering knobs."""

        drop_zero_std_reward_groups: bool = True
        """Drop zero-reward-variance groups;"""

    def __init__(self, config: Config, *, num_mtp_layers: int) -> None:
        self.config = config
        self._num_mtp_layers = num_mtp_layers

    def build_from_group(
        self, *, rollout_group: RolloutGroup
    ) -> TrainingSampleGroup[TrainingSample]:
        """Apply data-validity filters and convert surviving rollouts to training_samples.

        Example:
            # rollouts=[] from a failed generation
            build_from_group(rollout_group=failed_group)
            # -> TrainingSampleGroup(group_id=..., training_samples=[], metrics=[failure_metric])
        """
        metrics: list[m.Metric] = list(rollout_group.metrics)

        # TODO(async-rl): generalize these group-level filters into an ordered, user-pluggable filter
        # list (e.g. drop groups with all-0 / all-1 advantage), run in sequence on each RolloutGroup.
        # Failed generation: empty group carrying its failure metric.
        if not rollout_group.rollouts:
            return TrainingSampleGroup(
                group_id=rollout_group.group_id, training_samples=[], metrics=metrics
            )

        # ======== Pick the rollouts to train ========
        rollouts_to_train, dropped_metrics = _select_rollouts_to_train(
            rollout_group.rollouts
        )
        metrics += dropped_metrics

        # Zero-std reward: no learning signal across siblings. A group of 2 or more with fewer than 2
        # scored rollouts counts too: e.g. 3 of 4 are ERROR_INFRA, and the one left has advantage 0.
        rewards = [
            rollout.reward for rollout in rollouts_to_train if rollout.reward is not None
        ]
        is_zero_std = len(rollout_group.rollouts) > 1 and (
            len(rewards) < 2 or statistics.pstdev(rewards) == 0.0
        )
        metrics.append(
            m.Metric(
                "rollout_reward/group_zero_std_frac",
                m.Mean(1.0 if is_zero_std else 0.0),
            )
        )
        if self.config.drop_zero_std_reward_groups and is_zero_std:
            metrics.append(
                m.Metric(
                    "training_sample_builder/num_groups_dropped_zero_std", m.Sum(1.0)
                )
            )
            return TrainingSampleGroup(
                group_id=rollout_group.group_id, training_samples=[], metrics=metrics
            )

        # ======== Build the training samples ========
        # One rollout may branch into multiple trainable training_samples.
        training_samples: list[TrainingSample] = []
        branches_per_rollout: list[float] = []
        num_samples_dropped_no_valid_tokens = 0
        # Siblings show the same prompt images, each rollout with its own copy of the image
        # file's bytes. The samples share one copy per image, so a reply carrying many of them
        # pickles each image once (pickle writes an object it already wrote as a reference).
        images_by_hash: dict[str, PromptImage] = {}
        for rollout in rollouts_to_train:
            rollout_training_samples = self.rollout_to_training_samples(rollout)
            kept = [
                training_sample
                for training_sample in rollout_training_samples
                if training_sample.loss_token_counts[0]
            ]
            num_samples_dropped_no_valid_tokens += len(rollout_training_samples) - len(
                kept
            )
            for training_sample in kept:
                training_sample.images = tuple(
                    images_by_hash.setdefault(image.hash_value, image)
                    for image in training_sample.images
                )
            training_samples.extend(kept)
            branches_per_rollout.append(float(len(rollout_training_samples)))

        if num_samples_dropped_no_valid_tokens:
            metrics.append(
                m.Metric(
                    "training_sample_builder/num_samples_dropped_no_valid_tokens",
                    m.Sum(float(num_samples_dropped_no_valid_tokens)),
                )
            )

        # ======== Group metrics ========
        min_policy_versions = [
            training_sample.min_policy_version for training_sample in training_samples
        ]
        max_policy_versions = [
            training_sample.max_policy_version for training_sample in training_samples
        ]
        advantages = [rollout.advantage for rollout in rollouts_to_train]
        metrics += [
            m.Metric(
                "training_sample_builder/num_training_samples",
                m.Sum(float(len(training_samples))),
            ),
            m.Metric("advantage", m.SummaryStats.from_list(advantages)),
            # Share of trained rollouts whose advantage is 0: they add nothing to the gradient, only
            # tokens to the loss's token count.
            m.Metric(
                "training_sample_builder/zero_advantage_frac",
                m.Mean.from_list(
                    [
                        float(math.isclose(advantage, 0.0, abs_tol=1e-9))
                        for advantage in advantages
                    ]
                ),
            ),
            m.Metric(
                "rollout/branches_per_rollout", m.Mean.from_list(branches_per_rollout)
            ),
            m.Metric(
                "rollout/branches_per_rollout", m.Max.from_list(branches_per_rollout)
            ),
            m.Metric(
                "rollout/min_policy_version", m.Min.from_list(min_policy_versions)
            ),
            m.Metric(
                "rollout/max_policy_version", m.Max.from_list(max_policy_versions)
            ),
        ]
        return TrainingSampleGroup(
            group_id=rollout_group.group_id,
            training_samples=training_samples,
            metrics=metrics,
        )

    def rollout_to_training_samples(self, rollout: Rollout) -> list[TrainingSample]:
        """Pack a scored `Rollout` into training training_samples — usually one, or several where its turns branch.

        Override this to change how a rollout becomes trainable training_samples (the main extension point of
        this class). Turns that share a growing prefix (each prompt continues the previous prompt +
        completion) are packed into ONE training_sample: prompts and env replies are masked out, completions
        are trained. A new training_sample (branch) opens wherever that prefix breaks (history was edited).

        This branching has three common causes:
        1) The rollout loop purposely edits the history: For example, when compacting a long conversation;
        2) Thinking is removed from history: This is a flag in the `renderer` used in the `Rollouter`. Choose
            `preserve_all_thinking=True` to avoid stripping thinking (default=True);
        3) Some error or change from retokenization: Those can be avoided by doing token-in-token-out (TITO),
            i.e. you give tokens to the generators, and you append (bridge) the tokens received, leaving no room for changes.
            TITO is our default;

        Each packed training_sample records the min/max policy version across its turns: `min_policy_version`
        = the oldest version any of its turns depends on (the policy-age metrics and the max_offpolicy_steps
        check read it), `max_policy_version` = the newest version any of its turns reached.

        Example (5 turns; the env compacts history before turn 3, so the prefix breaks -> 2 training_samples).
        P = prompt; C = completion; E = env reply
            turn0 (v5): prompt=[P1]              completion=[C1]
            turn1 (v6): prompt=[P1,C1,E1]        completion=[C2]
            turn2 (v6): prompt=[P1,C1,E1,C2,E2]  completion=[C3]
            turn3 (v6): prompt=[P2]              completion=[C4]   # history compacted -> prefix breaks
            turn4 (v7): prompt=[P2,C4,E4]        completion=[C5]
            # -> training_sample 0: token_ids=[P1,C1,E1,C2,E2,C3], loss_mask=[0,1,0,1,0,1]
            #              rollout_id.turn_id=0, min_policy_version=5, max_policy_version=6
            #    training_sample 1: token_ids=[P2,C4,E4,C5],        loss_mask=[0,1,0,1]
            #              rollout_id.turn_id=3, min_policy_version=6, max_policy_version=7

        An override builds each sample's token counts with `get_sample_token_counts`, as
        `_SampleInProgress.to_training_sample` does.
        """
        rollout_advantage = rollout.advantage
        if rollout_advantage is None:
            raise ValueError(
                f"rollout {rollout.group_id}/rollout={rollout.rollout_id} has no advantage; the Rollouter "
                "must fill it (via its advantage estimator) before training_samples are built."
            )
        training_samples: list[TrainingSample] = []
        # The training_sample that later turns may still extend; None until the first trained turn
        sample_in_progress: _SampleInProgress | None = None
        # Length of the previous turn's prompt + completion
        prev_len = 0
        # The previous turn's prompt images and where they sit (images appear only in prompts)
        prev_images: tuple[PromptImage, ...] = ()
        prev_image_placeholders: tuple[PlaceholderRange, ...] = ()

        for turn_idx, rollout_turn in enumerate(rollout.turns):
            prompt_prefix_len = rollout_turn.prompt_prefix_len
            prompt_delta_token_ids = rollout_turn.prompt_delta_token_ids

            # Too many: e.g. prev = [0, 1, 2, 3] has 4 tokens; a turn can't reuse 6.
            if prompt_prefix_len > prev_len:
                raise ValueError(
                    f"rollout {rollout.group_id}/rollout={rollout.rollout_id}: turn {turn_idx} "
                    f"reuses {prompt_prefix_len} tokens, but the previous turn has only "
                    f"{prev_len}; build it with `split_prompt`"
                )
            # Delta images sit in the delta, at full-prompt positions; an offset inside the
            # delta (e.g. 1 instead of prefix + 1) would put image embeddings on other tokens.
            for placeholder in rollout_turn.prompt_delta_image_placeholders:
                if not (
                    prompt_prefix_len
                    <= placeholder.offset
                    <= rollout_turn.num_prompt_tokens - placeholder.length
                ):
                    raise ValueError(
                        f"rollout {rollout.group_id}/rollout={rollout.rollout_id}: turn "
                        f"{turn_idx} has an image at tokens [{placeholder.offset}, "
                        f"{placeholder.offset + placeholder.length}), outside its prompt delta "
                        f"[{prompt_prefix_len}, {rollout_turn.num_prompt_tokens}); image "
                        "placeholders are positions in the full prompt"
                    )

            # The full prompt's images: the previous prompt's images in the shared prefix, then
            # the turn's own. `split_prompt` ends the prefix at the first changed image, so an
            # image swapped in place (equal placeholder tokens) shortens the prefix too.
            num_prefix_images = sum(
                placeholder.offset < prompt_prefix_len
                for placeholder in prev_image_placeholders
            )
            images = prev_images[:num_prefix_images] + rollout_turn.prompt_delta_images
            image_placeholders = (
                prev_image_placeholders[:num_prefix_images]
                + rollout_turn.prompt_delta_image_placeholders
            )

            # True when this prompt continues the previous one (prefix-preserving);
            # False when the env edited history -> open a new training_sample (branch).
            extends_prev = prompt_prefix_len == prev_len
            if sample_in_progress is not None and not extends_prev:
                training_samples.append(
                    sample_in_progress.to_training_sample(
                        num_mtp_layers=self._num_mtp_layers
                    )
                )
                sample_in_progress = None

            if sample_in_progress is None:
                # Each turn appended to the last training_sample, so its token_ids are exactly the
                # previous turn's prompt + completion.
                prev_prompt_and_completion = (
                    training_samples[-1].token_ids
                    if training_samples
                    else np.empty(0, dtype=np.int64)
                )

                # Too few: the first new token equals prev's token at the same position, so the turn
                # could reuse at least one more. E.g. prev = [0, 1, 2, 3], stored (0, [0, 1, 9, 3]):
                # 0 == prev[0]; split_prompt gives (2, [9, 3]). Catches a full prompt stored as the delta.
                # Not when a changed image starts the delta: `split_prompt` ends the prefix at
                # it, and its placeholder tokens equal the previous image's.
                could_reuse_one_more = (
                    prompt_prefix_len < prev_len
                    and len(prompt_delta_token_ids) > 0
                    and prompt_delta_token_ids[0]
                    == prev_prompt_and_completion[prompt_prefix_len]
                    and not any(
                        placeholder.offset == prompt_prefix_len
                        for placeholder in rollout_turn.prompt_delta_image_placeholders
                    )
                )
                if could_reuse_one_more:
                    raise ValueError(
                        f"rollout {rollout.group_id}/rollout={rollout.rollout_id}: turn {turn_idx} "
                        f"reuses {prompt_prefix_len} tokens but could reuse more; build it with "
                        "`split_prompt`"
                    )

                # Start a new training_sample; its RolloutTurnID marks the turn the segment begins at.
                sample_in_progress = _SampleInProgress(
                    min_policy_version=rollout_turn.min_policy_version,
                    max_policy_version=rollout_turn.max_policy_version,
                    rollout_id=RolloutTurnID(
                        group_id=rollout.group_id,
                        rollout_id=rollout.rollout_id,
                        turn_id=turn_idx,
                    ),
                )
                # A new training_sample needs the full prompt: the shared prefix + the delta.
                prompt_delta = np.concatenate(
                    [
                        prev_prompt_and_completion[:prompt_prefix_len],
                        prompt_delta_token_ids,
                    ]
                )
            else:
                prompt_delta = prompt_delta_token_ids

            # Append this turn's chunks: prompt delta (untrained) + completion (trained).
            num_delta = len(prompt_delta)
            num_completion = len(rollout_turn.completion_token_ids)
            sample_in_progress.token_ids += [
                prompt_delta,
                rollout_turn.completion_token_ids,
            ]
            sample_in_progress.loss_mask += [
                np.zeros(num_delta, dtype=bool),
                np.ones(num_completion, dtype=bool),
            ]
            sample_in_progress.logprobs += [
                np.zeros(num_delta, dtype=np.float32),
                rollout_turn.completion_logprobs,
            ]
            sample_in_progress.advantage += [
                np.zeros(num_delta, dtype=np.float32),
                np.full(num_completion, rollout_advantage, dtype=np.float32),
            ]
            sample_in_progress.images = images
            sample_in_progress.image_placeholders = image_placeholders
            sample_in_progress.min_policy_version = min(
                sample_in_progress.min_policy_version, rollout_turn.min_policy_version
            )
            sample_in_progress.max_policy_version = max(
                sample_in_progress.max_policy_version, rollout_turn.max_policy_version
            )
            if rollout_turn.completion_topk_token_ids is not None:
                # One row per completion (loss) token; prompt and env-reply tokens get no rows.
                sample_in_progress.topk_token_ids.append(
                    rollout_turn.completion_topk_token_ids
                )
                sample_in_progress.topk_logprobs.append(
                    rollout_turn.completion_topk_logprobs
                )

            prev_len = rollout_turn.num_prompt_tokens + num_completion
            prev_images, prev_image_placeholders = images, image_placeholders

        if sample_in_progress is not None:
            training_samples.append(
                sample_in_progress.to_training_sample(
                    num_mtp_layers=self._num_mtp_layers
                )
            )
        return training_samples
