# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import traceback
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from typing import Any, Protocol, TYPE_CHECKING

import numpy as np
from renderers import Message, PlaceholderRange

from torchtitan.rl.observability import metrics as m

if TYPE_CHECKING:
    # Type-only: importing the generator module here would pull in vLLM at import time.
    from torchtitan.rl.generator.types import SamplingConfig
    from torchtitan.rl.transport.rdma_object import RDMAObject


@dataclass(frozen=True, kw_only=True, slots=True)
class PromptImage:
    """One image of a prompt: the image file and its patch grid. Where the image sits in
    the prompt's tokens is the prompt's (`Prompt.image_placeholders`).

    Prompts carry the image file's bytes instead of pixels; the generator and the
    trainer turn them into pixel values (`VisionProcessor.resize_and_normalize`, then
    `patchify`).

    Example (a 64x64-patch image):

        PromptImage(
            hash_value="9f2c...",
            source_path="./assets/datasets/geometry3k/images/train/00000_0.png",
            grid_thw=(1, 64, 64),
            data=b"\\xff\\xd8\\xff\\xe0...",  # the JPEG file
        )
    """

    hash_value: str
    """Hash of `data`, the image file's content (`hash_image_file`). The generator also
    passes it to vLLM as the image's multimodal hash (salted with the policy version), so
    requests showing the same file share encoder outputs and prefix-cache entries."""

    source_path: str
    """Where the rollout worker read `data`: the image part's path in the prompt's message,
    on the rollout worker's file system. Only error messages and the rollout recorder use it;
    the generator and the trainer read `data`, not this path."""

    grid_thw: tuple[int, int, int]
    """Raw patch grid ``(T, H, W)`` before spatial merging."""

    data: bytes | RDMAObject = field(repr=False, compare=False)
    """The image file's bytes (JPEG, PNG, ...). Not compared: ``hash_value`` is their hash.
    From a rollout worker to generator rank 0, a file of at least
    `BaseRolloutWorker.Config.rdma_min_image_bytes` is instead an `RDMAObject` that stays in
    the rollout worker (`keep_image_files`); generator rank 0 reads it before generating
    (`read_image_files`)."""

    def file_bytes(self) -> bytes:
        """`data` as bytes: every image past generator rank 0's read holds them."""
        assert isinstance(
            self.data, bytes
        ), f"image {self.hash_value}: its file is still in the rollout worker"
        return self.data


@dataclass(frozen=True, kw_only=True, slots=True)
class Prompt:
    """What `GenerateFn` generates from: the prompt's tokens and the images its placeholder
    tokens stand for.

    Each image is a run of placeholder tokens in `token_ids`, at its `image_placeholders`
    entry, and its `PromptImage` names the file that fills them. This is the form the
    renderer emits (``RenderedTokens``), vLLM takes (prompt ids, placeholder ranges and mm
    hashes, one list each) and the trainer packs, so no layer converts it.

    Example (a text prompt, and a prompt whose 4 image placeholders start at token 1):

        Prompt(token_ids=[1, 2, 3])
        Prompt(
            token_ids=[1, 9, 9, 9, 9, 2],
            images=(PromptImage(hash_value="9f2c...", ...),),
            image_placeholders=(PlaceholderRange(offset=1, length=4),),
        )
    """

    token_ids: list[int]  # [num_prompt_tokens]
    """The tokenized prompt, including each image's placeholder tokens."""

    images: tuple[PromptImage, ...] = ()
    """Images whose placeholder tokens are in `token_ids`, in prompt order. Empty for text."""

    image_placeholders: tuple[PlaceholderRange, ...] = ()
    """Where each image sits in `token_ids`: ``images[i]`` fills ``token_ids[offset : offset +
    length]`` of ``image_placeholders[i]``. ``length`` is the image's number of placeholder
    tokens (`VisionProcessor.num_placeholder_tokens`)."""

    def __post_init__(self) -> None:
        if len(self.images) != len(self.image_placeholders):
            raise ValueError(
                f"A prompt has {len(self.images)} images but "
                f"{len(self.image_placeholders)} image placeholder ranges."
            )


@dataclass(frozen=True, slots=True)
class RolloutTurnID:
    """A turn's id: (group, sibling rollout, turn index); renders to the generator request_id.

    Example:

        RolloutTurnID(group_id=5, rollout_id=2, turn_id=0).to_string()
        # -> "group=5/rollout=2/turn=0"
        RolloutTurnID(group_id=5, rollout_id=2, turn_id=0).to_string(include_turn=False)
        # -> "group=5/rollout=2"
    """

    group_id: int
    """Globally-unique GRPO group id; siblings share it (the sticky-routing key, sans turn)."""
    rollout_id: int
    """Sibling index within the group (0..group_size-1)."""
    turn_id: int
    """Turn index within the rollout; for a TrainingSample, the turn where begins.
    This is not 0 when a single rollout is split into multiple training samples."""

    def to_string(self, *, include_turn: bool = True) -> str:
        base = f"group={self.group_id}/rollout={self.rollout_id}"
        return f"{base}/turn={self.turn_id}" if include_turn else base


@dataclass(kw_only=True, slots=True)
class Completion:
    """A single generated sequence from the generator.

    Example:

        Completion(min_policy_version=7, max_policy_version=7, request_id="r0", token_ids=[12, 9],
                   token_logprobs=[-0.2, -1.1], finish_reason="stop",
                   metrics=[Metric("generator/queue_time_ms", ...)])
    """

    min_policy_version: int
    """Oldest policy version among this turn's decode."""
    max_policy_version: int
    """Newest policy version among this turn's decode."""
    # TODO(async-rl): for exact per-token version attribution, switch the engine to
    #   RequestOutputKind.CUMULATIVE and record (start_token, version) boundaries; today we keep only
    #   the per-turn min (min_policy_version) / max (max_policy_version).
    request_id: str
    """Echoes the id the caller passed to `generate`, so callers can validate
    ordered completions or map by id."""
    token_ids: list[int]
    token_logprobs: list[float]
    topk_token_ids: np.ndarray | None = None
    """[num_tokens, k] int32 ids of the generator's k most likely tokens at each position;
    None unless `SamplingConfig.num_topk_logprobs` > 0."""
    topk_logprobs: np.ndarray | None = None
    """[num_tokens, k] float32 generator logprobs of `topk_token_ids`; -inf pads a row shorter
    than k (a kept set, with top-k/top-p sampling)."""
    finish_reason: str | None = None
    """vLLM `CompletionOutput.finish_reason` ("stop" | "length" | "abort" | "error")"""

    metrics: list[m.Metric] = field(default_factory=list)
    """Per-generation metrics measured by the generator (latencies); the
    controller attaches them to the rollout turn."""


class GenerateFn(Protocol):
    """Generate one model completion for a prompt.

    The Rollouter calls this once per turn and gets back a `Completion`. It does not need to know
    how or where generation runs. It can be a monarch actor, a router, an http endpoint, etc.
    """

    async def __call__(
        self,
        prompt: Prompt,
        *,
        request_id: str,
        group_id: int,
        routing_session_id: str | None = None,
        sampling_config: SamplingConfig | None = None,
    ) -> Completion | None:
        """Run one generation.

        Args:
            prompt: The prompt to generate from: its tokens and images. Its large image files
                may stay in the rollout worker (`PromptImage.data`); the generator reads them.
            request_id: Unique per call; identifies the exact turn (e.g. ".../turn=2") in logs.
            group_id: Rollout group this call belongs to. Calls of one group share a prefix
                cache namespace, so siblings and later turns can reuse the group's KV.
            routing_session_id: Optional stable key for the routing session this call
                belongs to. A router may use it for session affinity, routing same-key
                calls to the same generator when possible. `None` means no affinity.
            sampling_config: Optional per-call sampling overrides.

        Returns:
            The generated `Completion`, or `None` if none is produced.
        """


class ReleaseSessionFn(Protocol):
    """Tell the generator side that a routing session makes no more model calls.

    Called once per routing session, after its last call, so the generator side can release the
    session's resources, e.g. its KV cache. Never raises: a failed release is logged.
    """

    async def __call__(self, *, routing_session_id: str) -> None:
        """Release one routing session.

        Args:
            routing_session_id: The `routing_session_id` the rollout passed to `GenerateFn`.
        """


# TODO: let users add a status, change what is trainable, without editing this file
class RolloutStatus(StrEnum):
    """How a rollout ended. Used to debug and decide if a rollout is trainable."""

    COMPLETED = "completed"
    """The env ended the episode."""

    DROPPED = "dropped"
    """Declined by the env's grader (e.g. bad reference answer). Not trained, not an error."""

    ERROR = "error"
    """Any other failure the policy may have caused, e.g. it killed its own agent's process."""

    ERROR_INFRA = "error_infra"
    """A failure outside the policy, e.g. an unreachable generator or a crashed env."""

    ERROR_PARSE = "error_parse"
    """The completion couldn't be parsed, e.g. a malformed tool call."""

    ERROR_TIMEOUT = "error_timeout"
    """A deadline passed, e.g. the policy ran a command that never ends. Counts as the policy's
    failure."""

    ERROR_UNKNOWN = "error_unknown"
    """The env can't tell how the rollout ended, e.g. a stop it doesn't map. Not trained, so a
    wrong guess can't train."""

    FIRST_PROMPT_TOO_LONG = "first_prompt_too_long"
    """The first prompt alone reached `max_rollout_tokens`, so the policy never answered. A data
    problem."""

    ONGOING = "ongoing"
    """Still running."""

    TRUNCATED_LENGTH = "truncated_length"
    """The rollout ran out of tokens: its last completion hit its limit, or the env's token budget
    ran out."""

    TRUNCATED_MAX_TURNS = "truncated_max_turns"
    """The turn limit was reached."""

    TRUNCATED_PROMPT_TOO_LONG = "truncated_prompt_too_long"
    """A later prompt reached `max_rollout_tokens`, e.g. after a long tool result: it leaves no
    room for one output token."""

    def is_truncated(self) -> bool:
        return self in (
            RolloutStatus.TRUNCATED_LENGTH,
            RolloutStatus.TRUNCATED_PROMPT_TOO_LONG,
            RolloutStatus.TRUNCATED_MAX_TURNS,
        )

    def is_error(self) -> bool:
        return self in (
            RolloutStatus.ERROR,
            RolloutStatus.ERROR_INFRA,
            RolloutStatus.ERROR_PARSE,
            RolloutStatus.ERROR_TIMEOUT,
            RolloutStatus.ERROR_UNKNOWN,
            RolloutStatus.FIRST_PROMPT_TOO_LONG,
        )

    def is_trainable(self) -> bool:
        """False for a status that is never scored or trained, e.g. ERROR_INFRA: a failure
        outside the policy says nothing about the policy."""
        return self not in (
            RolloutStatus.DROPPED,
            RolloutStatus.ERROR_INFRA,
            RolloutStatus.ERROR_UNKNOWN,
            RolloutStatus.FIRST_PROMPT_TOO_LONG,
        )

    def is_terminal(self) -> bool:
        return self is not RolloutStatus.ONGOING


@dataclass(kw_only=True, slots=True)
class RolloutTurn:
    """One turn: the prompt fed to the generator + the sampled completion +
    the env's reply, in both token and message space. Rubrics score it and
    `TrainingSampleBuilder` turns the rollout into training samples.

    A turn doesn't store its full prompt. It stores how many leading tokens it copies from the previous
    turn's prompt + completion, then its new tokens and the images among them (`prompt_messages` stay
    in full):

        full prompt = (previous prompt + completion)[:prompt_prefix_len] + prompt_delta_token_ids
        full prompt images = previous prompt's images before prompt_prefix_len + prompt_delta_images

    Example: the previous turn's prompt is [0, 1, 2] and its completion [3].

        this turn's prompt   prompt_prefix_len  prompt_delta_token_ids
        [0, 1, 2, 3, 4, 5]   4                  [4, 5]                  # continues
        [0, 1, 9, 3]         2                  [9, 3]                  # edited 2 -> 9: 3 is stored again

    Per-token fields are numpy arrays, not lists: a group pickles as raw bytes from the rollout worker
    to the controller, and the GC doesn't track them.
    """

    # TODO: add a `logs` field (raw prompt/response text, finish_reason, timings)
    # so a turn can be dumped and inspected without re-deriving from tokens.

    rollout_id: RolloutTurnID
    """Identifies this turn (group, sibling index, turn index)."""

    # Fields needed for training
    prompt_prefix_len: int
    """Length of the longest prefix shared with the previous turn's prompt + completion; set by `split_prompt`."""

    prompt_delta_token_ids: np.ndarray  # [num_prompt_tokens - prompt_prefix_len] int32
    """The prompt after its first `prompt_prefix_len` tokens."""

    prompt_delta_images: tuple[PromptImage, ...] = ()
    """The images in `prompt_delta_token_ids`; the images before `prompt_prefix_len` are the
    previous turn's."""

    prompt_delta_image_placeholders: tuple[PlaceholderRange, ...] = ()
    """Where each of `prompt_delta_images` sits in the full prompt (see
    `Prompt.image_placeholders`)."""

    completion_token_ids: np.ndarray  # [num_completion_tokens] int32
    """This turn's completion token ids."""

    completion_logprobs: np.ndarray  # [num_completion_tokens] float32
    """This turn's completion token logprobs generated by the generator policy."""

    completion_topk_token_ids: np.ndarray | None = None  # [num_completion_tokens, k]
    """The generator's top-k int32 token ids at each completion position (`Completion.topk_token_ids`)."""

    completion_topk_logprobs: np.ndarray | None = None  # [num_completion_tokens, k]
    """The generator's float32 logprobs of `completion_topk_token_ids`; -inf pads a row shorter
    than k (a kept set with top-k/top-p sampling, or a Verifiers head shortened by a tie)."""

    # Filtering
    min_policy_version: int | None = None
    """Oldest policy version this turn was sampled under; `None` if no generation happened."""

    max_policy_version: int | None = None
    """Newest policy version this turn was sampled under; `None` if no generation happened."""

    # Logging
    prompt_messages: list[Message] = field(
        default_factory=list
    )  # [num_prompt_messages]
    """Full conversation up to this turn, not a delta."""

    completion_message: Message | None = None
    """This turn's completion decoded into a message by the renderer (the TokenEnv's parse,
    not the raw generator output)."""

    env_messages: list[Message] = field(default_factory=list)  # [num_env_messages]
    """This turn env's reply messages (tool / user)."""

    # For rubrics
    env_rewards: dict[str, float] = field(default_factory=dict)
    """This turn optional reward signals the env attached; the rubric decides how to use them."""

    metrics: list[m.Metric] = field(default_factory=list)
    """Per-turn metrics produced during rollouts"""

    @property
    def num_prompt_tokens(self) -> int:
        """Length of the full prompt this turn generated from."""
        return self.prompt_prefix_len + len(self.prompt_delta_token_ids)


def split_prompt(
    prompt: Prompt | np.ndarray, previous: Prompt | np.ndarray
) -> tuple[int, np.ndarray]:
    """Split a prompt into the part shared with the previous turn and the new part.

    The shared prefix is the longest run of equal tokens that also shows the same images. An
    image that is not the previous turn's image at the same place (e.g. another file with the
    same number of placeholder tokens) ends the prefix at its first placeholder token, so every
    changed image is in the new part.

    Args:
        prompt: this turn's full prompt: a `Prompt`, or a text prompt's token ids as an array.
        previous: the previous turn's prompt + completion, of the same type as `prompt`, with the
            previous prompt's images; `Prompt(token_ids=[])` or an empty array on the first turn.

    Returns:
        `(prompt_prefix_len, prompt_delta_token_ids)`: the length of the shared prefix, and the
        prompt after it.

    Example (a list here is short for `Prompt(token_ids=list)`; a plain list raises):
        split_prompt([0, 1, 2, 3, 4, 5], previous=[0, 1, 2, 3])  # -> (4, array([4, 5])): continues
        split_prompt([0, 1, 9, 3], previous=[0, 1, 2, 3])        # -> (2, array([9, 3])): history edited
        split_prompt([0, 1, 2], previous=[])                     # -> (0, array([0, 1, 2])): first turn

        # Token ids as arrays:
        split_prompt(np.array([0, 1, 9, 3]), previous=np.array([0, 1, 2, 3]))  # -> (2, array([9, 3]))

        # Tokens 1-2 are image placeholders in both, but the image changed from a to b:
        split_prompt(
            Prompt(token_ids=[0, 7, 7, 3], images=(b,), image_placeholders=(PlaceholderRange(1, 2),)),
            previous=Prompt(token_ids=[0, 7, 7, 3], images=(a,), image_placeholders=(PlaceholderRange(1, 2),)),
        )  # -> (1, array([7, 7, 3]))
    """
    if isinstance(prompt, np.ndarray):
        # Text-only array fast path: find the first mismatch with one vectorized compare.
        shared_len = min(len(prompt), len(previous))
        mismatches = np.flatnonzero(prompt[:shared_len] != previous[:shared_len])
        prefix_len = int(mismatches[0]) if mismatches.size else shared_len
        return prefix_len, prompt[prefix_len:].astype(np.int32, copy=False)

    prompt_token_ids, previous_token_ids = prompt.token_ids, previous.token_ids
    # Common case: the prompt extends the previous turn. One list compare, no Python loop.
    if prompt_token_ids[: len(previous_token_ids)] == previous_token_ids:
        prefix_len = len(previous_token_ids)
    else:
        prefix_len = 0
        for token, previous_token in zip(prompt_token_ids, previous_token_ids):
            if token != previous_token:
                break
            prefix_len += 1
    # Equal placeholder tokens can show another image: end the prefix at the first image in it
    # that the previous prompt does not have at the same place.
    for index, placeholder in enumerate(prompt.image_placeholders):
        if placeholder.offset >= prefix_len:
            break
        if (
            index >= len(previous.images)
            or prompt.images[index].hash_value != previous.images[index].hash_value
            or (placeholder.offset, placeholder.length)
            != (
                previous.image_placeholders[index].offset,
                previous.image_placeholders[index].length,
            )
        ):
            prefix_len = placeholder.offset
            break
    return prefix_len, np.asarray(prompt_token_ids[prefix_len:], dtype=np.int32)


@dataclass(kw_only=True, slots=True)
class Rollout:
    """A complete rollout: ordered turns + terminal state + reward + identifier."""

    group_id: int
    """Prompt-group ID; siblings share it for advantage centering."""

    rollout_id: int
    """Sibling index within the group (0..group_size-1)."""

    turns: list[RolloutTurn] = field(default_factory=list)  # [num_turns]
    """Ordered rollout turns; each stores its prompt as a delta on the previous turn (see `RolloutTurn`)."""
    # TODO: let a turn be a delta on any earlier turn, not just the previous one, so a turn that resumes
    # an older turn (a retry, or a main agent after a subagent) stores only its new tokens.

    status: RolloutStatus
    """Rollout-level terminal status."""

    # TODO: make it per token, e.g. to give each turn of a multi-turn rollout its own reward.
    #   Not done yet: `RubricOutput.reward` and the advantage estimators give one float per rollout.
    reward: float | None = None
    """Final weighted reward, filled by the rubric. None if the rollout wasn't scored."""

    reward_breakdown: dict[str, float] = field(default_factory=dict)
    """Raw per-reward-function values, filled by the rubric."""

    # TODO: make it per token
    advantage: float | None = None
    """Advantage for this sample."""

    logs: dict[str, Any] = field(default_factory=dict)
    """Rollouter-specific debug record, e.g. why the rollout failed. `logs["errors"]`, if set, is a
    list of `error_entry` dicts, counted in `<prefix>/errors/<type>`. Saved with the rollout by
    `RolloutSampleRecorder`; not used for training."""


# TODO: consider typed errors (`RolloutError`: type, message, traceback)
# as Verifiers' `Trace.errors` and `Trace.info`
def error_entry(error: Exception) -> dict[str, str]:
    """One `Rollout.logs["errors"]` entry for an exception.

    Example:
        error_entry(ConnectionError("generator unreachable"))
        # -> {"type": "ConnectionError", "message": "generator unreachable", "traceback": "Traceback ..."}
    """
    return {
        "type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }


@dataclass(kw_only=True, slots=True)
class RolloutGroup:
    group_id: int
    """Prompt-group ID; siblings share it for advantage centering."""

    rollouts: list[Rollout]  # [group_size]
    """Sibling rollouts sampled from the group's shared prompt. Empty on a failed generation."""

    metrics: list[m.Metric] = field(default_factory=list)
    """Rollout-origin metrics that ride with this group to the trainer (a failed group carries its failure metric)."""


@dataclass(frozen=True, slots=True)
class RolloutTurnLengths:
    """A turn's array lengths, which the training batch builder plans from instead of the arrays
    (`RolloutGroupMetadata.turn_lengths`)."""

    num_prompt_delta_tokens: int
    """`len(prompt_delta_token_ids)`."""

    num_completion_tokens: int
    """`len(completion_token_ids)`."""

    completion_nonfinite_logprob_offsets: tuple[int, ...]
    """Positions in the completion whose generator logprob is not finite (no loss there);
    usually empty. Positions, not a count: an MTP depth's loss-token count skips a sample's
    first positions, so it depends on where they are."""


@dataclass(frozen=True, slots=True)
class RolloutGroupMetadata:
    """A rollout group without its bytes: what the training batch builder plans from. The rollout worker makes
    it (`from_group`) and keeps the group itself for the trainer.

    `group` keeps every field except the bytes: each `np.ndarray` field of each turn is cut to 0
    rows (same dtype and trailing shape, e.g. int32 [0, 32] for top-k ids) and each image's
    `data` is b"". The turns keep their class.

    So any value derived from a turn's arrays is 0 on a metadata turn, with no error (e.g.
    `len(turn.completion_token_ids)` and the delta part of `turn.num_prompt_tokens`): read
    lengths from `turn_lengths`.
    """

    group: RolloutGroup

    turn_lengths: tuple[tuple[RolloutTurnLengths, ...], ...]
    """[rollout][turn], in `group.rollouts` and `Rollout.turns` order."""

    @classmethod
    def from_group(cls, group: RolloutGroup) -> RolloutGroupMetadata:
        """`group`'s metadata. Every `np.ndarray` field of a turn counts as an array, so a
        per-token field a feature adds (e.g. top-k logprobs) is cut without code here.

        Example:
            rollout_group_metadata = RolloutGroupMetadata.from_group(group)
            rollout_group_metadata.group.rollouts[0].turns[0].completion_token_ids  # array([], dtype=int32)
            rollout_group_metadata.turn_lengths[0][0].num_completion_tokens          # 221
        """
        # TODO: drop the logging fields (each turn's `prompt_messages` and `env_messages`, each
        # rollout's `logs` and `reward_breakdown`) here and from the group the rollout worker
        # stores (`BaseRolloutWorker.store_group`), which a leader fetches. Training reads none of them
        # after the rollout worker, which already computed the metrics and recorded the group.
        return cls(
            group=replace(
                group,
                rollouts=[
                    replace(
                        rollout,
                        turns=[_turn_without_bytes(turn) for turn in rollout.turns],
                    )
                    for rollout in group.rollouts
                ],
            ),
            turn_lengths=tuple(
                rollout_turn_lengths(rollout) for rollout in group.rollouts
            ),
        )


@functools.cache
def _field_names(turn_type: type) -> tuple[str, ...]:
    return tuple(turn_field.name for turn_field in fields(turn_type))


def turn_arrays(turn: RolloutTurn) -> dict[str, np.ndarray]:
    """Each `np.ndarray` field of `turn`, by name: its per-token arrays, including any a
    `RolloutTurn` subclass adds (e.g. top-k logprobs)."""
    return {
        name: value
        for name in _field_names(type(turn))
        if isinstance(value := getattr(turn, name), np.ndarray)
    }


def _turn_without_bytes(turn: RolloutTurn) -> RolloutTurn:
    """`turn` with each array cut to 0 rows (same dtype and trailing shape) and each image's file
    empty."""
    return replace(
        turn,
        **{
            name: np.empty((0, *array.shape[1:]), dtype=array.dtype)
            for name, array in turn_arrays(turn).items()
        },
        prompt_delta_images=tuple(
            replace(image, data=b"") for image in turn.prompt_delta_images
        ),
    )


def rollout_turn_lengths(rollout: Rollout) -> tuple[RolloutTurnLengths, ...]:
    """The lengths of each of `rollout`'s turns' arrays, in turn order."""
    turn_lengths = []
    for turn in rollout.turns:
        finite = np.isfinite(turn.completion_logprobs)
        turn_lengths.append(
            RolloutTurnLengths(
                num_prompt_delta_tokens=len(turn.prompt_delta_token_ids),
                num_completion_tokens=len(turn.completion_token_ids),
                completion_nonfinite_logprob_offsets=(
                    () if finite.all() else tuple(np.flatnonzero(~finite).tolist())
                ),
            )
        )
    return tuple(turn_lengths)
