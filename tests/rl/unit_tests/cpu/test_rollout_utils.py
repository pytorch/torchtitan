# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for `TrainingSampleBuilder.rollout_to_training_samples` and `split_prompt`."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from renderers import PlaceholderRange

from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import Rollout, RolloutGroup, RolloutStatus, RolloutTurn
from torchtitan.rl.rollout.types import Prompt, PromptImage, RolloutTurnID, split_prompt
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder

_GROUP_ID = "step=1/group=0"

# rollout_to_training_samples is the TrainingSampleBuilder override hook; the transform is config-independent.
rollout_to_training_samples = (
    TrainingSampleBuilder.Config().build().rollout_to_training_samples
)


def _turn(
    *,
    prompt_token_ids: list[int],
    completion_token_ids: list[int],
    version: int,
    max_version: int | None = None,
    content: str = "x",
) -> RolloutTurn:
    return RolloutTurn(
        rollout_id=RolloutTurnID(group_id=_GROUP_ID, rollout_id=0, turn_id=0),
        # The full prompt for now; `_scored_rollout` stores it as a delta like the Rollouter does
        prompt_prefix_len=0,
        prompt_delta_token_ids=prompt_token_ids,
        completion_token_ids=np.array(completion_token_ids, dtype=np.int32),
        completion_logprobs=np.full(len(completion_token_ids), -0.1, dtype=np.float32),
        min_policy_version=version,
        max_policy_version=version if max_version is None else max_version,
        completion_message={"role": "assistant", "content": content},
    )


def _image(hash_value: str) -> PromptImage:
    return PromptImage(
        hash_value=hash_value,
        source_path=f"{hash_value}.png",
        grid_thw=(1, 2, 2),
        data=b"",
    )


def _scored_rollout(
    turns: list[RolloutTurn], *, reward: float, advantage: float
) -> Rollout:
    previous = Prompt(token_ids=[])
    for rollout_turn in turns:
        # `_turn` holds the full prompt and its images; store them as deltas, as TokenEnv does.
        prompt = Prompt(
            token_ids=list(rollout_turn.prompt_delta_token_ids),
            images=rollout_turn.prompt_delta_images,
            image_placeholders=rollout_turn.prompt_delta_image_placeholders,
        )
        prefix_len, delta = split_prompt(prompt, previous=previous)
        num_prefix_images = sum(
            placeholder.offset < prefix_len for placeholder in prompt.image_placeholders
        )
        rollout_turn.prompt_prefix_len = prefix_len
        rollout_turn.prompt_delta_token_ids = delta
        rollout_turn.prompt_delta_images = prompt.images[num_prefix_images:]
        rollout_turn.prompt_delta_image_placeholders = prompt.image_placeholders[
            num_prefix_images:
        ]
        previous = Prompt(
            token_ids=prompt.token_ids + rollout_turn.completion_token_ids.tolist(),
            images=prompt.images,
            image_placeholders=prompt.image_placeholders,
        )
    return Rollout(
        group_id=_GROUP_ID,
        rollout_id=0,
        status=RolloutStatus.COMPLETED,
        turns=turns,
        reward=reward,
        advantage=advantage,
    )


def test_single_turn_packs_one_training_sample() -> None:
    rollout = _scored_rollout(
        [_turn(prompt_token_ids=[1, 2], completion_token_ids=[4, 5], version=2)],
        reward=1.0,
        advantage=0.5,
    )
    [training_sample] = rollout_to_training_samples(rollout)
    assert training_sample.token_ids.tolist() == [1, 2, 4, 5]
    assert training_sample.loss_mask.tolist() == [False, False, True, True]
    assert training_sample.logprobs.tolist() == pytest.approx([0.0, 0.0, -0.1, -0.1])
    assert training_sample.min_policy_version == 2
    # advantage on the two completion tokens, 0.0 on the prompt
    assert training_sample.advantage.tolist() == pytest.approx([0.0, 0.0, 0.5, 0.5])
    assert training_sample.rollout_id == RolloutTurnID(
        group_id=_GROUP_ID, rollout_id=0, turn_id=0
    )
    # single turn at version 2 -> min == max == 2
    assert training_sample.max_policy_version == 2


@pytest.mark.parametrize("versions", [(3, 4), (4, 3)])
def test_packs_min_and_max_version_across_turns(versions: tuple[int, int]) -> None:
    # Two turns sampled at different versions; the packed training_sample records the oldest and
    # the newest. (4, 3): the session moved to a generator that had not loaded version 4 yet.
    rollout = _scored_rollout(
        [
            _turn(
                prompt_token_ids=[1, 2],
                completion_token_ids=[4, 5],
                version=versions[0],
            ),
            _turn(
                prompt_token_ids=[1, 2, 4, 5, 9],
                completion_token_ids=[7],
                version=versions[1],
            ),
        ],
        reward=1.0,
        advantage=0.5,
    )
    [training_sample] = rollout_to_training_samples(rollout)
    assert training_sample.token_ids.tolist() == [1, 2, 4, 5, 9, 7]
    assert training_sample.min_policy_version == min(versions)
    assert training_sample.max_policy_version == max(versions)


def test_multiturn_with_growing_prefix_packs_into_one_training_sample() -> None:
    # Each turn's prompt extends the prior turn's prompt+completion with the env reply
    # ([8], then [9]), so the whole trajectory packs into one training_sample.
    rollout = _scored_rollout(
        [
            _turn(prompt_token_ids=[1, 2], completion_token_ids=[4], version=2),
            _turn(
                prompt_token_ids=[1, 2, 4, 8], completion_token_ids=[5, 6], version=2
            ),
            _turn(
                prompt_token_ids=[1, 2, 4, 8, 5, 6, 9],
                completion_token_ids=[7],
                version=2,
            ),
        ],
        reward=0.8,
        advantage=-0.2,
    )
    [training_sample] = rollout_to_training_samples(rollout)
    #               P     P    a0    E1    a1    a1    E2    a2
    assert training_sample.token_ids.tolist() == [1, 2, 4, 8, 5, 6, 9, 7]
    assert training_sample.loss_mask.tolist() == [
        False,
        False,
        True,
        False,
        True,
        True,
        False,
        True,
    ]
    assert training_sample.logprobs.tolist() == pytest.approx(
        [0.0, 0.0, -0.1, 0.0, -0.1, -0.1, 0.0, -0.1]
    )
    # advantage broadcast onto every assistant token, 0.0 on prompt/env tokens
    assert training_sample.advantage.tolist() == pytest.approx(
        [0.0, 0.0, -0.2, 0.0, -0.2, -0.2, 0.0, -0.2]
    )
    assert training_sample.rollout_id == RolloutTurnID(
        group_id=_GROUP_ID, rollout_id=0, turn_id=0
    )


def test_history_edit_branches_into_separate_training_samples() -> None:
    # Turn 1's prompt does NOT extend turn 0's prompt+completion (the env rewrote history),
    # so the trajectory splits into two training_samples.
    rollout = _scored_rollout(
        [
            _turn(prompt_token_ids=[1, 2], completion_token_ids=[4], version=1),
            _turn(prompt_token_ids=[90, 91], completion_token_ids=[5], version=1),
        ],
        reward=0.5,
        advantage=0.1,
    )
    first, second = rollout_to_training_samples(rollout)
    assert first.token_ids.tolist() == [1, 2, 4]
    assert first.loss_mask.tolist() == [False, False, True]
    # first segment opens at turn 0, the branch (history edit) opens at turn 1
    assert first.rollout_id == RolloutTurnID(
        group_id=_GROUP_ID, rollout_id=0, turn_id=0
    )
    assert second.token_ids.tolist() == [90, 91, 5]
    assert second.loss_mask.tolist() == [False, False, True]
    assert second.rollout_id == RolloutTurnID(
        group_id=_GROUP_ID, rollout_id=0, turn_id=1
    )
    assert first.advantage.tolist() == pytest.approx([0.0, 0.0, 0.1])
    assert second.advantage.tolist() == pytest.approx([0.0, 0.0, 0.1])


def test_training_samples_carry_the_images_of_their_turns() -> None:
    # Turn 1 extends turn 0 and adds image b; turn 2 compacts the history (a new branch) and
    # shows image b again at a new offset.
    image_a, image_b = _image("a"), _image("b")
    at_1, at_5 = PlaceholderRange(offset=1, length=1), PlaceholderRange(
        offset=5, length=1
    )
    turns = [
        _turn(prompt_token_ids=[1, 7, 2], completion_token_ids=[4], version=1),
        _turn(prompt_token_ids=[1, 7, 2, 4, 3, 7], completion_token_ids=[5], version=1),
        _turn(prompt_token_ids=[90, 7, 91], completion_token_ids=[6], version=1),
    ]
    # Each turn's full prompt images; `_scored_rollout` stores them as deltas.
    turns[0].prompt_delta_images = (image_a,)
    turns[0].prompt_delta_image_placeholders = (at_1,)
    turns[1].prompt_delta_images = (image_a, image_b)
    turns[1].prompt_delta_image_placeholders = (at_1, at_5)
    turns[2].prompt_delta_images = (image_b,)
    turns[2].prompt_delta_image_placeholders = (at_1,)

    rollout = _scored_rollout(turns, reward=0.5, advantage=0.1)
    first, second = rollout_to_training_samples(rollout)

    # Turn 1 stores only b; turn 2 starts over (prefix 0), so it stores its image.
    assert [turn.prompt_delta_images for turn in rollout.turns] == [
        (image_a,),
        (image_b,),
        (image_b,),
    ]

    assert first.token_ids.tolist() == [1, 7, 2, 4, 3, 7, 5]
    assert (first.images, first.image_placeholders) == (
        (image_a, image_b),
        (at_1, at_5),
    )
    assert second.token_ids.tolist() == [90, 7, 91, 6]
    assert (second.images, second.image_placeholders) == ((image_b,), (at_1,))


def test_an_image_swapped_in_place_branches() -> None:
    # Turn 1 keeps every token of turn 0 but shows image b where a was: the placeholder
    # tokens are equal, so only the images tell that turn 0's completion saw a.
    image_a, image_b = _image("a"), _image("b")
    at_1 = PlaceholderRange(offset=1, length=1)
    turns = [
        _turn(prompt_token_ids=[1, 7, 2], completion_token_ids=[4], version=1),
        _turn(prompt_token_ids=[1, 7, 2, 4, 3], completion_token_ids=[5], version=1),
    ]
    turns[0].prompt_delta_images = (image_a,)
    turns[0].prompt_delta_image_placeholders = (at_1,)
    turns[1].prompt_delta_images = (image_b,)
    turns[1].prompt_delta_image_placeholders = (at_1,)

    rollout = _scored_rollout(turns, reward=0.5, advantage=0.1)
    first, second = rollout_to_training_samples(rollout)

    # split_prompt ends turn 1's shared prefix at the swapped image.
    assert rollout.turns[1].prompt_prefix_len == 1
    assert rollout.turns[1].prompt_delta_images == (image_b,)

    assert (first.token_ids.tolist(), first.images) == ([1, 7, 2, 4], (image_a,))
    assert (second.token_ids.tolist(), second.images) == (
        [1, 7, 2, 4, 3, 5],
        (image_b,),
    )


@pytest.mark.parametrize("offset", [1, 8])
def test_a_delta_image_outside_the_delta_raises(offset: int) -> None:
    # Turn 1's delta is tokens [5, 8); its image must sit there, at full-prompt positions:
    # 1 is a position inside the delta, 8 runs past the prompt.
    turns = [
        _turn(prompt_token_ids=[1, 7, 2], completion_token_ids=[4], version=1),
        _turn(
            prompt_token_ids=[1, 7, 2, 4, 3, 7, 9], completion_token_ids=[5], version=1
        ),
    ]
    rollout = _scored_rollout(turns, reward=0.5, advantage=0.1)
    rollout.turns[1].prompt_delta_images = (_image("b"),)
    rollout.turns[1].prompt_delta_image_placeholders = (
        PlaceholderRange(offset=offset, length=1),
    )

    with pytest.raises(ValueError, match="outside its prompt delta"):
        rollout_to_training_samples(rollout)


def test_rewrite_that_keeps_a_prefix_branches_then_continues() -> None:
    # Turn 1 keeps [1, 2] but rewrites turn 0's completion [4] as [7] (e.g. thinking stripped), so it
    # stores only [7] and opens a new training_sample; turn 2 continues it with the env reply [9].
    rollout = _scored_rollout(
        [
            _turn(prompt_token_ids=[1, 2], completion_token_ids=[4], version=1),
            _turn(prompt_token_ids=[1, 2, 7], completion_token_ids=[5], version=1),
            _turn(
                prompt_token_ids=[1, 2, 7, 5, 9], completion_token_ids=[6], version=2
            ),
        ],
        reward=0.5,
        advantage=0.1,
    )
    stored = [
        (rollout_turn.prompt_prefix_len, rollout_turn.prompt_delta_token_ids.tolist())
        for rollout_turn in rollout.turns
    ]
    assert stored == [(0, [1, 2]), (2, [7]), (4, [9])]
    first, second = rollout_to_training_samples(rollout)
    assert first.token_ids.tolist() == [1, 2, 4]
    assert second.token_ids.tolist() == [1, 2, 7, 5, 9, 6]
    assert second.loss_mask.tolist() == [False, False, False, True, False, True]
    assert second.rollout_id.turn_id == 1
    assert (second.min_policy_version, second.max_policy_version) == (1, 2)


@pytest.mark.parametrize(
    "prompt_prefix_len, prompt_delta_token_ids",
    [
        # past the previous turn's end: would train on a truncated prompt
        (9, [8]),
        # a full prompt stored as the delta: would open a sample per turn
        (0, [1, 2, 4, 8]),
    ],
)
def test_prefix_that_is_not_the_longest_raises(
    prompt_prefix_len: int, prompt_delta_token_ids: list[int]
) -> None:
    rollout = _scored_rollout(
        [_turn(prompt_token_ids=[1, 2], completion_token_ids=[4], version=1)],
        reward=0.0,
        advantage=0.0,
    )
    rollout.turns.append(
        RolloutTurn(
            rollout_id=RolloutTurnID(group_id=_GROUP_ID, rollout_id=0, turn_id=1),
            prompt_prefix_len=prompt_prefix_len,
            prompt_delta_token_ids=np.array(prompt_delta_token_ids, dtype=np.int32),
            completion_token_ids=np.array([5], dtype=np.int32),
            completion_logprobs=np.array([-0.1], dtype=np.float32),
            min_policy_version=1,
            max_policy_version=1,
        )
    )
    with pytest.raises(ValueError, match="split_prompt"):
        rollout_to_training_samples(rollout)


@pytest.mark.parametrize(
    "prompt, previous, expected",
    [
        ([1, 2, 4, 5, 9], [1, 2, 4, 5], (4, [9])),  # continues
        ([1, 2, 7], [1, 2, 4, 5], (2, [7])),  # history rewritten after [1, 2]
        ([1, 2], [1, 2, 4, 5], (2, [])),  # strict prefix of the previous tokens
        ([1, 2], [], (0, [1, 2])),  # first turn
        ([], [1, 2], (0, [])),  # empty prompt
    ],
)
@pytest.mark.parametrize("token_ids_as", ["prompt", "array"])
def test_split_prompt(prompt, previous, expected, token_ids_as) -> None:
    # The native rollout passes `Prompt`s; the Verifiers converter passes int32 arrays.
    if token_ids_as == "prompt":
        prompt_prefix_len, prompt_delta_token_ids = split_prompt(
            Prompt(token_ids=prompt), previous=Prompt(token_ids=previous)
        )
    else:
        prompt_prefix_len, prompt_delta_token_ids = split_prompt(
            np.array(prompt, np.int32), previous=np.array(previous, np.int32)
        )
    assert (prompt_prefix_len, prompt_delta_token_ids.tolist()) == expected
    assert prompt_delta_token_ids.dtype == np.int32


@pytest.mark.parametrize(
    "previous_image, previous_placeholder, expected",
    [
        ("a", PlaceholderRange(offset=1, length=2), (4, [5])),  # same image: continues
        ("b", PlaceholderRange(offset=1, length=2), (1, [7, 7, 3, 5])),  # image changed
        ("a", PlaceholderRange(offset=2, length=2), (1, [7, 7, 3, 5])),  # image moved
        (None, None, (1, [7, 7, 3, 5])),  # no image before
    ],
)
def test_split_prompt_ends_the_prefix_at_a_changed_image(
    previous_image, previous_placeholder, expected
) -> None:
    # Tokens 1-2 are equal placeholder tokens in both prompts; only the images differ.
    prompt = Prompt(
        token_ids=[0, 7, 7, 3, 5],
        images=(_image("a"),),
        image_placeholders=(PlaceholderRange(offset=1, length=2),),
    )
    previous = Prompt(
        token_ids=[0, 7, 7, 3],
        images=(_image(previous_image),) if previous_image else (),
        image_placeholders=(previous_placeholder,) if previous_placeholder else (),
    )

    prompt_prefix_len, prompt_delta_token_ids = split_prompt(prompt, previous=previous)

    assert (prompt_prefix_len, prompt_delta_token_ids.tolist()) == expected


@pytest.mark.parametrize(
    "completions",
    [
        [[4], []],  # turn 1's generate fn returned no tokens
        [[], [4]],  # turn 0's did
        [],  # no turn at all
    ],
)
def test_build_from_group_drops_a_rollout_with_an_empty_completion(
    completions: list[list[int]],
) -> None:
    # A rollout with an empty turn, or no turn, is a rollouter bug: drop that rollout and count it;
    # keep the others.
    prompts = [[1, 2], [1, 2, 4, 8]]
    empty = _scored_rollout(
        [
            _turn(prompt_token_ids=prompt, completion_token_ids=completion, version=1)
            for prompt, completion in zip(prompts, completions)
        ],
        reward=0.0,
        advantage=1.0,
    )
    kept = []
    for rollout_id, reward in [(1, 1.0), (2, 0.0)]:
        rollout = _scored_rollout(
            [_turn(prompt_token_ids=[1, 2], completion_token_ids=[5], version=1)],
            reward=reward,
            advantage=1.0,
        )
        rollout.rollout_id = rollout_id
        kept.append(rollout)

    group = (
        TrainingSampleBuilder.Config()
        .build()
        .build_from_group(
            rollout_group=RolloutGroup(group_id=_GROUP_ID, rollouts=[empty, *kept])
        )
    )

    assert [sample.rollout_id.rollout_id for sample in group.training_samples] == [1, 2]
    [dropped] = [
        metric
        for metric in group.metrics
        if metric.key == "training_sample_builder/num_rollouts_dropped/empty_turn"
    ]
    assert dropped.value.value == 1.0


def test_build_from_group_trains_a_zero_advantage_rollout_and_counts_it() -> None:
    # Rewards [1, 0, 0.5]: the 0.5 rollout sits at the group's mean reward, so its advantage is 0.
    rollouts = []
    for rollout_id, (reward, advantage) in enumerate(
        [(1.0, 0.5), (0.0, -0.5), (0.5, 0.0)]
    ):
        rollout = _scored_rollout(
            [_turn(prompt_token_ids=[1, 2], completion_token_ids=[5], version=1)],
            reward=reward,
            advantage=advantage,
        )
        rollout.rollout_id = rollout_id
        rollouts.append(rollout)

    group = (
        TrainingSampleBuilder.Config()
        .build()
        .build_from_group(
            rollout_group=RolloutGroup(group_id=_GROUP_ID, rollouts=rollouts)
        )
    )

    trained = [sample.rollout_id.rollout_id for sample in group.training_samples]
    assert trained == [0, 1, 2]
    [zero_advantage_frac] = [
        metric
        for metric in group.metrics
        if metric.key == "training_sample_builder/zero_advantage_frac"
    ]
    # 1 of the 3 trained rollouts has advantage 0.
    assert zero_advantage_frac.value.value == 1.0
    assert zero_advantage_frac.value.count == 3


@pytest.mark.parametrize(
    "status, completions, reason",
    [
        # its code raised before the first turn ended
        (RolloutStatus.ERROR_INFRA, [], "untrainable"),
        # it raised after a turn
        (RolloutStatus.ERROR_INFRA, [[5]], "untrainable"),
        # a rollouter bug: trainable, no advantage
        (RolloutStatus.COMPLETED, [[5]], "no_advantage"),
    ],
)
def test_build_from_group_skips_an_unscored_rollout_but_trains_its_siblings(
    status: RolloutStatus, completions: list[list[int]], reason: str
) -> None:
    # A rollout with no advantage isn't trained, and is counted by reason. Its siblings still train.
    failed = Rollout(
        group_id=_GROUP_ID,
        rollout_id=0,
        status=status,
        turns=[
            _turn(prompt_token_ids=[1, 2], completion_token_ids=completion, version=1)
            for completion in completions
        ],
    )
    siblings = []
    for rollout_id, reward in [(1, 0.0), (2, 1.0)]:
        sibling = _scored_rollout(
            [_turn(prompt_token_ids=[1, 2], completion_token_ids=[5], version=1)],
            reward=reward,
            advantage=reward - 0.5,
        )
        sibling.rollout_id = rollout_id
        siblings.append(sibling)

    group = (
        TrainingSampleBuilder.Config()
        .build()
        .build_from_group(
            rollout_group=RolloutGroup(group_id=_GROUP_ID, rollouts=[failed, *siblings])
        )
    )

    assert [sample.rollout_id.rollout_id for sample in group.training_samples] == [1, 2]
    [dropped] = [
        metric
        for metric in group.metrics
        if metric.key == f"training_sample_builder/num_rollouts_dropped/{reason}"
    ]
    assert dropped.value.value == 1.0


def test_build_from_group_drops_a_group_left_with_one_scored_rollout() -> None:
    # 1 of 2 siblings raised: the one left has advantage 0, so the group teaches nothing.
    failed = Rollout(group_id=_GROUP_ID, rollout_id=0, status=RolloutStatus.ERROR_INFRA)
    left = _scored_rollout(
        [_turn(prompt_token_ids=[1, 2], completion_token_ids=[5], version=1)],
        reward=1.0,
        advantage=0.0,
    )
    left.rollout_id = 1

    group = (
        TrainingSampleBuilder.Config()
        .build()
        .build_from_group(
            rollout_group=RolloutGroup(group_id=_GROUP_ID, rollouts=[failed, left])
        )
    )

    assert group.training_samples == []
    assert "training_sample_builder/num_groups_dropped_zero_std" in [
        metric.key for metric in group.metrics
    ]


def test_group_filters_preserve_group_id_for_commit() -> None:
    builder = TrainingSampleBuilder.Config().build()

    failed = builder.build_from_group(
        rollout_group=RolloutGroup(group_id=7, rollouts=[])
    )

    empty_completion = _scored_rollout(
        [_turn(prompt_token_ids=[1], completion_token_ids=[], version=1)],
        reward=0.0,
        advantage=0.0,
    )
    empty_completion.group_id = 8
    untrainable = builder.build_from_group(
        rollout_group=RolloutGroup(group_id=8, rollouts=[empty_completion])
    )

    first = _scored_rollout(
        [_turn(prompt_token_ids=[1], completion_token_ids=[2], version=1)],
        reward=1.0,
        advantage=0.0,
    )
    second = _scored_rollout(
        [_turn(prompt_token_ids=[1], completion_token_ids=[3], version=1)],
        reward=1.0,
        advantage=0.0,
    )
    first.group_id = second.group_id = 9
    zero_std = builder.build_from_group(
        rollout_group=RolloutGroup(group_id=9, rollouts=[first, second])
    )

    invalid_logprob = _scored_rollout(
        [_turn(prompt_token_ids=[1], completion_token_ids=[2], version=1)],
        reward=1.0,
        advantage=1.0,
    )
    invalid_logprob.group_id = 10
    invalid_logprob.turns[0].completion_logprobs = np.array([np.nan], dtype=np.float32)
    no_valid_tokens = builder.build_from_group(
        rollout_group=RolloutGroup(group_id=10, rollouts=[invalid_logprob])
    )

    filtered_groups = [failed, untrainable, zero_std, no_valid_tokens]
    assert [group.group_id for group in filtered_groups] == [7, 8, 9, 10]
    assert all(not group.training_samples for group in filtered_groups)


def test_topk_rows_follow_loss_tokens_across_turns() -> None:
    first = replace(
        _turn(prompt_token_ids=[1, 2], completion_token_ids=[4, 5], version=0),
        completion_topk_token_ids=np.array([[4, 9], [5, 8]], dtype=np.int32),
        completion_topk_logprobs=np.array([[-0.1, -2.0], [-0.2, -3.0]], np.float32),
    )
    second = replace(
        _turn(prompt_token_ids=[1, 2, 4, 5, 9], completion_token_ids=[7], version=0),
        completion_topk_token_ids=np.array([[7, 3]], dtype=np.int32),
        completion_topk_logprobs=np.array([[-0.3, -1.5]], np.float32),
    )

    [training_sample] = rollout_to_training_samples(
        _scored_rollout([first, second], reward=1.0, advantage=0.5)
    )

    # One row per loss token; the prompt and the env reply (token 9) get none.
    assert training_sample.token_ids.tolist() == [1, 2, 4, 5, 9, 7]
    assert training_sample.loss_mask.tolist() == [False, False, True, True, False, True]
    assert training_sample.topk_token_ids.tolist() == [[4, 9], [5, 8], [7, 3]]
    np.testing.assert_allclose(
        training_sample.topk_logprobs, [[-0.1, -2.0], [-0.2, -3.0], [-0.3, -1.5]]
    )


def _add_routed_expert_rows(rollout: Rollout) -> Rollout:
    """Give each turn the rows vLLM returns for it; each row holds its token's id."""
    previous: list[int] = []
    for turn in rollout.turns:
        prompt = (
            previous[: turn.prompt_prefix_len] + turn.prompt_delta_token_ids.tolist()
        )
        sequence = prompt + turn.completion_token_ids.tolist()
        start = max(turn.prompt_prefix_len - 1, 0)
        turn.routed_expert_ids = np.array(sequence[start:-1], dtype=np.uint8).reshape(
            -1, 1, 1
        )
        previous = sequence
    return rollout


@pytest.mark.parametrize(
    "second_prompt, prompt_prefix_len",
    [([7, 8], 0), ([1, 8], 1), ([1, 2, 8], 2), ([1, 2, 3, 8], 3)],
)
def test_routed_expert_rows_follow_token_positions(
    second_prompt: list[int], prompt_prefix_len: int
) -> None:
    # Prefix 3 continues the first turn's [1, 2, 3]; shorter prefixes branch into a new sample,
    # which copies the shared prefix's rows from the first sample.
    rollout = _add_routed_expert_rows(
        _scored_rollout(
            [
                _turn(prompt_token_ids=[1, 2], completion_token_ids=[3], version=0),
                _turn(
                    prompt_token_ids=second_prompt, completion_token_ids=[9], version=0
                ),
            ],
            reward=1.0,
            advantage=0.5,
        )
    )
    assert rollout.turns[1].prompt_prefix_len == prompt_prefix_len

    training_samples = (
        TrainingSampleBuilder.Config()
        .build(replay_routed_experts=True)
        .rollout_to_training_samples(rollout)
    )

    assert len(training_samples) == (1 if prompt_prefix_len == 3 else 2)
    for training_sample in training_samples:
        assert (
            training_sample.routed_expert_ids[:, 0, 0].tolist()
            == training_sample.token_ids[:-1].tolist()
        )


def _rollout_with_rows(rollout_id: int, reward: float) -> Rollout:
    rollout = _add_routed_expert_rows(
        _scored_rollout(
            [_turn(prompt_token_ids=[1, 2], completion_token_ids=[5, 6], version=1)],
            reward=reward,
            advantage=reward - 0.5,
        )
    )
    rollout.rollout_id = rollout_id
    return rollout


@pytest.mark.parametrize("rewards", [[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
def test_rollout_with_bad_routed_expert_ids_is_dropped(rewards: list[float]) -> None:
    # Rollout 0 has a turn without rows, rollout 1 one row too few. Their siblings train, unless
    # what is left has zero reward std: [1, 1] after dropping two 0-reward rollouts.
    rollouts = [
        _rollout_with_rows(rollout_id, reward)
        for rollout_id, reward in enumerate(rewards)
    ]
    rollouts[0].turns[0].routed_expert_ids = None
    rollouts[1].turns[0].routed_expert_ids = rollouts[1].turns[0].routed_expert_ids[1:]

    group = (
        TrainingSampleBuilder.Config()
        .build(replay_routed_experts=True)
        .build_from_group(
            rollout_group=RolloutGroup(group_id=_GROUP_ID, rollouts=rollouts)
        )
    )

    metrics = {
        metric.key: metric.value.value
        for metric in group.metrics
        if metric.key.startswith("training_sample_builder/num_")
    }
    assert (
        metrics["training_sample_builder/num_rollouts_dropped/no_routed_expert_ids"]
        == 1
    )
    assert (
        metrics[
            "training_sample_builder/num_rollouts_dropped/routed_expert_ids_count_mismatch"
        ]
        == 1
    )
    if rewards[2] == rewards[3]:
        assert group.training_samples == []
        assert metrics["training_sample_builder/num_groups_dropped_zero_std"] == 1
    else:
        assert [s.rollout_id.rollout_id for s in group.training_samples] == [2, 3]


def test_filter_group() -> None:
    builder = TrainingSampleBuilder.Config().build(replay_routed_experts=True)

    # A failed group: nothing to filter, so its failure metric stays alone.
    assert builder.filter_group(RolloutGroup(group_id=_GROUP_ID, rollouts=[])) == (
        [],
        [],
    )

    # Zero std: no rollouts, with main's zero-std metrics.
    zero_std = [_rollout_with_rows(rollout_id, 1.0) for rollout_id in range(2)]
    rollouts, metrics = builder.filter_group(
        RolloutGroup(group_id=_GROUP_ID, rollouts=zero_std)
    )
    assert rollouts == []
    assert m.MetricsProcessor._aggregate_metrics(metrics) == {
        "rollout_reward/group_zero_std_frac/mean": 1.0,
        "training_sample_builder/num_groups_dropped_zero_std/sum": 1.0,
    }

    # Every rollout dropped, and the zero-std drop doesn't take it: no samples, the filter's
    # metrics, and no group metrics of zero rollouts (NaN).
    without_rows = [_rollout_with_rows(rollout_id, 1.0) for rollout_id in range(2)]
    for rollout in without_rows:
        rollout.turns[0].routed_expert_ids = None
    for drop_zero_std_reward_groups, group_rollouts in (
        (False, without_rows),
        (True, without_rows[:1]),
    ):
        group = (
            TrainingSampleBuilder.Config(
                drop_zero_std_reward_groups=drop_zero_std_reward_groups
            )
            .build(replay_routed_experts=True)
            .build_from_group(
                rollout_group=RolloutGroup(group_id=_GROUP_ID, rollouts=group_rollouts)
            )
        )
        assert group.training_samples == []
        assert m.MetricsProcessor._aggregate_metrics(group.metrics) == {
            "training_sample_builder/num_rollouts_dropped/no_routed_expert_ids/sum": float(
                len(group_rollouts)
            ),
            "rollout_reward/group_zero_std_frac/mean": float(len(group_rollouts) > 1),
        }
