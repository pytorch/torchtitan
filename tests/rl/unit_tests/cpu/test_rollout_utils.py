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


def test_drop_overlong_rollouts() -> None:
    def _rollout(
        rollout_id: int, status: RolloutStatus, reward: float, advantage: float
    ) -> Rollout:
        rollout = _scored_rollout(
            [_turn(prompt_token_ids=[1, 2], completion_token_ids=[3, 4], version=0)],
            reward=reward,
            advantage=advantage,
        )
        rollout.status = status
        rollout.rollout_id = rollout_id
        rollout.turns[0].rollout_id = RolloutTurnID(
            group_id=0, rollout_id=rollout_id, turn_id=0
        )
        return rollout

    group = RolloutGroup(
        group_id=0,
        rollouts=[
            _rollout(0, RolloutStatus.COMPLETED, 1.0, 0.5),
            _rollout(1, RolloutStatus.TRUNCATED_MAX_TURNS, 0.0, -0.5),
            _rollout(2, RolloutStatus.TRUNCATED_LENGTH, 0.0, -0.5),
            _rollout(3, RolloutStatus.TRUNCATED_PROMPT_TOO_LONG, 0.0, -0.5),
        ],
    )

    unfiltered = TrainingSampleBuilder.Config(
        drop_zero_std_reward_groups=False, overlong_rollout_policy="train"
    ).build()
    assert len(unfiltered.build_from_group(rollout_group=group).training_samples) == 4

    filtered = TrainingSampleBuilder.Config(
        drop_zero_std_reward_groups=False, overlong_rollout_policy="drop"
    ).build()
    result = filtered.build_from_group(rollout_group=group)
    assert [sample.rollout_id.rollout_id for sample in result.training_samples] == [
        0,
        1,
    ]
    assert any(
        metric.key == "training_sample_builder/num_rollouts_dropped/overlong"
        and metric.value.value == 2.0
        for metric in result.metrics
    )

    # Mask policy keeps all samples (preserving group count), zeroes loss_mask/advantage,
    # and slices top-k rows to shape (0, k) so packing with normal top-k samples succeeds.
    normal_turn_topk = replace(
        _turn(prompt_token_ids=[1, 2], completion_token_ids=[3, 4], version=0),
        completion_topk_token_ids=np.array([[3, 5], [4, 6]], dtype=np.int32),
        completion_topk_logprobs=np.array(
            [[-0.1, -2.0], [-0.2, -3.0]], dtype=np.float32
        ),
    )
    normal_topk = _scored_rollout([normal_turn_topk], reward=1.0, advantage=0.5)
    normal_topk.rollout_id = 3
    normal_topk.turns[0].rollout_id = RolloutTurnID(group_id=2, rollout_id=3, turn_id=0)
    overlong_turn_topk = replace(
        _turn(prompt_token_ids=[1, 2], completion_token_ids=[3, 4], version=0),
        completion_topk_token_ids=np.array([[3, 5], [4, 6]], dtype=np.int32),
        completion_topk_logprobs=np.array(
            [[-0.1, -2.0], [-0.2, -3.0]], dtype=np.float32
        ),
    )
    overlong_topk = _scored_rollout([overlong_turn_topk], reward=0.0, advantage=-0.5)
    overlong_topk.status = RolloutStatus.TRUNCATED_LENGTH
    overlong_topk.rollout_id = 4
    overlong_topk.turns[0].rollout_id = RolloutTurnID(
        group_id=2, rollout_id=4, turn_id=0
    )
    mask_builder = TrainingSampleBuilder.Config(
        drop_zero_std_reward_groups=False, overlong_rollout_policy="mask"
    ).build()
    masked = mask_builder.build_from_group(
        rollout_group=RolloutGroup(group_id=2, rollouts=[normal_topk, overlong_topk])
    )
    assert len(masked.training_samples) == 2
    assert not masked.training_samples[1].loss_mask.any()
    assert not masked.training_samples[1].advantage.any()
    assert masked.training_samples[1].topk_token_ids.shape == (0, 2)
    assert masked.training_samples[1].topk_logprobs.shape == (0, 2)
    # Packing both samples together exercises np.concatenate over (2, 2) + (0, 2) top-k arrays.
    from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder

    batch_builder = TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=2,
        replays_kept_sets=False,
    )
    packed = batch_builder._pack_training_samples(masked.training_samples)
    assert packed.generator_topk_token_ids.shape == (2, 2)
    assert packed.generator_topk_logprobs.shape == (2, 2)
    assert any(
        metric.key == "training_sample_builder/num_rollouts_masked/overlong"
        and metric.value.value == 1.0
        for metric in masked.metrics
    )

    # Zero-std runs before overlong dropping: [COMPLETED(1.0), TRUNCATED_LENGTH(0.0)] keeps rollout 0.
    two_rollout_group = RolloutGroup(
        group_id=1,
        rollouts=[
            _rollout(0, RolloutStatus.COMPLETED, 1.0, 0.5),
            _rollout(1, RolloutStatus.TRUNCATED_LENGTH, 0.0, -0.5),
        ],
    )
    strict_builder = TrainingSampleBuilder.Config(
        drop_zero_std_reward_groups=True, overlong_rollout_policy="drop"
    ).build()
    strict_result = strict_builder.build_from_group(rollout_group=two_rollout_group)
    assert [
        sample.rollout_id.rollout_id for sample in strict_result.training_samples
    ] == [0]
