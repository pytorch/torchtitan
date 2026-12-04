# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for direct rollout worker execution."""

import asyncio
import logging
import random
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from monarch.actor import ActorError
from renderers import (
    ParsedResponse,
    PlaceholderRange,
    Qwen3RendererConfig,
    RenderedTokens,
)

from torchtitan.components.renderer import from_renderers

from torchtitan.components.tokenizer import HuggingFaceTokenizer

from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.rollout import Prompt, PromptImage, RolloutGroup, RolloutStatus
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.message_env import MessageEnvInitOutput, MessageEnvStepOutput
from torchtitan.rl.rollout.recorder import RolloutSampleRecorder
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker
from torchtitan.rl.rollout.rubric import RewardFn, Rubric, RubricOutput
from torchtitan.rl.rollout.token_env import TokenEnv, TokenEnvOutput
from torchtitan.rl.rollout.types import Completion
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import rdma_error, RDMAError, read_image_files

from tests.rl.unit_tests.cpu.test_rollout_utils import rollout_to_training_samples
from tests.rl.unit_tests.cpu.transport.rdma_loopback import use_loopback_rdma


class _Config:
    def __init__(self, value) -> None:
        self._value = value

    def build(self, **kwargs):
        return self._value


class _MessageEnvConfig:
    def build(self, *, env_input):
        return env_input


class _TokenEnv:
    def __init__(self) -> None:
        self.closed = False

    async def init(self) -> TokenEnvOutput:
        return TokenEnvOutput(
            next_prompt=Prompt(token_ids=[1, 2]),
            next_prompt_messages=[{"role": "user", "content": "prompt"}],
            status=RolloutStatus.ONGOING,
        )

    async def step(self, completion: Completion) -> TokenEnvOutput:
        if completion.finish_reason == "abort":
            # What `TokenEnv.step` returns for a response the generator cut short.
            return TokenEnvOutput(next_prompt=None, status=RolloutStatus.ERROR_INFRA)
        return TokenEnvOutput(
            next_prompt=None,
            status=RolloutStatus.COMPLETED,
            completion_message={"role": "assistant", "content": "answer"},
        )

    async def close(self) -> None:
        self.closed = True


class _TokenEnvConfig:
    def __init__(self) -> None:
        self.envs: list[_TokenEnv] = []
        self.renderers: list[object] = []

    def build(self, *, message_env, renderer) -> _TokenEnv:
        env = _TokenEnv()
        self.envs.append(env)
        self.renderers.append(renderer)
        return env


class _Rubric:
    async def score_group(self, rollouts, env_input):
        return [
            RubricOutput(reward=float(rollout.rollout_id + 1)) for rollout in rollouts
        ]


class _AdvantageEstimator:
    def __call__(self, group):
        return [rollout.reward * 10 for rollout in group.rollouts]


class _CustomWorker(MessageEnvRolloutWorker):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.custom_setting = config.custom_setting

    def make_env_group(self, **kwargs):
        self.make_env_group_called = True
        return super().make_env_group(**kwargs)

    async def score_group(self, rollouts, env_input):
        self.score_group_called = True
        return await super().score_group(rollouts, env_input)


class _GenerateFn:
    def __init__(self) -> None:
        self.calls = []

    async def __call__(self, prompt, **kwargs) -> Completion:
        self.calls.append((prompt, kwargs))
        return Completion(
            min_policy_version=3,
            max_policy_version=3,
            request_id=kwargs["request_id"],
            token_ids=[4],
            token_logprobs=[-0.5],
            topk_token_ids=np.array([[4, 9]], dtype=np.int32),
            topk_logprobs=np.array([[-0.5, -1.5]], dtype=np.float32),
            finish_reason="stop",
        )


def test_worker_executes_group_without_actor_mesh(tmp_path) -> None:
    async def run() -> None:
        generate_fn = _GenerateFn()
        token_env_config = _TokenEnvConfig()
        # A MessageEnvRolloutWorker takes its own config, so the worker is usable without a
        # Rollouter or an actor mesh.
        worker_config = SimpleNamespace(
            custom_setting="custom",
            rubric=_Config(_Rubric()),
            message_env=_MessageEnvConfig(),
            token_env=token_env_config,
            advantage=_Config(_AdvantageEstimator()),
            recorder=RolloutSampleRecorder.Config(),
            rdma_min_image_bytes=None,
            rdma_min_group_bytes=None,
        )
        worker = _CustomWorker(worker_config)
        released = []

        async def release_session_fn(**kwargs) -> None:
            released.append(kwargs)

        await worker.setup_async(
            tokenizer_config=HuggingFaceTokenizer.Config(),
            renderer_config=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
            hf_assets_path="tests/assets/tokenizer",
            dump_dir=str(tmp_path),
            worker_rank=0,
        )
        group = await worker.run_group(
            generate_fn=generate_fn,
            release_session_fn=release_session_fn,
            sample="sample",
            group_id=7,
            group_size=2,
            sampling=SamplingConfig(seed=11),
        )

        assert group.group_id == 7
        assert isinstance(worker, _CustomWorker)
        assert isinstance(worker.rubric, _Rubric)
        assert isinstance(worker.advantage_estimator, _AdvantageEstimator)
        assert worker.custom_setting == "custom"
        assert worker.make_env_group_called
        assert worker.score_group_called
        assert [rollout.reward for rollout in group.rollouts] == [1.0, 2.0]
        assert [rollout.advantage for rollout in group.rollouts] == [10.0, 20.0]
        # The generator's top-k rides on the turn, for ScoreCentering.
        assert group.rollouts[0].turns[0].completion_topk_token_ids.tolist() == [[4, 9]]
        assert all(env.closed for env in token_env_config.envs)
        assert [type(r).__name__ for r in token_env_config.renderers] == [
            "Qwen3Renderer",
            "Qwen3Renderer",
        ]
        assert [call[1]["request_id"] for call in generate_fn.calls] == [
            "group=7/rollout=0/turn=0",
            "group=7/rollout=1/turn=0",
        ]
        assert [call[1]["sampling_config"].seed for call in generate_fn.calls] == [
            11,
            12,
        ]
        # Each rollout releases its routing session after its last turn.
        assert released == [
            {"routing_session_id": "group=7/rollout=0"},
            {"routing_session_id": "group=7/rollout=1"},
        ]

        # Setup started this process's metrics, and `run_group` added them to the training group.
        assert "rollout_worker/ram_gib" in [metric.key for metric in group.metrics]

    asyncio.run(run())


class _RewritingRenderer:
    """Bridges each turn, or rewrites the history and makes TokenEnv re-render it, at random."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.prompts: list[list[int]] = [[1, 2, 3]]

    def render(self, messages, *, tools=None, add_generation_prompt=False):
        return RenderedTokens(token_ids=list(self.prompts[-1]))

    def bridge_to_next_turn(
        self, previous_prompt_ids, previous_completion_ids, new_messages, *, tools=None
    ):
        reply = [self.rng.randrange(100)]
        kind = self.rng.choice(["continue", "strip_thinking", "prefix", "reset"])
        if kind == "continue":
            next_prompt = previous_prompt_ids + previous_completion_ids + reply
        elif kind == "strip_thinking":
            next_prompt = previous_prompt_ids + previous_completion_ids[1:] + reply
        elif kind == "prefix":
            num_kept = self.rng.randint(0, len(previous_prompt_ids))
            next_prompt = previous_prompt_ids[:num_kept]
        else:
            next_prompt = [1] + reply
        self.prompts.append(next_prompt)

        # Only a continuation bridges; a rewrite returns None, as when a renderer can't bridge
        if kind == "continue":
            return RenderedTokens(token_ids=list(next_prompt))
        return None

    def parse_response(self, token_ids, *, tools=None):
        return ParsedResponse(
            content=str(token_ids), reasoning_content=None, tool_calls=[]
        )


class _CountingMessageEnv:
    """Replies to every turn and ends the rollout after `num_turns` turns."""

    def __init__(self, num_turns: int) -> None:
        self.num_turns = num_turns
        self.num_steps = 0

    async def init(self) -> MessageEnvInitOutput:
        return MessageEnvInitOutput(
            init_prompt_messages=[{"role": "user", "content": "task"}]
        )

    async def step(self, completion_message) -> MessageEnvStepOutput:
        self.num_steps += 1
        return MessageEnvStepOutput(
            env_messages=[{"role": "user", "content": "reply"}],
            done=self.num_steps == self.num_turns,
        )

    async def close(self) -> None:
        pass


class _RewardRolloutId(RewardFn):
    """Rewards rollout_id + 1."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout, env_input) -> float:
        return float(rollout.rollout_id + 1)


@pytest.mark.parametrize(
    "fails_in, errors",
    [
        ("generate call", [("ConnectionError", "generator unreachable")]),
        # Nothing raised: the env step returns ERROR_INFRA (this test's TokenEnv records no error).
        ("aborted generation", []),
    ],
)
def test_a_failed_rollout_is_kept_logged_once_and_left_out_of_the_advantage(
    fails_in: str, errors: list[tuple[str, str]], caplog, tmp_path
) -> None:
    class _GenerateFnFailingRolloutZero(_GenerateFn):
        async def __call__(self, prompt, **kwargs) -> Completion:
            completion = await super().__call__(prompt, **kwargs)
            if kwargs["request_id"].startswith("group=7/rollout=0/"):
                if fails_in == "generate call":
                    raise ConnectionError("generator unreachable")
                if fails_in == "aborted generation":
                    completion.finish_reason = "abort"
            return completion

    async def release_session_fn(**kwargs) -> None:
        pass

    async def run() -> RolloutGroup:
        worker = MessageEnvRolloutWorker(
            SimpleNamespace(
                # The stock rubric would give rollout 0 reward 1, had it scored it.
                rubric=Rubric.Config(reward_fns=[_RewardRolloutId.Config()]),
                message_env=_MessageEnvConfig(),
                token_env=_TokenEnvConfig(),
                advantage=AdvantageEstimator.Config(),
                recorder=RolloutSampleRecorder.Config(),
                rdma_min_image_bytes=None,
                rdma_min_group_bytes=None,
            )
        )
        await worker.setup_async(
            tokenizer_config=HuggingFaceTokenizer.Config(),
            renderer_config=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
            hf_assets_path="tests/assets/tokenizer",
            dump_dir=str(tmp_path),
            worker_rank=0,
        )
        return await worker.run_group(
            generate_fn=_GenerateFnFailingRolloutZero(),
            release_session_fn=release_session_fn,
            sample="sample",
            group_id=7,
            group_size=3,
            sampling=SamplingConfig(),
        )

    with caplog.at_level(logging.WARNING):
        failed, *scored = asyncio.run(run()).rollouts
    assert failed.status is RolloutStatus.ERROR_INFRA
    assert [
        (error["type"], error["message"]) for error in failed.logs.get("errors", [])
    ] == errors
    assert caplog.text.count("rollout group=7/rollout=0 failed: ERROR_INFRA") == 1
    assert (failed.reward, failed.advantage) == (None, None)
    # Rewards 2 and 3, centered on their mean 2.5.
    assert [rollout.advantage for rollout in scored] == [-0.5, 0.5]


def test_a_failed_rdma_read_ends_the_group_instead_of_one_rollout(tmp_path) -> None:
    """Generator rank 0 failing to read a prompt's image files (an `RDMAError` inside the actor
    error) would fail every later read too: `run_group` raises it, in its task group's
    `ExceptionGroup`, with no rollout kept as `ERROR_INFRA`."""
    error = RDMAError("could not read an RDMA object")

    class _GenerateFnFailingRDMARead(_GenerateFn):
        async def __call__(self, prompt, **kwargs) -> Completion:
            raise ActorError(error)

    async def release_session_fn(**kwargs) -> None:
        pass

    async def run() -> RolloutGroup:
        worker = MessageEnvRolloutWorker(
            SimpleNamespace(
                rubric=Rubric.Config(reward_fns=[_RewardRolloutId.Config()]),
                message_env=_MessageEnvConfig(),
                token_env=_TokenEnvConfig(),
                advantage=AdvantageEstimator.Config(),
                recorder=RolloutSampleRecorder.Config(),
                rdma_min_image_bytes=None,
                rdma_min_group_bytes=None,
            )
        )
        await worker.setup_async(
            tokenizer_config=HuggingFaceTokenizer.Config(),
            renderer_config=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
            hf_assets_path="tests/assets/tokenizer",
            dump_dir=str(tmp_path),
            worker_rank=0,
        )
        return await worker.run_group(
            generate_fn=_GenerateFnFailingRDMARead(),
            release_session_fn=release_session_fn,
            sample="sample",
            group_id=7,
            group_size=3,
            sampling=SamplingConfig(),
        )

    with pytest.raises(ExceptionGroup) as raised:
        asyncio.run(run())
    assert rdma_error(raised.value) is error


def test_delta_prompts_rebuild_the_full_prompt_samples() -> None:
    # TokenEnv returns each prompt as a delta. Delta prompts must pack into the same samples as full
    # prompts: a turn joins the last sample iff its prompt extends the previous turn's prompt + completion.
    rng = random.Random(0)
    worker = MessageEnvRolloutWorker(
        SimpleNamespace(
            rubric=_Config(None),
            message_env=None,
            token_env=None,
            advantage=_Config(None),
            recorder=RolloutSampleRecorder.Config(),
            rdma_min_image_bytes=None,
            rdma_min_group_bytes=None,
        )
    )

    async def generate_fn(prompt, **kwargs) -> Completion:
        token_ids = [rng.randrange(100) for _ in range(rng.randint(1, 3))]
        return Completion(
            min_policy_version=1,
            max_policy_version=1,
            request_id=kwargs["request_id"],
            token_ids=token_ids,
            token_logprobs=[-0.5] * len(token_ids),
            finish_reason="stop",
        )

    async def release_session_fn(**kwargs) -> None:
        pass

    async def run() -> None:
        for rollout_id in range(20):
            renderer = _RewritingRenderer(rng)
            env = TokenEnv.Config(max_rollout_tokens=32768).build(
                message_env=_CountingMessageEnv(num_turns=rng.randint(1, 6)),
                renderer=renderer,
            )
            rollout = await worker._run_single_rollout(
                generate_fn=generate_fn,
                release_session_fn=release_session_fn,
                env=env,
                image_files={},
                sampling=SamplingConfig(),
                group_id=0,
                rollout_id=rollout_id,
            )
            assert rollout.status == RolloutStatus.COMPLETED
            rollout.advantage = 1.0

            expected, previous = [], []
            for turn_id, (turn, prompt) in enumerate(
                zip(rollout.turns, renderer.prompts, strict=True)
            ):
                completion = turn.completion_token_ids.tolist()
                if expected and prompt[: len(previous)] == previous:
                    expected[-1][1].extend(prompt[len(previous) :] + completion)
                else:
                    expected.append((turn_id, prompt + completion))
                previous = prompt + completion

            samples = rollout_to_training_samples(rollout)
            assert [
                (s.rollout_id.turn_id, s.token_ids.tolist()) for s in samples
            ] == expected

    asyncio.run(run())


def test_rollout_sends_and_records_prompt_images() -> None:
    image = PromptImage(
        hash_value="img-a", source_path="a.png", grid_thw=(1, 4, 4), data=b"img-a"
    )
    placeholder = PlaceholderRange(offset=1, length=4)

    class _ImageTokenEnv(_TokenEnv):
        async def init(self) -> TokenEnvOutput:
            return TokenEnvOutput(
                next_prompt=Prompt(
                    token_ids=[1, 9, 9, 9, 9, 2],
                    images=(image,),
                    image_placeholders=(placeholder,),
                ),
                status=RolloutStatus.ONGOING,
            )

    worker = MessageEnvRolloutWorker(
        SimpleNamespace(
            rubric=_Config(None),
            message_env=None,
            token_env=None,
            advantage=_Config(None),
            recorder=RolloutSampleRecorder.Config(),
            rdma_min_image_bytes=None,
            rdma_min_group_bytes=None,
        )
    )
    generate_fn = _GenerateFn()

    async def release_session_fn(**kwargs) -> None:
        pass

    rollout = asyncio.run(
        worker._run_single_rollout(
            generate_fn=generate_fn,
            release_session_fn=release_session_fn,
            env=_ImageTokenEnv(),
            image_files={},
            sampling=SamplingConfig(),
            group_id=0,
            rollout_id=0,
        )
    )
    assert generate_fn.calls[0][0].images == (image,)
    assert rollout.turns[0].prompt_delta_images == (image,)
    assert rollout.turns[0].prompt_delta_image_placeholders == (placeholder,)


def test_group_keeps_each_image_file_once_until_its_last_generate_call(
    monkeypatch,
) -> None:
    image = PromptImage(
        hash_value="img-a", source_path="a.png", grid_thw=(1, 4, 4), data=b"x" * 64
    )
    image_prompt = Prompt(
        token_ids=[1, 9, 2],
        images=(image,),
        image_placeholders=(PlaceholderRange(offset=1, length=1),),
    )

    class _TwoTurnImageTokenEnv(_TokenEnv):
        """Each sibling sends the image in two turns: init, then one ongoing step."""

        def __init__(self) -> None:
            super().__init__()
            self.num_steps = 0

        async def init(self) -> TokenEnvOutput:
            return TokenEnvOutput(
                next_prompt=image_prompt, status=RolloutStatus.ONGOING
            )

        async def step(self, completion: Completion) -> TokenEnvOutput:
            self.num_steps += 1
            if self.num_steps == 2:
                return await super().step(completion)
            return TokenEnvOutput(
                next_prompt=image_prompt, status=RolloutStatus.ONGOING
            )

    transport = use_loopback_rdma(monkeypatch)
    token_env_config = SimpleNamespace(build=lambda **kwargs: _TwoTurnImageTokenEnv())
    worker = MessageEnvRolloutWorker(
        SimpleNamespace(
            rubric=_Config(_Rubric()),
            message_env=_MessageEnvConfig(),
            token_env=token_env_config,
            advantage=_Config(_AdvantageEstimator()),
            recorder=RolloutSampleRecorder.Config(),
            rdma_min_image_bytes=64,
            rdma_min_group_bytes=None,
        )
    )
    worker._renderer = None
    read_prompts = []

    async def generate_fn(prompt, **kwargs) -> Completion:
        # The generator reads the file while the group runs.
        read_prompts.append(await read_image_files(prompt))
        return await _GenerateFn()(prompt, **kwargs)

    async def release_session_fn(**kwargs) -> None:
        pass

    async def failing_generate_fn(prompt, **kwargs) -> Completion:
        raise RDMAError("could not read an RDMA object")

    async def run() -> RolloutGroup:
        # setup_async is skipped (no renderer); it would start the process metrics.
        worker.start_process_metrics()
        group = await worker.run_group(
            generate_fn=generate_fn,
            release_session_fn=release_session_fn,
            sample="sample",
            group_id=0,
            group_size=2,
            sampling=SamplingConfig(),
        )
        # A failed read ends the run and keeps the group's file: generator rank 0 may still be
        # reading it for a sibling the task group cancelled.
        with pytest.raises(ExceptionGroup):
            await worker.run_group(
                generate_fn=failing_generate_fn,
                release_session_fn=release_session_fn,
                sample="sample",
                group_id=1,
                group_size=2,
                sampling=SamplingConfig(),
            )
        return group

    group = asyncio.run(run())

    assert all(r.status == RolloutStatus.COMPLETED for r in group.rollouts)
    # 2 siblings x 2 turns read one registered file, dropped after the group: its range is free
    # again, and each read unregistered its own buffer.
    assert [p.images[0].data for p in read_prompts] == [image.data] * 4
    assert len({remote.key for remote in transport.reads}) == 1
    [chunk] = rdma_object._owner[2]._chunks
    assert list(transport.registered.values()) == [chunk.buffer]
    # The first group's range was free again, and the failed group's file reuses it and stays.
    assert chunk.free == [(64, chunk.buffer.numel() - 64)]
