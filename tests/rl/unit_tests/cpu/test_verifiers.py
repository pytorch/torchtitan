# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the optional Verifiers rollout integration."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import numpy as np
import pytest

pytest.importorskip("verifiers")

from aiohttp import ClientSession

from torchtitan.rl.examples.verifiers.data import VerifiersTaskSample
from torchtitan.rl.examples.verifiers.generation_server import (
    _parse_sampling_config,
    _validate_token_ids,
    GenerationServer,
    VerifiersGenerationMetadata,
)
from torchtitan.rl.examples.verifiers.rollouter import (
    _trainable_token_spans,
    VERIFIERS_REWARD_KEY,
    verifiers_rollout_logs,
    VerifiersRolloutWorker,
)
from torchtitan.rl.generator.types import RequestSampling, SamplingConfig
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.rollouter import log_failed_rollout
from torchtitan.rl.rollout.types import Completion, Rollout, RolloutStatus
from verifiers.v1.trace import Error as VerifiersError


def test_train_client_config_carries_an_in_tree_renderer() -> None:
    """The renderer config reaches environment-server workers inside Verifiers' client
    config; an in-tree renderer named by `CustomRendererConfig` survives that trip."""
    from renderers import CustomRendererConfig
    from verifiers.v1.configs.client import TrainClientConfig

    from tests.unit_tests.cpu.components.test_renderer import IN_TREE_RENDERER_PATH

    renderer = CustomRendererConfig(
        import_path=IN_TREE_RENDERER_PATH, enable_thinking=False
    )
    sent = TrainClientConfig(
        base_url="http://127.0.0.1:1",
        api_key_var="",
        renderer=renderer,
        renderer_model_name="tests/assets/tokenizer",
    )

    received = TrainClientConfig.model_validate_json(sent.model_dump_json())

    assert received.renderer == renderer


def test_muse_glimmer_renderer_survives_verifiers_worker_config() -> None:
    """An in-tree renderer produces the same tokens before and after transport."""
    from renderers import create_renderer, CustomRendererConfig
    from torchtitan.components.renderer import from_renderers
    from torchtitan.components.tokenizer import HuggingFaceTokenizer
    from torchtitan.models.muse_glimmer.atem import render_atem_tool_call

    from torchtitan.models.muse_glimmer.renderer import (
        EOM_ID,
        EOM_STR,
        EOT_ID,
        EOT_STR,
        MESSAGE_ID,
        MESSAGE_STR,
        MuseGlimmerRenderer,
        MuseGlimmerRendererConfig,
        START_ID,
        START_STR,
    )
    from verifiers.v1.configs.client import TrainClientConfig

    special_ids = {
        START_STR: START_ID,
        MESSAGE_STR: MESSAGE_ID,
        EOM_STR: EOM_ID,
        EOT_STR: EOT_ID,
    }

    class TokenizerBackend:
        def token_to_id(self, token):
            return special_ids.get(token)

        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return SimpleNamespace(ids=list(text.encode()))

    class WorkerTokenizer:
        bos_token = None
        bos_token_id = None
        name_or_path = "muse-tokenizer"

        def convert_tokens_to_ids(self, token):
            return special_ids.get(token)

        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return list(text.encode())

        def decode(self, token_ids, skip_special_tokens=False):
            assert not skip_special_tokens
            special_tokens = {
                token_id: token for token, token_id in special_ids.items()
            }
            return "".join(
                special_tokens[token_id]
                if token_id in special_tokens
                else chr(token_id)
                for token_id in token_ids
            )

    titan_tokenizer = SimpleNamespace(
        tokenizer=TokenizerBackend(),
        tokenizer_path="muse-tokenizer",
        bos_token=None,
        eos_token=None,
        bos_id=None,
        eos_id=None,
    )
    renderers_config = CustomRendererConfig(
        import_path="torchtitan.models.muse_glimmer.renderer.MuseGlimmerRenderer",
        reasoning_strength="low",
        knowledge_cutoff="2025-01-01",
        current_date="2026-10-13",
        retain_reasoning_in_history=False,
        answer_from_reasoning_fallback=True,
        thinking_retention="tool_cycle",
    )
    config = from_renderers(renderers_config)
    sent = TrainClientConfig(
        base_url="http://127.0.0.1:1",
        api_key_var="",
        renderer=renderers_config,
        renderer_model_name="muse-tokenizer",
    )
    received = TrainClientConfig.model_validate_json(sent.model_dump_json())

    trainer_renderer = config.build(
        tokenizer=cast(HuggingFaceTokenizer, titan_tokenizer)
    )
    worker_renderer = create_renderer(WorkerTokenizer(), received.renderer)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "think", "content": "hello"},
    ]

    assert isinstance(trainer_renderer, MuseGlimmerRenderer)
    assert isinstance(worker_renderer, MuseGlimmerRenderer)
    assert isinstance(worker_renderer._config, MuseGlimmerRendererConfig)
    assert worker_renderer._config == trainer_renderer._config
    assert worker_renderer.is_prefix_stable is False
    assert worker_renderer.render_ids(
        messages, add_generation_prompt=True
    ) == trainer_renderer.render_ids(messages, add_generation_prompt=True)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Find an answer",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            },
        }
    ]
    tool_messages = [
        {"role": "user", "content": "find an answer"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "search", "arguments": {"query": "hello"}},
                }
            ],
        },
    ]
    assert worker_renderer.render_ids(tool_messages, tools=tools) == (
        trainer_renderer.render_ids(tool_messages, tools=tools)
    )
    completion_ids = (
        list(" to=search".encode())
        + [MESSAGE_ID]
        + list(render_atem_tool_call("search", {"query": "hello"}).encode())
        + [EOT_ID]
    )
    parsed = worker_renderer.parse_response(
        completion_ids,
        prompt_ids=worker_renderer.render_ids(
            [{"role": "user", "content": "find an answer"}],
            tools=tools,
            add_generation_prompt=True,
        ),
        tools=tools,
    )
    assert parsed.tool_calls[0].name == "search"
    assert parsed.tool_calls[0].arguments == {"query": "hello"}


def test_setup_async_builds_the_train_client_and_bypasses_the_proxy(
    monkeypatch,
) -> None:
    from renderers import CustomRendererConfig
    from torchtitan.components.renderer import from_renderers
    from torchtitan.components.tokenizer import HuggingFaceTokenizer

    # `setup_async` edits both proxy variables; monkeypatch restores them after the test.
    monkeypatch.setenv("no_proxy", ".corp.internal")
    monkeypatch.setenv("NO_PROXY", "metadata.internal")
    serving = []

    @contextlib.asynccontextmanager
    async def serving_env():
        serving.append("entered")
        yield

    worker = object.__new__(VerifiersRolloutWorker)
    worker._config = SimpleNamespace(renderer_multiplex=8)
    worker._generation_server = SimpleNamespace(
        start=AsyncMock(), base_url="http://127.0.0.1:2/v1"
    )
    worker._verifiers_env = SimpleNamespace(serving=serving_env)
    worker._serving = contextlib.AsyncExitStack()
    renderers_config = CustomRendererConfig(
        import_path="torchtitan.models.muse_glimmer.renderer.MuseGlimmerRenderer",
        reasoning_strength="low",
    )
    config = from_renderers(renderers_config)

    asyncio.run(
        worker.setup_async(
            tokenizer_config=cast(HuggingFaceTokenizer.Config, None),
            renderer_config=config,
            hf_assets_path="muse-checkpoint",
        )
    )

    # Raises AttributeError if setup didn't start the metrics.
    worker.flush_process_metrics(group_id=0)

    sent = worker._train_client_config
    # The worker's agents call its own generation server.
    assert sent.base_url == "http://127.0.0.1:2/v1"
    assert sent.renderer == renderers_config
    assert sent.renderer_model_name == "muse-checkpoint"
    assert serving == ["entered"]
    # Both spellings keep their entries, and Verifiers' calls to 127.0.0.1 skip the proxy.
    expected = ".corp.internal,metadata.internal,127.0.0.1,localhost"
    assert os.environ["no_proxy"] == os.environ["NO_PROXY"] == expected


def test_trainable_token_spans() -> None:
    assert _trainable_token_spans(np.array([False, True, True, False, True])) == [
        (1, 3),
        (4, 5),
    ]
    assert _trainable_token_spans(np.array([True, True])) == [(0, 2)]
    assert _trainable_token_spans(np.array([False])) == []


def test_verifiers_trace_preserves_generation_metadata() -> None:
    from verifiers.v1.types import AssistantMessage as VerifiersAssistantMessage

    node = SimpleNamespace(
        token_ids=[10, 11, 12, 13],
        mask=[False, False, True, True],
        logprobs=[-0.2, -0.3],
        sampled=True,
        message=VerifiersAssistantMessage(content="Answer: $42$"),
    )
    trace = SimpleNamespace(
        nodes=[node],
        branches=[
            SimpleNamespace(
                nodes=[node],
                token_ids=np.array([10, 11, 12, 13]),
                logprobs=np.array([0.0, 0.0, -0.2, -0.3]),
                trainable=True,
            )
        ],
    )
    turns = VerifiersRolloutWorker.trace_to_rollout_turns(
        trace=trace,
        generation_metadata=VerifiersGenerationMetadata(
            min_policy_version=3,
            max_policy_version=4,
            metrics=[],
        ),
        group_id=5,
        rollout_id=2,
        num_topk_logprobs=0,
    )

    assert len(turns) == 1
    assert turns[0].prompt_prefix_len == 0
    assert turns[0].prompt_delta_token_ids.tolist() == [10, 11]
    assert turns[0].completion_token_ids.tolist() == [12, 13]
    assert turns[0].completion_logprobs.tolist() == pytest.approx([-0.2, -0.3])
    assert turns[0].completion_message == {
        "role": "assistant",
        "content": "Answer: $42$",
    }
    assert turns[0].min_policy_version == 3
    assert turns[0].max_policy_version == 4


def test_verifiers_multiturn_trace_matches_titanrl_rollout_structure() -> None:
    from verifiers.v1.types import AssistantMessage as VerifiersAssistantMessage

    first_node = SimpleNamespace(
        token_ids=[10, 11],
        mask=[False, True],
        logprobs=[-0.1],
        sampled=True,
        message=VerifiersAssistantMessage(content="first"),
    )
    second_node = SimpleNamespace(
        token_ids=[12, 13],
        mask=[False, True],
        logprobs=[-0.2],
        sampled=True,
        message=VerifiersAssistantMessage(content="second"),
    )
    trace = SimpleNamespace(
        nodes=[first_node, second_node],
        branches=[
            SimpleNamespace(
                nodes=[first_node, second_node],
                token_ids=np.array([10, 11, 12, 13]),
                logprobs=np.array([0.0, -0.1, 0.0, -0.2]),
                trainable=True,
            )
        ],
    )
    turns = VerifiersRolloutWorker.trace_to_rollout_turns(
        trace=trace,
        generation_metadata=VerifiersGenerationMetadata(
            min_policy_version=3,
            max_policy_version=8,
            metrics=[],
        ),
        group_id=5,
        rollout_id=2,
        num_topk_logprobs=0,
    )

    assert [turn.min_policy_version for turn in turns] == [3, 3]
    assert [turn.max_policy_version for turn in turns] == [8, 8]
    # turn 1's prompt [10, 11, 12] continues turn 0's [10] + [11], so it stores only [12]
    stored = [
        (turn.prompt_prefix_len, turn.prompt_delta_token_ids.tolist()) for turn in turns
    ]
    assert stored == [(0, [10]), (2, [12])]
    assert [turn.completion_token_ids.tolist() for turn in turns] == [[11], [13]]
    assert [turn.completion_logprobs.tolist() for turn in turns] == [
        pytest.approx([-0.1]),
        pytest.approx([-0.2]),
    ]


def test_verifiers_second_branch_stores_its_prompt_as_a_delta_on_the_first() -> None:
    from verifiers.v1.types import AssistantMessage as VerifiersAssistantMessage

    def node(token_ids: list[int], content: str) -> SimpleNamespace:
        message = VerifiersAssistantMessage(content=content)
        return SimpleNamespace(
            token_ids=token_ids,
            mask=[False, True],
            logprobs=[-0.1],
            sampled=True,
            message=message,
        )

    shared = node([10, 11], "a")
    first_leaf = node([12, 13], "b")
    second_leaf = node([14, 15], "c")
    trace = SimpleNamespace(
        nodes=[shared, first_leaf, second_leaf],
        branches=[
            SimpleNamespace(
                nodes=[shared, first_leaf],
                token_ids=np.array([10, 11, 12, 13]),
                logprobs=np.array([0.0, -0.1, 0.0, -0.2]),
                trainable=True,
            ),
            SimpleNamespace(
                nodes=[shared, second_leaf],
                token_ids=np.array([10, 11, 14, 15]),
                logprobs=np.array([0.0, -0.1, 0.0, -0.3]),
                trainable=True,
            ),
        ],
    )
    turns = VerifiersRolloutWorker.trace_to_rollout_turns(
        trace=trace,
        generation_metadata=VerifiersGenerationMetadata(
            min_policy_version=1, max_policy_version=1, metrics=[]
        ),
        group_id=5,
        rollout_id=2,
        num_topk_logprobs=0,
    )

    # The shared node trains once; the second branch's prompt [10, 11, 14] keeps [10, 11] of the
    # previous turn's [10, 11, 12, 13], so it stores (2, [14]) and the builder opens a new sample.
    stored = [
        (turn.prompt_prefix_len, turn.prompt_delta_token_ids.tolist()) for turn in turns
    ]
    assert stored == [(0, [10]), (2, [12]), (2, [14])]
    assert [turn.completion_token_ids.tolist() for turn in turns] == [[11], [13], [15]]


def test_trace_to_rollout_turns_skips_a_branch_verifiers_marks_untrainable() -> None:
    """A branch with `trainable=False` (e.g. a rejected compaction attempt) produces no turn."""
    from verifiers.v1.trace import Branch

    user = _message_node("user", [1, 2])
    kept = _message_node("assistant", [3, 4], [-0.1, -0.2])
    rejected = _message_node("assistant", [9], [-0.5])
    trace = SimpleNamespace(
        id="trace-1",
        nodes=[user, kept, rejected],
        branches=[
            Branch(index=0, nodes=[user, kept]),
            Branch(index=1, nodes=[user, rejected], trainable=False),
        ],
    )
    turns = VerifiersRolloutWorker.trace_to_rollout_turns(
        trace=trace,
        generation_metadata=VerifiersGenerationMetadata(
            min_policy_version=1, max_policy_version=1, metrics=[]
        ),
        group_id=0,
        rollout_id=0,
        num_topk_logprobs=0,
    )
    assert [turn.completion_token_ids.tolist() for turn in turns] == [[3, 4]]


def test_trace_to_rollout_turns_reads_verifiers_arrays() -> None:
    """Verifiers' own `Branch` returns its token ids and logprobs as numpy arrays."""
    from verifiers.v1.trace import Branch

    nodes = [
        _message_node("user", [1, 2]),
        _message_node("assistant", [3, 4], [-0.1, -0.2]),
        _message_node("user", [5, 6]),
        _message_node("assistant", [7, 8], [-0.3, -0.4]),
    ]
    trace = SimpleNamespace(nodes=nodes, branches=[Branch(index=0, nodes=nodes)])

    turns = VerifiersRolloutWorker.trace_to_rollout_turns(
        trace=trace,
        generation_metadata=VerifiersGenerationMetadata(
            min_policy_version=1, max_policy_version=1, metrics=[]
        ),
        group_id=0,
        rollout_id=0,
        num_topk_logprobs=0,
    )

    assert [
        (
            turn.prompt_prefix_len,
            list(turn.prompt_delta_token_ids),
            turn.completion_token_ids.tolist(),
        )
        for turn in turns
    ] == [(0, [1, 2], [3, 4]), (4, [5, 6], [7, 8])]
    assert turns[1].completion_logprobs.tolist() == (
        np.asarray([-0.3, -0.4], dtype=np.float32).tolist()
    )


def test_trace_to_rollout_turns_pads_each_tokens_top_k_head_from_the_trace() -> None:
    """Each completion token's top-k logprobs come from the trace, padded to k with -inf where
    a tie with the k-th token shortened them."""
    from verifiers.v1.trace import Branch

    nodes = [
        _message_node("user", [1, 2]),
        _message_node(
            "assistant",
            [3, 4],
            [-0.1, -0.2],
            top_logprobs=([[3, 9], [4]], [[-0.1, -2.5], [-0.2]]),
        ),
        _message_node("user", [5]),
        _message_node(
            "assistant",
            [7, 6],
            [-0.3, -0.7],
            # Token 6 has no entries: its row pads to all -inf.
            top_logprobs=([[8, 7], []], [[-1.2, -0.3], []]),
        ),
    ]
    trace = SimpleNamespace(
        id="trace-1", nodes=nodes, branches=[Branch(index=0, nodes=nodes)]
    )

    turns = VerifiersRolloutWorker.trace_to_rollout_turns(
        trace=trace,
        generation_metadata=VerifiersGenerationMetadata(
            min_policy_version=1, max_policy_version=1, metrics=[]
        ),
        group_id=0,
        rollout_id=0,
        num_topk_logprobs=2,
    )

    assert [turn.completion_topk_token_ids.tolist() for turn in turns] == [
        [[3, 9], [4, 0]],
        [[8, 7], [0, 0]],
    ]
    assert [turn.completion_topk_logprobs.tolist() for turn in turns] == [
        np.float32([[-0.1, -2.5], [-0.2, -np.inf]]).tolist(),
        np.float32([[-1.2, -0.3], [-np.inf, -np.inf]]).tolist(),
    ]
    assert turns[0].completion_topk_token_ids.dtype == np.int32

    # A trace without top-k logprobs can't feed score centering.
    nodes[1].sampler_support = nodes[3].sampler_support = None
    with pytest.raises(ValueError, match="needs top-k logprobs for every token"):
        VerifiersRolloutWorker.trace_to_rollout_turns(
            trace=trace,
            generation_metadata=VerifiersGenerationMetadata(
                min_policy_version=1, max_policy_version=1, metrics=[]
            ),
            group_id=0,
            rollout_id=0,
            num_topk_logprobs=2,
        )


@pytest.mark.parametrize(
    "mask, logprobs",
    [
        # 3 sampled tokens, 2 logprobs: `branch.logprobs` would pad a 0.0 and hide it.
        pytest.param([True, True, True], [-0.1, -0.2], id="missing_logprob"),
        pytest.param([True, True], [-0.1, -0.2], id="mask_shorter_than_tokens"),
    ],
)
def test_trace_to_rollout_turns_refuses_a_node_whose_logprobs_dont_match_its_tokens(
    mask: list[bool], logprobs: list[float]
) -> None:
    from verifiers.v1.trace import Branch

    node = _message_node("assistant", [3, 4, 5], logprobs, mask)
    trace = SimpleNamespace(
        id="trace-1", nodes=[node], branches=[Branch(index=0, nodes=[node])]
    )
    with pytest.raises(ValueError, match="trace-1 branch 0 node 0: 3 tokens"):
        VerifiersRolloutWorker.trace_to_rollout_turns(
            trace=trace,
            generation_metadata=VerifiersGenerationMetadata(
                min_policy_version=1, max_policy_version=1, metrics=[]
            ),
            group_id=0,
            rollout_id=0,
            num_topk_logprobs=0,
        )


def test_verifiers_trace_attaches_env_replies_to_the_preceding_turn() -> None:
    from verifiers.v1.types import (
        AssistantMessage as VerifiersAssistantMessage,
        UserMessage as VerifiersUserMessage,
    )

    def node(content: str, sampled: bool) -> SimpleNamespace:
        message = (
            VerifiersAssistantMessage(content=content)
            if sampled
            else VerifiersUserMessage(content=content)
        )
        return SimpleNamespace(
            token_ids=[0],
            mask=[sampled],
            logprobs=[0.0] if sampled else [],
            sampled=sampled,
            message=message,
        )

    # Two branches share the prompt and the first command, then diverge.
    task, first, out, second, other_out, other = (
        node("task", False),
        node("ls", True),
        node("a.txt", False),
        node("cat a.txt", True),
        node("No such file", False),
        node("pwd", True),
    )
    trace = SimpleNamespace(
        nodes=[task, first, out, second, other_out, other],
        branches=[
            SimpleNamespace(
                nodes=branch_nodes,
                token_ids=np.zeros(len(branch_nodes), dtype=np.int64),
                logprobs=np.zeros(len(branch_nodes)),
                trainable=True,
            )
            for branch_nodes in (
                [task, first, out, second],
                [task, first, other_out, other],
            )
        ],
    )
    turns = VerifiersRolloutWorker.trace_to_rollout_turns(
        trace=trace,
        generation_metadata=VerifiersGenerationMetadata(
            min_policy_version=0, max_policy_version=0, metrics=[]
        ),
        group_id=0,
        rollout_id=0,
        num_topk_logprobs=0,
    )

    assert [turn.completion_message["content"] for turn in turns] == [
        "ls",
        "cat a.txt",
        "pwd",
    ]
    assert [turn.env_messages for turn in turns] == [
        [
            {"role": "user", "content": "a.txt"},
            {"role": "user", "content": "No such file"},
        ],
        [],
        [],
    ]


def test_verifiers_rollout_logs_keep_the_failure_reason(caplog) -> None:
    from verifiers.v1.trace import Error

    def span(seconds: float) -> SimpleNamespace:
        return SimpleNamespace(duration=seconds)

    trace = SimpleNamespace(
        id="trace-1",
        task=SimpleNamespace(key="task-1"),
        stop_condition="error",
        dropped=None,
        errors=[
            Error(
                type="HarnessError",
                message="agent timeout",
                traceback="Traceback\n  ...\nTimeoutError",
            )
        ],
        timing=SimpleNamespace(
            setup=span(5.0),
            agent=SimpleNamespace(
                duration=7200.0, model=span(6900.0), harness=span(300.0)
            ),
            scoring=span(0.0),
        ),
        calls=[
            SimpleNamespace(time=span(1801.0), error=None),
            SimpleNamespace(
                time=span(2.0), error=Error(type="APIError", message="502")
            ),
        ],
    )
    logs = verifiers_rollout_logs(SimpleNamespace(errors=[]), trace)

    assert logs["errors"] == [
        {
            "type": "HarnessError",
            "message": "agent timeout",
            "status_code": None,
            "traceback": "Traceback\n  ...\nTimeoutError",
            "attempt": 0,
            "stage": None,
        }
    ]
    assert (logs["agent_sec"], logs["model_sec"], logs["harness_sec"]) == (
        7200.0,
        6900.0,
        300.0,
    )
    assert logs["model_calls"] == 2
    assert logs["failed_model_calls"] == 1
    assert logs["slowest_model_call_sec"] == 1801.0

    with caplog.at_level(logging.WARNING):
        for rollout_id, status, rollout_logs in [
            (1, RolloutStatus.ERROR, logs),
            (2, RolloutStatus.FIRST_PROMPT_TOO_LONG, {**logs, "errors": []}),
            (3, RolloutStatus.COMPLETED, logs),  # didn't fail: no log
        ]:
            log_failed_rollout(
                Rollout(
                    group_id=3, rollout_id=rollout_id, status=status, logs=rollout_logs
                )
            )
    assert (
        "rollout group=3/rollout=1 failed: ERROR | HarnessError: agent timeout | "
        "Traceback |   ... | TimeoutError | verifiers_trace_id=" in caplog.text
    )
    assert (
        "rollout group=3/rollout=2 failed: FIRST_PROMPT_TOO_LONG | verifiers_trace_id="
        in caplog.text
    )
    assert "rollout=3" not in caplog.text


# Over aiohttp's default 1 MiB request limit even as compact JSON: 7 bytes per 6-digit id.
_LONG_PROMPT = [151644] * 160_000


def test_generation_server_forwards_token_request() -> None:
    """Two calls of one session; the second prompt is over 1 MiB of JSON."""
    # Private to renderers (its version is pinned): the decoder Verifiers' train client uses.
    from renderers.client import _parse_completion_logprobs

    async def run_test() -> None:
        received = []

        async def generate_fn(
            prompt,
            *,
            request_id,
            group_id,
            routing_session_id=None,
            sampling_config=None,
        ):
            received.append(
                {
                    "prompt_token_ids": prompt.token_ids,
                    "request_id": request_id,
                    "group_id": group_id,
                    "routing_session_id": routing_session_id,
                    "sampling_config": sampling_config,
                }
            )
            request_index = int(request_id.rsplit("=", 1)[1])
            return Completion(
                min_policy_version=7 - request_index,
                max_policy_version=8 + request_index,
                request_id=request_id,
                token_ids=[31, 32],
                token_logprobs=[-0.1, -0.2],
                finish_reason="stop",
                metrics=[
                    m.Metric("generator/queue_time_ms", m.Mean(float(request_index))),
                    m.Metric("generator/queue_time_ms", m.Max(float(request_index))),
                ],
            )

        server = GenerationServer.Config(max_rollout_tokens=262144).build()
        server.set_generate_fn(generate_fn)
        server.start_session(
            session_id="group=1/rollout=2", group_id=1, sampling=_RUN_SAMPLING
        )
        await server.start()
        try:
            async with ClientSession() as session:
                response = await session.get(f"{server.base_url}/models")
                assert response.status == 200
                assert await response.json() == {
                    "object": "list",
                    "data": [
                        {
                            "id": "torchtitan",
                            "object": "model",
                            "created": 0,
                            "owned_by": "torchtitan",
                            "max_model_len": 262144,
                        }
                    ],
                }
                for token_ids in ([10, 11], _LONG_PROMPT):
                    response = await session.post(
                        f"http://{server.host}:{server.port}/inference/v1/generate",
                        headers={"X-Session-ID": "group=1/rollout=2"},
                        json={
                            "token_ids": token_ids,
                            "sampling_params": {
                                "temperature": 1.0,
                                "top_p": 1.0,
                                "max_tokens": 2,
                                "seed": 4,
                                "logprobs": 1,
                                "stop_token_ids": [99],
                            },
                        },
                    )
                    assert response.status == 200
                    payload = await response.json()
            generation_metadata = await server.end_session(
                session_id="group=1/rollout=2"
            )
        finally:
            await server.close()

        assert [request["request_id"] for request in received] == [
            "group=1/rollout=2/request=0",
            "group=1/rollout=2/request=1",
        ]
        assert [len(request["prompt_token_ids"]) for request in received] == [
            2,
            len(_LONG_PROMPT),
        ]
        assert all(request["group_id"] == 1 for request in received)
        assert all(
            request["routing_session_id"] == "group=1/rollout=2" for request in received
        )
        assert all(request["sampling_config"].seed == 4 for request in received)
        (choice,) = payload["choices"]
        # renderers' own parser reads the packed float32 logprobs back.
        assert _parse_completion_logprobs(choice, [31, 32]).tolist() == (
            np.asarray([-0.1, -0.2], dtype=np.float32).tolist()
        )
        assert payload["request_id"] == "group=1/rollout=2/request=1"
        assert (choice["token_ids"], choice["finish_reason"]) == ([31, 32], "stop")
        assert generation_metadata is not None
        assert generation_metadata.min_policy_version == 6
        assert generation_metadata.max_policy_version == 9
        # Both generations folded into one Mean and one Max
        assert len(generation_metadata.metrics) == 2
        assert m.MetricsProcessor._aggregate_metrics(generation_metadata.metrics) == {
            "generator/queue_time_ms/mean": 0.5,
            "generator/queue_time_ms/max": 1.0,
        }

    asyncio.run(run_test())


def test_generation_server_answers_a_top_k_head_request_in_renderers_compact_format() -> None:
    """With score centering (k = 2), Verifiers' train client asks for k + 2 top logprobs in
    `renderers`' compact format and picks each token's head from them."""
    # Private to renderers (its version is pinned): the decoder Verifiers' train client uses.
    from renderers.client import _parse_compact_logprobs

    async def run_test() -> tuple[dict, RequestSampling]:
        received = []

        async def generate_fn(prompt, *, request_id, group_id, **kwargs):
            received.append(kwargs["sampling_config"])
            return Completion(
                min_policy_version=1,
                max_policy_version=1,
                request_id=request_id,
                token_ids=[31, 99],
                token_logprobs=[-0.5, -5.0],
                finish_reason="stop",
                metrics=[],
                # The engine's top-4 per token: token 0's sample is among them, token 1's isn't.
                topk_token_ids=np.int32([[31, 5, 6, 7], [32, 8, 9, 10]]),
                topk_logprobs=np.float32(
                    [[-0.5, -2.0, -3.0, -3.5], [-0.7, -2.0, -2.0, -4.0]]
                ),
            )

        server = GenerationServer.Config(max_rollout_tokens=1024).build()
        server.set_generate_fn(generate_fn)
        server.start_session(
            session_id="group=1/rollout=2", group_id=1, sampling=_RUN_SAMPLING
        )
        await server.start()
        try:
            async with ClientSession() as session:
                response = await session.post(
                    f"http://{server.host}:{server.port}/inference/v1/generate",
                    headers={"X-Session-ID": "group=1/rollout=2"},
                    json={
                        "token_ids": [10, 11],
                        "sampling_params": {
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "max_tokens": 2,
                            "stop_token_ids": [99],
                            "logprobs": 4,
                            "extra_args": {"prl_compact_logprobs": True},
                        },
                    },
                )
                assert response.status == 200
                (choice,) = (await response.json())["choices"]
        finally:
            await server.close()
        (sampling_config,) = received
        return choice, sampling_config

    choice, sampling_config = asyncio.run(run_test())
    assert sampling_config.num_topk_logprobs == 4
    sampled, head_ids, head_logprobs = _parse_compact_logprobs(choice, [31, 99], 2)
    assert sampled.tolist() == np.float32([-0.5, -5.0]).tolist()
    # Token 1's head comes from its top-4, not its sample; their 2nd and 3rd tie at -2.0, so
    # the head keeps only the first.
    assert head_ids == [[31, 5], [32]]
    assert head_logprobs == [
        np.float32([-0.5, -2.0]).tolist(),
        np.float32([-0.7]).tolist(),
    ]


def test_generation_server_sends_kept_sets_with_top_k_sampling() -> None:
    """With top-k/top-p sampling the engine's top-k rows are kept sets padded with -inf; the
    reply carries them as `renderers`' sampling mask, with each kept token's logprob."""
    # Private to renderers (its version is pinned): the decoder Verifiers' train client uses.
    from renderers.client import _parse_replayed_support

    async def run_test() -> tuple[dict, RequestSampling]:
        received = []

        async def generate_fn(prompt, *, request_id, group_id, **kwargs):
            received.append(kwargs["sampling_config"])
            return Completion(
                min_policy_version=1,
                max_policy_version=1,
                request_id=request_id,
                token_ids=[31, 32],
                token_logprobs=np.log(np.float32([0.8, 1.0])).tolist(),
                finish_reason="stop",
                metrics=[],
                # top_k = 2, 2 + 2 rows: kept sets {31, 5} and {32}, renormalized over them.
                topk_token_ids=np.int32([[31, 5, 0, 0], [32, 0, 0, 0]]),
                topk_logprobs=np.log(
                    np.float32([[0.8, 0.2, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
                ),
            )

        server = GenerationServer.Config(max_rollout_tokens=1024).build()
        server.set_generate_fn(generate_fn)
        server.start_session(
            session_id="group=1/rollout=2",
            group_id=1,
            sampling=SamplingConfig(temperature=1.0, top_k=2, top_p=0.9),
        )
        await server.start()
        try:
            async with ClientSession() as session:
                response = await session.post(
                    f"http://{server.host}:{server.port}/inference/v1/generate",
                    headers={"X-Session-ID": "group=1/rollout=2"},
                    json={
                        "token_ids": [10, 11],
                        "sampling_params": {
                            **_SAMPLING_PARAMS,
                            "top_p": 0.9,
                            "top_k": 2,
                            "logprobs": 4,
                            "extra_args": {"prl_compact_logprobs": True},
                        },
                    },
                )
                assert response.status == 200
                (choice,) = (await response.json())["choices"]
        finally:
            await server.close()
        (sampling_config,) = received
        return choice, sampling_config

    with np.errstate(divide="ignore"):
        choice, sampling_config = asyncio.run(run_test())
    assert (sampling_config.top_k, sampling_config.top_p) == (2, 0.9)
    sampled_logprobs, support = _parse_replayed_support(choice, [31, 32])
    assert sampled_logprobs.tolist() == np.log(np.float32([0.8, 1.0])).tolist()
    # Token 0's kept set is {31, 5}, token 1's is {32}.
    assert (support["ids"].tolist(), support["counts"].tolist()) == (
        [31, 5, 32],
        [2, 1],
    )
    assert support["logprobs"].tolist() == np.log(np.float32([0.8, 0.2, 1.0])).tolist()
    assert support["replayed"]


def test_generation_server_rejects_aborted_generation() -> None:
    async def run_test() -> None:
        async def generate_fn(
            prompt,
            *,
            request_id,
            group_id,
            routing_session_id=None,
            sampling_config=None,
        ):
            return Completion(
                min_policy_version=7,
                max_policy_version=7,
                request_id=request_id,
                token_ids=[],
                token_logprobs=[],
                finish_reason="abort",
            )

        server = GenerationServer.Config(max_rollout_tokens=40960).build()
        server.set_generate_fn(generate_fn)
        server.start_session(
            session_id="group=1/rollout=2", group_id=1, sampling=_RUN_SAMPLING
        )
        await server.start()
        try:
            async with ClientSession() as session:
                response = await session.post(
                    f"http://{server.host}:{server.port}/inference/v1/generate",
                    headers={"X-Session-ID": "group=1/rollout=2"},
                    json={
                        "token_ids": [10, 11],
                        "sampling_params": {
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "max_tokens": 2,
                            "stop_token_ids": [99],
                        },
                    },
                )
                assert response.status == 502
                payload = await response.json()
            generation_metadata = await server.end_session(
                session_id="group=1/rollout=2"
            )
        finally:
            await server.close()

        assert payload == {
            "error": "generation finished without a usable completion: abort"
        }
        assert generation_metadata is None

    asyncio.run(run_test())


# The run sampling the rollouter opens each session with: no top-k, top_p 1.
_RUN_SAMPLING = SamplingConfig(temperature=1.0)

_SAMPLING_PARAMS = {
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 2,
    "stop_token_ids": [99],
}


def test_generation_server_refuses_a_session_with_no_group() -> None:
    """422 for a session `start_session` never opened, and for one `end_session` closed."""

    async def run_test() -> list[int]:
        async def generate_fn(*args, **kwargs):
            raise AssertionError("generate_fn must not run for an unknown session")

        server = GenerationServer.Config(max_rollout_tokens=40960).build()
        server.set_generate_fn(generate_fn)
        server.start_session(session_id="ended", group_id=1, sampling=_RUN_SAMPLING)
        await server.end_session(session_id="ended")
        await server.start()
        statuses = []
        try:
            async with ClientSession() as session:
                for session_id in ("never-started", "ended"):
                    response = await session.post(
                        f"http://{server.host}:{server.port}/inference/v1/generate",
                        headers={"X-Session-ID": session_id},
                        json={
                            "token_ids": [10, 11],
                            "sampling_params": _SAMPLING_PARAMS,
                        },
                    )
                    statuses.append(response.status)
                    assert "has no rollout group" in (await response.json())["error"]
        finally:
            await server.close()
        return statuses

    assert asyncio.run(run_test()) == [422, 422]


@pytest.mark.parametrize(
    "stop_session, expected_request_counts",
    [("end", {}), ("restart", {"s1": 2})],
    ids=["end", "restart"],
)
def test_a_call_that_ends_after_its_session_stopped_leaves_no_metadata(
    stop_session: str, expected_request_counts: dict[str, int]
) -> None:
    """One call finishes, then Verifiers gives up on a second while it still generates. The worker
    ends the session, or a retried agent restarts it: both calls' policy versions and metrics are
    dropped. A restart keeps the request count, so request ids stay unique."""

    async def run_test() -> tuple[dict, dict]:
        generating = asyncio.Event()
        finish = asyncio.Event()
        num_calls = 0

        async def generate_fn(prompt, *, request_id, group_id, **kwargs):
            nonlocal num_calls
            num_calls += 1
            # The second call generates until the session has stopped.
            if num_calls == 2:
                generating.set()
                await finish.wait()
            return Completion(
                min_policy_version=0,
                max_policy_version=0,
                request_id=request_id,
                token_ids=[31],
                token_logprobs=[-0.1],
                finish_reason="stop",
            )

        server = GenerationServer.Config(max_rollout_tokens=40960).build()
        server.set_generate_fn(generate_fn)
        server.start_session(session_id="s1", group_id=7, sampling=_RUN_SAMPLING)
        await server.start()
        try:
            async with ClientSession() as session:

                def post():
                    return session.post(
                        f"http://{server.host}:{server.port}/inference/v1/generate",
                        headers={"X-Session-ID": "s1"},
                        json={
                            "token_ids": [10, 11],
                            "sampling_params": _SAMPLING_PARAMS,
                        },
                    )

                first_response = await post()
                assert first_response.status == 200
                assert "s1" in server.generation_metadata

                late_call = asyncio.create_task(post())
                await generating.wait()
                if stop_session == "end":
                    ending = asyncio.create_task(server.end_session(session_id="s1"))
                    await asyncio.sleep(0)
                    # The routing session stays held until the late call returns.
                    assert not ending.done()
                else:
                    server.start_session(
                        session_id="s1", group_id=7, sampling=_RUN_SAMPLING
                    )
                finish.set()
                await late_call
                if stop_session == "end":
                    await ending
            # Read before `close`, which clears both.
            return dict(server.generation_metadata), dict(server.request_counts)
        finally:
            await server.close()

    assert asyncio.run(run_test()) == ({}, expected_request_counts)


def test_close_cancels_a_call_that_end_session_waits_for() -> None:
    """Verifiers gave up on a call that still generates, and `end_session` waits for it. `close`
    cancels the call, so `end_session` returns."""

    async def run_test() -> None:
        generating = asyncio.Event()

        async def generate_fn(prompt, *, request_id, group_id, **kwargs):
            generating.set()
            await asyncio.Event().wait()

        server = GenerationServer.Config(max_rollout_tokens=40960).build()
        server.set_generate_fn(generate_fn)
        server.start_session(session_id="s1", group_id=7, sampling=_RUN_SAMPLING)
        await server.start()
        async with ClientSession() as session:
            late_call = asyncio.create_task(
                session.post(
                    f"http://{server.host}:{server.port}/inference/v1/generate",
                    headers={"X-Session-ID": "s1"},
                    json={"token_ids": [10, 11], "sampling_params": _SAMPLING_PARAMS},
                )
            )
            await generating.wait()
            ending = asyncio.create_task(server.end_session(session_id="s1"))
            await asyncio.sleep(0)
            assert not ending.done()

            await asyncio.wait_for(server.close(), timeout=5)
            await asyncio.wait_for(ending, timeout=5)
            await asyncio.gather(late_call, return_exceptions=True)

    asyncio.run(run_test())


def test_concurrent_verifiers_groups_keep_their_session_groups() -> None:
    """Two groups' sessions call one server at once; each call reaches `generate_fn` with its own
    session's group."""

    async def run_test() -> list[tuple[str, int]]:
        all_four_called = asyncio.Event()
        received = []

        async def generate_fn(prompt, *, request_id, group_id, **kwargs):
            received.append((kwargs["routing_session_id"], group_id))
            if len(received) == 4:
                all_four_called.set()
            # Hold every call open until all four arrived, so they interleave.
            await asyncio.wait_for(all_four_called.wait(), timeout=5)
            return Completion(
                min_policy_version=0,
                max_policy_version=0,
                request_id=request_id,
                token_ids=[31],
                token_logprobs=[-0.1],
                finish_reason="stop",
            )

        server = GenerationServer.Config(max_rollout_tokens=40960).build()
        server.set_generate_fn(generate_fn)
        sessions = {"7-a": 7, "7-b": 7, "8-a": 8, "8-b": 8}
        for session_id, group_id in sessions.items():
            server.start_session(
                session_id=session_id, group_id=group_id, sampling=_RUN_SAMPLING
            )
        await server.start()
        try:
            async with ClientSession() as session:

                async def post(session_id: str) -> int:
                    response = await session.post(
                        f"http://{server.host}:{server.port}/inference/v1/generate",
                        headers={"X-Session-ID": session_id},
                        json={
                            "token_ids": [10, 11],
                            "sampling_params": _SAMPLING_PARAMS,
                        },
                    )
                    return response.status

                statuses = await asyncio.gather(
                    *(post(session_id) for session_id in sessions)
                )
        finally:
            await server.close()
        assert statuses == [200, 200, 200, 200]
        return sorted(received)

    assert asyncio.run(run_test()) == [("7-a", 7), ("7-b", 7), ("8-a", 8), ("8-b", 8)]


@pytest.mark.parametrize(
    "headers, request_kwargs",
    [
        pytest.param(
            {},
            {"json": {"token_ids": [10, 11], "sampling_params": _SAMPLING_PARAMS}},
            id="no_session_header",
        ),
        pytest.param(
            {"X-Session-ID": "group=1/rollout=2"},
            {"data": b"not json"},
            id="body_not_json",
        ),
        pytest.param(
            {"X-Session-ID": "group=1/rollout=2"},
            {"json": {"token_ids": "10 11", "sampling_params": _SAMPLING_PARAMS}},
            id="token_ids_not_a_list",
        ),
        pytest.param(
            {"X-Session-ID": "group=1/rollout=2"},
            {
                "json": {
                    "token_ids": [10, 11],
                    "sampling_params": {**_SAMPLING_PARAMS, "min_p": 0.05},
                }
            },
            id="min_p",
        ),
        pytest.param(
            {"X-Session-ID": "group=1/rollout=2"},
            {
                "json": {
                    "token_ids": [10, 11],
                    "sampling_params": {**_SAMPLING_PARAMS, "logprobs": 4},
                }
            },
            id="top_logprobs_not_in_compact_format",
        ),
        pytest.param(
            {"X-Session-ID": "group=1/rollout=2"},
            {
                "json": {
                    "token_ids": [10, 11],
                    # An env's own sampling override: the run samples without top-k.
                    "sampling_params": {**_SAMPLING_PARAMS, "top_k": 5},
                }
            },
            id="top_k_other_than_the_runs",
        ),
    ],
)
def test_generation_server_answers_422_to_a_bad_request(
    headers: dict, request_kwargs: dict
) -> None:
    """A bad request is a config or code mistake: 422. Only a prompt too long answers 400, the
    one status the Verifiers worker maps to a prompt-too-long status."""

    async def run_test() -> int:
        async def generate_fn(*args, **kwargs):
            raise AssertionError("generate_fn must not run for a bad request")

        server = GenerationServer.Config(max_rollout_tokens=40960).build()
        server.set_generate_fn(generate_fn)
        server.start_session(
            session_id="group=1/rollout=2", group_id=1, sampling=_RUN_SAMPLING
        )
        await server.start()
        try:
            async with ClientSession() as session:
                response = await session.post(
                    f"http://{server.host}:{server.port}/inference/v1/generate",
                    headers=headers,
                    **request_kwargs,
                )
                return response.status
        finally:
            await server.close()

    assert asyncio.run(run_test()) == 422


def test_generation_server_logs_each_request_at_debug_only(caplog) -> None:
    async def run_test() -> None:
        server = GenerationServer.Config(max_rollout_tokens=40960).build()
        await server.start()
        try:
            async with ClientSession() as session:
                response = await session.get(
                    f"http://{server.host}:{server.port}/healthz"
                )
                assert response.status == 200
        finally:
            await server.close()

    # One DEBUG record: no INFO line, and still logged. Set the level explicitly: imports can
    # change the root level.
    with caplog.at_level(logging.DEBUG, logger="aiohttp.access"):
        asyncio.run(run_test())
    access_records = [r for r in caplog.records if r.name == "aiohttp.access"]
    assert [r.levelno for r in access_records] == [logging.DEBUG]
    assert access_records[0].getMessage().startswith("GET /healthz 200 ")


def test_generation_server_rejects_prompt_without_room_for_output() -> None:
    async def run_test() -> None:
        prompt_lengths = []

        async def generate_fn(prompt, **kwargs):
            prompt_lengths.append(len(prompt.token_ids))
            raise RuntimeError("generator reached")

        server = GenerationServer.Config(max_rollout_tokens=8).build()
        server.set_generate_fn(generate_fn)
        server.start_session(
            session_id="group=1/rollout=2", group_id=1, sampling=_RUN_SAMPLING
        )
        await server.start()
        try:
            async with ClientSession() as session:
                statuses, errors = [], []
                for num_tokens in (7, 8, 9):
                    response = await session.post(
                        f"http://{server.host}:{server.port}/inference/v1/generate",
                        headers={"X-Session-ID": "group=1/rollout=2"},
                        json={
                            "token_ids": [1] * num_tokens,
                            "sampling_params": {
                                "temperature": 1.0,
                                "top_p": 1.0,
                                "max_tokens": 2,
                                "stop_token_ids": [99],
                            },
                        },
                    )
                    statuses.append(response.status)
                    errors.append((await response.json())["error"])
        finally:
            await server.close()

        assert prompt_lengths == [7]
        assert statuses == [500, 400, 400]
        # vLLM's own wording, which Verifiers matches as a context overflow.
        assert "maximum context length" in errors[1]

    asyncio.run(run_test())


@pytest.mark.parametrize(
    "token_ids, accepted",
    [
        ([], True),
        ([0, 151643], True),
        ([1, True], False),
        ([1, 2.0], False),
        ([[1]], False),
        ([1, None], False),
        ((1, 2), False),
    ],
)
def test_validate_token_ids(token_ids, accepted) -> None:
    if accepted:
        assert _validate_token_ids(token_ids, field_name="token_ids") == token_ids
        return
    with pytest.raises(
        ValueError, match="token_ids must be a list of integer token IDs"
    ):
        _validate_token_ids(token_ids, field_name="token_ids")


class _FakeTask:
    """A task that keeps the sample's data as is."""

    def __init__(self, *, data, config) -> None:
        self.data = data

    @staticmethod
    def data_type():
        return SimpleNamespace(model_validate=lambda data: data)


def _worker_with_env(*, run_slot, generation_server=None) -> VerifiersRolloutWorker:
    """A worker whose Verifiers env runs each episode with `run_slot`."""
    worker = object.__new__(VerifiersRolloutWorker)
    worker._verifiers_env = SimpleNamespace(
        taskset=SimpleNamespace(task_type=lambda: _FakeTask),
        config=SimpleNamespace(taskset=SimpleNamespace(task=None)),
        slots=lambda task, n: [SimpleNamespace(task=task) for _ in range(n)],
        run_slot=run_slot,
    )
    worker._generation_server = generation_server or SimpleNamespace(
        model_id="model",
        start_session=lambda *, session_id, group_id, sampling: None,
        end_session=AsyncMock(
            return_value=VerifiersGenerationMetadata(
                min_policy_version=0, max_policy_version=0, metrics=[]
            )
        ),
    )
    worker._train_client_config = object()
    worker._running_rollouts = set()
    worker._session_releases = set()
    return worker


def _trace(*, trace_id="trace", trainable=True, calls=(), **fields) -> SimpleNamespace:
    """A Verifiers trace that finished cleanly, with no turns; `fields` override its own."""
    span = SimpleNamespace(duration=0.0)
    trace = SimpleNamespace(
        id=trace_id,
        task=SimpleNamespace(key="task"),
        agent=SimpleNamespace(trainable=trainable),
        ok=True,
        is_truncated=False,
        is_format_violation=False,
        is_timeout=False,
        stop_condition="agent_completed",
        reward=0.0,
        rewards={},
        info={},
        metrics={},
        errors=[],
        last_error=None,
        dropped=None,
        timing=SimpleNamespace(
            setup=span,
            agent=SimpleNamespace(duration=0.0, model=span, harness=span),
            scoring=span,
        ),
        calls=list(calls),
        nodes=[],
        branches=[],
        num_turns=0,
    )
    for name, value in fields.items():
        setattr(trace, name, value)
    return trace


def _episode(*traces) -> SimpleNamespace:
    return SimpleNamespace(ok=True, is_timeout=False, errors=[], traces=list(traces))


def _message_node(
    role: str,
    token_ids: list[int],
    logprobs: list[float] | None = None,
    mask: list[bool] | None = None,
    top_logprobs: tuple[list[list[int]], list[list[float]]] | None = None,
):
    """A real Verifiers node. With `logprobs` it is sampled, and all its tokens train unless `mask`
    says otherwise. `top_logprobs` is each sampled token's top-k head: (ids, logprobs) rows."""
    from verifiers.v1.graph import MessageNode
    from verifiers.v1.types import SamplerSupport

    sampled = logprobs is not None
    sampler_support = None
    if top_logprobs is not None:
        id_rows, logprob_rows = top_logprobs
        # The renderer client's `sampler_support`: each token's row, flattened.
        sampler_support = SamplerSupport.from_response(
            {
                "ids": [token_id for row in id_rows for token_id in row],
                "logprobs": [logprob for row in logprob_rows for logprob in row],
                "counts": [len(row) for row in id_rows],
                "replayed": False,
            }
        )
    return MessageNode(
        message={"role": role, "content": role},
        token_ids=np.array(token_ids, np.int32),
        mask=np.array([sampled] * len(token_ids) if mask is None else mask),
        sampled=sampled,
        **({"logprobs": np.array(logprobs, np.float32)} if sampled else {}),
        sampler_support=sampler_support,
    )


def _run_slot_minting(*traces):
    """A `run_slot` that mints each trace, as Verifiers does, then returns them as the episode."""

    async def run_slot(*, slot, ctx, on_trace):
        for trace in traces:
            on_trace(trace)
        return _episode(*traces)

    return run_slot


def _run_single_rollout(worker, *, release_session_fn=None) -> Rollout:
    return asyncio.run(
        worker._run_single_rollout(
            release_session_fn=release_session_fn or AsyncMock(),
            slot=object(),
            sampling=RequestSampling(stop_token_ids=[], num_topk_logprobs=0, seed=None),
            group_id=1,
            rollout_id=2,
        )
    )


_OVERFLOW_CALL = SimpleNamespace(
    time=SimpleNamespace(duration=0.0),
    error=SimpleNamespace(
        message="Prompt length (9) exceeds maximum context length (8).", status_code=400
    ),
)
_SANDBOX_ERROR = VerifiersError(type="SandboxError", message="no capacity")
_HARNESS_ERROR = VerifiersError(type="HarnessError", message="exited with no output")


def _one_turn_fields(*, trainable: bool = True) -> dict:
    """Trace fields for one policy turn: prompt token 10, sampled token 11 (trainable unless
    `trainable=False`)."""
    from verifiers.v1.graph import MessageNode
    from verifiers.v1.trace import Branch

    node = MessageNode(
        message={"role": "assistant", "content": "ls"},
        token_ids=np.array([10, 11], np.int32),
        mask=np.array([False, trainable]),
        sampled=True,
        # One logprob per trainable token.
        logprobs=np.array([-0.1] if trainable else [], np.float32),
    )
    return {
        "nodes": [node],
        "branches": [Branch(index=0, nodes=[node])],
        "num_turns": 1,
    }


@pytest.mark.parametrize(
    "trace_fields, expected_status, expected_log",
    [
        # The first model call overflows the context, and the harness ends the trace cleanly.
        pytest.param(
            {"calls": [_OVERFLOW_CALL]},
            RolloutStatus.FIRST_PROMPT_TOO_LONG,
            "rollout group=1/rollout=2 failed: FIRST_PROMPT_TOO_LONG | verifiers_trace_id=trace task=huge-task",
            id="first_prompt_too_long",
        ),
        # The sandbox never started.
        pytest.param(
            {"ok": False, "errors": [_SANDBOX_ERROR], "last_error": _SANDBOX_ERROR},
            RolloutStatus.ERROR_INFRA,
            "failed: ERROR_INFRA | SandboxError: no capacity",
            id="sandbox_error",
        ),
        # The harness failed to launch: the policy never answered, so it can't be its failure.
        pytest.param(
            {"ok": False, "errors": [_HARNESS_ERROR], "last_error": _HARNESS_ERROR},
            RolloutStatus.ERROR_INFRA,
            "failed: ERROR_INFRA | HarnessError: exited with no output",
            id="harness_error",
        ),
        # The same HarnessError after one turn: ERROR, and it trains.
        pytest.param(
            {
                "ok": False,
                "errors": [_HARNESS_ERROR],
                "last_error": _HARNESS_ERROR,
                **_one_turn_fields(),
            },
            RolloutStatus.ERROR,
            "failed: ERROR | HarnessError: exited with no output",
            id="harness_error_after_a_turn",
        ),
        # The policy answered, but none of its tokens is trainable, so the rollout has no turn.
        pytest.param(
            _one_turn_fields(trainable=False),
            RolloutStatus.ERROR_INFRA,
            "failed: ERROR_INFRA | no_trainable_token: trace: no model call has a trainable token",
            id="no_trainable_token",
        ),
    ],
)
def test_a_rollout_with_no_turn_never_trains_and_each_failure_is_logged(
    trace_fields: dict, expected_status: RolloutStatus, expected_log: str, caplog
) -> None:
    trace = _trace(task=SimpleNamespace(key="huge-task"), **trace_fields)
    worker = _worker_with_env(run_slot=_run_slot_minting(trace))

    with caplog.at_level(logging.WARNING):
        rollout = _run_single_rollout(worker)

    assert rollout.status is expected_status
    # In these cases, a rollout keeps a turn if and only if it trains.
    assert (len(rollout.turns) > 0) == expected_status.is_trainable()
    assert expected_log in caplog.text


def test_a_rollout_whose_verifiers_episode_raises_is_error_infra_and_logged(
    caplog,
) -> None:
    worker = _worker_with_env(
        run_slot=AsyncMock(side_effect=ConnectionError("sandbox API unreachable"))
    )

    with caplog.at_level(logging.WARNING):
        rollout = _run_single_rollout(worker)

    assert rollout.status is RolloutStatus.ERROR_INFRA
    assert [error["type"] for error in rollout.logs["errors"]] == ["ConnectionError"]
    assert (
        "rollout group=1/rollout=2 failed: ERROR_INFRA | ConnectionError: sandbox API unreachable"
        in caplog.text
    )


def _error(error_type: str, status_code: int | None = None) -> VerifiersError:
    return VerifiersError(type=error_type, message="", status_code=status_code)


# A model call refused with 400: its prompt reached `max_rollout_tokens`.
_REFUSED_CALL = SimpleNamespace(error=_error("ProviderError", 400))


@pytest.mark.parametrize(
    "trace_fields, episode_fields, expected",
    [
        pytest.param(
            {"is_timeout": True, "stop_condition": "setup_timeout", "num_turns": 0},
            {},
            RolloutStatus.ERROR_INFRA,
            id="setup_timeout",
        ),
        pytest.param(
            {"is_timeout": True, "stop_condition": "agent_timeout"},
            {},
            RolloutStatus.ERROR_TIMEOUT,
            id="agent_timeout",
        ),
        # A stage deadline records no error and keeps ok=True.
        pytest.param(
            {"is_timeout": True, "stop_condition": "scoring_timeout"},
            {},
            RolloutStatus.ERROR_TIMEOUT,
            id="scoring_timeout",
        ),
        # The episode's own deadline flags the episode and leaves it not ok.
        pytest.param(
            {},
            {"ok": False, "is_timeout": True},
            RolloutStatus.ERROR_TIMEOUT,
            id="episode_timeout",
        ),
        pytest.param(
            {"ok": False, "last_error": _error("HarnessError")},
            {"ok": False},
            RolloutStatus.ERROR,
            id="harness_error",
        ),
        pytest.param(
            {"ok": False, "last_error": _error("TaskError")},
            {"ok": False},
            RolloutStatus.ERROR,
            id="task_error",
        ),
        # The first call refused: the policy never answered, whatever failed later.
        pytest.param(
            {
                "calls": [_REFUSED_CALL],
                "num_turns": 0,
                "ok": False,
                "last_error": _error("ProviderError", 400),
            },
            {"ok": False},
            RolloutStatus.FIRST_PROMPT_TOO_LONG,
            id="first_prompt_too_long",
        ),
        pytest.param(
            {
                "calls": [_REFUSED_CALL],
                "num_turns": 0,
                "is_timeout": True,
                "stop_condition": "agent_timeout",
            },
            {},
            RolloutStatus.FIRST_PROMPT_TOO_LONG,
            id="first_prompt_too_long_then_deadline",
        ),
        # A later call refused, and the trace ended on it: the harness died on it, or stopped cleanly.
        pytest.param(
            {
                "calls": [_REFUSED_CALL],
                "ok": False,
                "last_error": _error("ProviderError", 400),
            },
            {"ok": False},
            RolloutStatus.TRUNCATED_PROMPT_TOO_LONG,
            id="later_prompt_too_long",
        ),
        pytest.param(
            {"calls": [_REFUSED_CALL]},
            {},
            RolloutStatus.TRUNCATED_PROMPT_TOO_LONG,
            id="later_prompt_too_long_clean_exit",
        ),
        # A later call refused, then something else ended the trace: that decides.
        pytest.param(
            {
                "calls": [_REFUSED_CALL],
                "is_timeout": True,
                "stop_condition": "agent_timeout",
            },
            {},
            RolloutStatus.ERROR_TIMEOUT,
            id="refused_then_deadline",
        ),
        pytest.param(
            {"calls": [_REFUSED_CALL]},
            {"ok": False},
            RolloutStatus.ERROR_INFRA,
            id="refused_then_episode_failed",
        ),
        pytest.param(
            {"ok": False, "last_error": _error("ProviderError", 422)},
            {"ok": False},
            RolloutStatus.ERROR_INFRA,
            id="malformed_request",
        ),
        pytest.param(
            {"ok": False, "last_error": _error("ProviderError", 502)},
            {"ok": False},
            RolloutStatus.ERROR_INFRA,
            id="bad_completion",
        ),
        pytest.param(
            {"ok": False, "last_error": _error("SandboxError")},
            {"ok": False},
            RolloutStatus.ERROR_INFRA,
            id="sandbox_error",
        ),
        # Another agent's trace, or an env hook, failed; the policy's trace finished.
        pytest.param({}, {"ok": False}, RolloutStatus.ERROR_INFRA, id="episode_failed"),
        pytest.param(
            {"is_truncated": True, "stop_condition": "max_turns"},
            {},
            RolloutStatus.TRUNCATED_MAX_TURNS,
            id="max_turns",
        ),
        pytest.param(
            {
                "is_truncated": True,
                "calls": [SimpleNamespace(error=None, finish_reason="length")],
            },
            {},
            RolloutStatus.TRUNCATED_LENGTH,
            id="length",
        ),
        # Verifiers' token limits: per rollout, or per response (max_turn_tokens).
        *(
            pytest.param(
                {"is_truncated": True, "stop_condition": budget},
                {},
                RolloutStatus.TRUNCATED_LENGTH,
                id=budget,
            )
            for budget in (
                "max_input_tokens",
                "max_output_tokens",
                "max_total_tokens",
                "max_turn_tokens",
            )
        ),
        # A truncation this mapping doesn't know doesn't train.
        pytest.param(
            {"is_truncated": True, "stop_condition": "compaction_failed"},
            {},
            RolloutStatus.ERROR_UNKNOWN,
            id="unmapped_truncation",
        ),
        # Every compaction summary was unusable. Verifiers keeps ok=True and doesn't grade it.
        pytest.param(
            {"is_format_violation": True, "stop_condition": "format_violation"},
            {},
            RolloutStatus.ERROR_PARSE,
            id="format_violation",
        ),
        # A retried attempt's error stays in the history; the final attempt finished.
        pytest.param(
            {"last_error": _error("SandboxError")},
            {},
            RolloutStatus.COMPLETED,
            id="ok_after_a_retry",
        ),
        # The env's judge declined to grade it; an empty reason still means dropped.
        pytest.param(
            {"dropped": "the reference answer is wrong"},
            {},
            RolloutStatus.DROPPED,
            id="dropped",
        ),
        pytest.param(
            {"dropped": ""}, {}, RolloutStatus.DROPPED, id="dropped_no_reason"
        ),
    ],
)
def test_rollout_status_says_who_failed(
    trace_fields: dict, episode_fields: dict, expected: RolloutStatus
) -> None:
    trace = _trace(**{"num_turns": 1, **trace_fields})
    episode = SimpleNamespace(**{"ok": True, "is_timeout": False, **episode_fields})

    status = VerifiersRolloutWorker.rollout_status(
        verifiers_episode=episode, trace=trace
    )

    assert status is expected


@pytest.mark.parametrize(
    "fields, scoring_skip, expected_status, expected_reward",
    [
        # The agent stage timed out, but Verifiers kept ok=True and still graded the reply.
        (
            {"is_timeout": True, "stop_condition": "agent_timeout", "reward": 1.0},
            None,
            RolloutStatus.ERROR_TIMEOUT,
            None,
        ),
        (
            {"is_timeout": True, "stop_condition": "agent_timeout"},
            ("timeout", -1.0),
            RolloutStatus.ERROR_TIMEOUT,
            -1.0,
        ),
        # Verifiers skips grading a format violation even when the env fixed no reward for it.
        (
            {"is_format_violation": True, "stop_condition": "format_violation"},
            ("format_violation", None),
            RolloutStatus.ERROR_PARSE,
            None,
        ),
        # A status that never trains keeps no reward.
        (
            {"is_truncated": True, "stop_condition": "compaction_failed"},
            ("compaction_failed", -1.0),
            RolloutStatus.ERROR_UNKNOWN,
            None,
        ),
    ],
    ids=["graded", "fixed_reward", "skipped_no_reward", "untrainable"],
)
def test_errored_rollout_is_logged_and_keeps_only_a_fixed_reward(
    caplog,
    fields: dict[str, object],
    scoring_skip: tuple[str, float | None] | None,
    expected_status: RolloutStatus,
    expected_reward: float | None,
) -> None:
    """An errored rollout drops Verifiers' grade, but a trainable one keeps the reward the env's
    `scoring.skip` fixed for its stop."""
    from verifiers.v1.trace import Reward
    from verifiers.v1.types import AssistantMessage as VerifiersAssistantMessage

    node = SimpleNamespace(
        token_ids=[10, 11],
        mask=[False, True],
        logprobs=[-0.1],
        sampled=True,
        message=VerifiersAssistantMessage(content="answer"),
    )

    skip_fields = {}
    if scoring_skip is not None:
        reason, value = scoring_skip
        skip_fields["info"] = {"scoring_skipped": reason}
        if value is not None:
            # As `Trace.record_reward`: the trace's reward is the one fixed reward.
            skip_fields["rewards"] = {reason: Reward(score=value)}
            skip_fields["reward"] = value

    trace = _trace(
        num_turns=1,
        nodes=[node],
        branches=[
            SimpleNamespace(
                nodes=[node],
                token_ids=np.array([10, 11]),
                logprobs=np.array([0.0, -0.1]),
                trainable=True,
            )
        ],
        **fields,
        **skip_fields,
    )
    generation_server = SimpleNamespace(
        model_id="model",
        start_session=lambda *, session_id, group_id, sampling: None,
        end_session=AsyncMock(
            return_value=VerifiersGenerationMetadata(
                min_policy_version=0, max_policy_version=0, metrics=[]
            )
        ),
    )
    worker = _worker_with_env(
        run_slot=_run_slot_minting(trace),
        generation_server=generation_server,
    )

    with caplog.at_level(logging.WARNING):
        rollout = _run_single_rollout(worker)

    assert rollout.status is expected_status
    assert f"rollout group=1/rollout=2 failed: {expected_status.name}" in caplog.text
    assert rollout.turns[-1].env_rewards.get(VERIFIERS_REWARD_KEY) == expected_reward


@pytest.mark.parametrize("with_turn", [True, False])
def test_a_dropped_verifiers_trace_is_never_scored(with_turn: bool) -> None:
    """A dropped trace still has `ok=True` and a reward, yet must stay DROPPED and unscored."""
    from verifiers.v1.types import AssistantMessage as VerifiersAssistantMessage

    node = SimpleNamespace(
        token_ids=[10, 11],
        mask=[False, True],
        logprobs=[-0.1],
        sampled=True,
        message=VerifiersAssistantMessage(content="answer"),
    )
    branch = SimpleNamespace(
        nodes=[node],
        token_ids=np.array([10, 11], np.int32),
        logprobs=np.array([0.0, -0.1], np.float32),
        trainable=True,
    )
    trace = _trace(
        dropped="the reference answer is wrong",
        reward=1.0,
        nodes=[node] if with_turn else [],
        branches=[branch] if with_turn else [],
    )
    metadata = VerifiersGenerationMetadata(
        min_policy_version=0, max_policy_version=0, metrics=[]
    )
    worker = _worker_with_env(
        run_slot=_run_slot_minting(trace),
        generation_server=SimpleNamespace(
            model_id="model",
            start_session=lambda *, session_id, group_id, sampling: None,
            end_session=AsyncMock(return_value=metadata if with_turn else None),
        ),
    )

    rollout = _run_single_rollout(worker)

    assert rollout.status is RolloutStatus.DROPPED
    assert len(rollout.turns) == int(with_turn)
    assert all(VERIFIERS_REWARD_KEY not in turn.env_rewards for turn in rollout.turns)
    assert rollout.logs["dropped"] == "the reference answer is wrong"


def test_rollout_releases_every_session_verifiers_minted() -> None:
    """A retried episode and another agent each made their own session; all are released once. A
    retried agent run keeps its trace id: its second attempt restarts the same session."""
    retried_episode, opponent, first_attempt, policy = (
        _trace(trace_id="9f3c"),
        _trace(trace_id="opponent", trainable=False),
        _trace(trace_id="a71b"),
        _trace(trace_id="a71b"),
    )

    async def run_slot(*, slot, ctx, on_trace):
        for trace in (retried_episode, opponent, first_attempt, policy):
            on_trace(trace)
        # The final episode keeps only the last attempt's traces.
        return _episode(opponent, policy)

    events = []

    async def end_session(*, session_id):
        events.append(f"end {session_id}")

    worker = _worker_with_env(
        run_slot=run_slot,
        generation_server=SimpleNamespace(
            model_id="model",
            start_session=lambda *, session_id, group_id, sampling: events.append(
                f"start {session_id} group {group_id}"
            ),
            end_session=end_session,
        ),
    )

    async def release_session_fn(*, routing_session_id):
        events.append(f"release {routing_session_id}")

    rollout = _run_single_rollout(worker, release_session_fn=release_session_fn)

    # Each session opens on the group as Verifiers mints its trace, before any model call, and is
    # released only after `end_session` returns (it waits for the session's calls in flight).
    assert events == [
        "start 9f3c group 1",
        "start opponent group 1",
        "start a71b group 1",
        "start a71b group 1",
        "end 9f3c",
        "end opponent",
        "end a71b",
        "release 9f3c",
        "release opponent",
        "release a71b",
    ]
    assert rollout.rollout_id == 2


def test_a_rollout_cancelled_during_its_release_wait_still_releases_its_session() -> None:
    """The episode ended, and the rollout waits for its session's calls in flight before the
    release. `close` cancels the rollout during that wait; the release still runs."""
    events = []

    async def run_slot(*, slot, ctx, on_trace):
        trace = _trace(trace_id="session")
        on_trace(trace)
        events.append("episode ended")
        return _episode(trace)

    async def release_session_fn(*, routing_session_id: str) -> None:
        events.append(f"released {routing_session_id}")

    async def run() -> None:
        ending, calls_done = asyncio.Event(), asyncio.Event()

        async def end_session(*, session_id):
            ending.set()
            await calls_done.wait()

        async def close_generation_server() -> None:
            # The real `close` cancels the calls that `end_session` waits for.
            calls_done.set()

        worker = _worker_with_env(
            run_slot=run_slot,
            generation_server=SimpleNamespace(
                model_id="model",
                start_session=lambda *, session_id, group_id, sampling: None,
                end_session=end_session,
                set_generate_fn=lambda generate_fn: None,
                close=close_generation_server,
            ),
        )
        worker._serving = contextlib.AsyncExitStack()
        group = asyncio.create_task(
            worker.run_group(
                generate_fn=AsyncMock(),
                release_session_fn=release_session_fn,
                sample=VerifiersTaskSample(verifiers_task_data={"name": "task"}),
                group_id=1,
                group_size=1,
                sampling=RequestSampling(
                    stop_token_ids=[], num_topk_logprobs=0, seed=None
                ),
            )
        )
        await asyncio.wait_for(ending.wait(), timeout=5)

        await asyncio.wait_for(worker.close(), timeout=5)
        # `close` returned only after the release it left running.
        assert events == ["episode ended", "released session"]
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(group, timeout=5)

    asyncio.run(run())


def test_close_cancels_rollouts_closes_the_generation_server_then_stops_serving() -> None:
    events = []

    async def run_slot(*, slot, ctx, on_trace):
        on_trace(_trace(trace_id="session"))
        events.append("episode started")
        await asyncio.Event().wait()

    @contextlib.asynccontextmanager
    async def serving_env():
        yield
        events.append("serving stopped")

    async def release_session_fn(*, routing_session_id: str) -> None:
        events.append(f"released {routing_session_id}")

    async def close_generation_server() -> None:
        events.append("generation server stopped")

    async def run() -> None:
        worker = _worker_with_env(
            run_slot=run_slot,
            generation_server=SimpleNamespace(
                model_id="model",
                start_session=lambda *, session_id, group_id, sampling: None,
                end_session=AsyncMock(return_value=None),
                set_generate_fn=lambda generate_fn: None,
                close=close_generation_server,
            ),
        )
        worker._serving = contextlib.AsyncExitStack()
        await worker._serving.enter_async_context(serving_env())
        group = asyncio.create_task(
            worker.run_group(
                generate_fn=AsyncMock(),
                release_session_fn=release_session_fn,
                sample=VerifiersTaskSample(verifiers_task_data={"name": "task"}),
                group_id=1,
                group_size=1,
                sampling=RequestSampling(
                    stop_token_ids=[], num_topk_logprobs=0, seed=None
                ),
            )
        )
        while not events:
            await asyncio.sleep(0)
        await asyncio.wait_for(worker.close(), timeout=5)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(group, timeout=5)

    asyncio.run(run())
    assert events == [
        "episode started",
        "generation server stopped",
        "released session",
        "serving stopped",
    ]


def test_a_rollout_that_raises_fails_its_group_after_its_siblings_stop() -> None:
    """The controller frees the group once `run_group` returns; no sibling may still be generating."""
    stopped = []

    async def run_single_rollout(*, rollout_id: int, **kwargs) -> Rollout:
        if rollout_id == 0:
            await asyncio.sleep(0)  # let the sibling start first
            raise RuntimeError("rollout 0 failed")
        try:
            await asyncio.sleep(10)
        finally:
            stopped.append(rollout_id)
        raise AssertionError("the sibling should have been cancelled")

    worker = _worker_with_env(
        run_slot=None,
        generation_server=SimpleNamespace(set_generate_fn=lambda fn: None),
    )
    worker._run_single_rollout = run_single_rollout

    with pytest.raises(ExceptionGroup) as raised:
        asyncio.run(
            worker.run_group(
                generate_fn=AsyncMock(),
                release_session_fn=AsyncMock(),
                sample=VerifiersTaskSample(verifiers_task_data={"name": "task"}),
                group_id=1,
                group_size=2,
                sampling=RequestSampling(
                    stop_token_ids=[], num_topk_logprobs=0, seed=None
                ),
            )
        )
    assert [str(error) for error in raised.value.exceptions] == ["rollout 0 failed"]
    assert stopped == [1]


def test_parse_sampling_config_requires_temperature_top_p_max_tokens() -> None:
    sampling_params = {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 5,
        "stop_token_ids": [1],
    }
    for name in ("temperature", "top_p", "max_tokens"):
        with pytest.raises(ValueError, match=rf"must include \['{name}'\]"):
            _parse_sampling_config(
                {key: value for key, value in sampling_params.items() if key != name}
            )


@pytest.mark.parametrize(
    "update, error",
    [
        ({}, None),
        # What Verifiers' train client sends on every call: values that filter nothing.
        ({"top_k": -1, "min_p": 0.0}, None),
        ({"top_k": 0}, None),
        # Top-k sampling: the generators return each token's kept set.
        ({"top_k": 20}, None),
        ({"min_p": 0.05}, r"min_p 0.0; got top_k=-1, min_p=0.05"),
    ],
)
def test_parse_sampling_config_accepts_top_k_but_not_min_p(update, error) -> None:
    sampling_params = {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 2,
        "stop_token_ids": [99],
        **update,
    }
    if error is not None:
        with pytest.raises(ValueError, match=error):
            _parse_sampling_config(sampling_params)
        return
    top_k = update.get("top_k", -1)
    assert _parse_sampling_config(sampling_params) == RequestSampling(
        temperature=1.0,
        top_p=1.0,
        top_k=top_k if top_k > 0 else None,
        max_tokens=2,
        stop_token_ids=[99],
        num_topk_logprobs=0,
        seed=None,
    )


def test_parse_sampling_config_requires_stop_token_ids() -> None:
    with pytest.raises(ValueError, match="stop_token_ids"):
        _parse_sampling_config({"temperature": 1.0})
