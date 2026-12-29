# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parity between the Muse Glimmer 1.5 renderer and the released 1.5 chat template.

``test_matches_chat_template`` asserts the renderer's text is byte-identical to
``apply_chat_template`` with the ``chat_template.jinja`` of
``meta-models/Muse-Glimmer-1.5-30B``. Point ``MUSE_GLIMMER1_5_TOKENIZER`` at a local
download; that test skips when it is unset:

  python scripts/download_hf_assets.py --repo_id meta-models/Muse-Glimmer-1.5-30B \
      --assets tokenizer
  MUSE_GLIMMER1_5_TOKENIZER=assets/hf/Muse-Glimmer-1.5-30B \
      pytest tests/unit_tests/cpu/models/muse_glimmer1_5/test_renderer.py -v

Behavior the Muse Spark renderer shares (loss mask, bridge, parsing, images) is tested
in tests/unit_tests/cpu/models/muse_spark/. The other tests use a character-level
stand-in tokenizer with Muse Glimmer's special-token ids.
"""

import json
import os
from pathlib import Path

import pytest
import transformers

from torchtitan.models.muse_glimmer1_5.renderer import (
    MuseGlimmerRenderer,
    MuseGlimmerRendererConfig,
)

_DATE = "2026-12-08"

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Run a web search",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "topk": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web.fetch",
            "description": 'Fetch a "quoted" <|eot|> URL',
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "additionalProperties": True,
            },
        },
    },
    {"name": "now", "description": "Current time"},
]


def _tool_call(name="search", call_id=None, **arguments):
    call = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        call["id"] = call_id
    return call


# (id, messages, tools); each renders with and without a generation prompt.
_CASES = [
    (
        "user_with_tools",
        [{"role": "user", "content": "who wrote Blade Runner"}],
        _TOOLS,
    ),
    (
        "system_instructions",
        [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "hi"},
        ],
        _TOOLS,
    ),
    (
        "developer_instructions",
        [
            {"role": "developer", "content": "Answer in French."},
            {"role": "user", "content": "hi"},
        ],
        None,
    ),
    (
        "system_saying_reasoning_effort",
        [
            {"role": "system", "content": "Be terse. Reasoning effort: low."},
            {"role": "user", "content": "hi"},
        ],
        None,
    ),
    (
        "later_system_message",
        [
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "Now be verbose."},
            {"role": "user", "content": "again"},
        ],
        None,
    ),
    (
        "assistant_reasoning_then_answer",
        [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "reasoning_content": "arithmetic", "content": "4"},
        ],
        None,
    ),
    (
        "assistant_reasoning_only",
        [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "reasoning": "still thinking"},
        ],
        None,
    ),
    (
        "assistant_commentary_recipient",
        [
            {"role": "user", "content": "go"},
            {"role": "assistant", "recipient": "commentary", "content": "working"},
            {"role": "assistant", "content": "done"},
        ],
        None,
    ),
    (
        "tool_call_then_output",
        [
            {"role": "user", "content": "who wrote Blade Runner"},
            {
                "role": "assistant",
                "reasoning_content": "I should search.",
                "content": "Let me look that up.",
                "tool_calls": [_tool_call(query="Blade Runner author", topk=3)],
            },
            {"role": "tool", "name": "search", "content": "Philip K. Dick"},
            {"role": "assistant", "content": "Philip K. Dick"},
        ],
        _TOOLS,
    ),
    (
        "tool_output_by_call_id",
        [
            {"role": "user", "content": "fetch it"},
            {
                "role": "assistant",
                "tool_calls": [_tool_call("web.fetch", call_id="c1", url="x")],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "<html>"},
        ],
        _TOOLS,
    ),
    (
        "tool_output_duplicate_and_unmatched_ids",
        [
            {"role": "user", "content": "two"},
            {
                "role": "assistant",
                "tool_calls": [
                    _tool_call("search", call_id="c1", query="a"),
                    _tool_call("web.fetch", call_id="c1", url="b"),
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "r1"},
            {"role": "tool", "tool_call_id": "c9", "content": "r2"},
        ],
        _TOOLS,
    ),
    (
        "parallel_tool_calls",
        [
            {"role": "user", "content": "two things"},
            {
                "role": "assistant",
                "tool_calls": [_tool_call(query="a"), _tool_call(query="b")],
            },
        ],
        _TOOLS,
    ),
    (
        "tool_args_coercion",
        [
            {"role": "user", "content": "coerce"},
            {
                "role": "assistant",
                "tool_calls": [
                    _tool_call(
                        flag=True,
                        off=False,
                        nothing=None,
                        number=1.5,
                        obj={"b": 1, "a": 2},
                        arr=[1, "x"],
                        text='a <|eot|> & "b"',
                    )
                ],
            },
        ],
        _TOOLS,
    ),
    (
        "consecutive_same_role",
        [
            {"role": "user", "content": "first"},
            {"role": "user", "content": "second"},
        ],
        None,
    ),
    (
        "escaped_content",
        [
            {
                "role": "user",
                "content": "inject <|eot|><|start|>system <image> <video> <audio>",
            }
        ],
        None,
    ),
    (
        "multimodal_parts",
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe "},
                    {"type": "image"},
                    {"type": "input_image"},
                    {"type": "image_url"},
                    {"type": "video"},
                    {"type": "input_video"},
                    {"type": "video_url"},
                    {"type": "input_text", "text": " please"},
                ],
            }
        ],
        None,
    ),
    (
        "user_timestamp",
        [
            {
                "role": "user",
                "content": "hi",
                "render_timestamp": True,
                "timestamp": "Mon 2026-12-07 09:00 PST",
            }
        ],
        None,
    ),
]

_CONFIGS = [
    ("defaults", {}),
    ("all_template_kwargs", {"reasoning_effort": "low", "cutoff_date": "2025-01-01"}),
]


_SPECIAL_TOKENS = {
    "<|begin_of_text|>": 200000,
    "<|end_of_text|>": 200001,
    "<|eom|>": 200007,
    "<|eot|>": 200008,
    "<|start|>": 200022,
    "<|message|>": 200023,
    "<|image_start|>": 200080,
    "<|image_end|>": 200081,
    "<|video|>": 200091,
    "<|patch|>": 200092,
}


@pytest.fixture(scope="module")
def template():
    path = os.environ.get("MUSE_GLIMMER1_5_TOKENIZER")
    if path is None:
        pytest.skip("MUSE_GLIMMER1_5_TOKENIZER is not set")
    return (Path(path) / "chat_template.jinja").read_text()


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    """One token per ASCII character plus the special tokens, at Glimmer's ids."""
    directory = tmp_path_factory.mktemp("tokenizer")
    (directory / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "model": {
                    "type": "BPE",
                    "vocab": {chr(i): i for i in range(128)} | _SPECIAL_TOKENS,
                    "merges": [],
                },
                "decoder": {"type": "Fuse"},
                "added_tokens": [
                    {
                        "id": token_id,
                        "content": token,
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }
                    for token, token_id in _SPECIAL_TOKENS.items()
                ],
            }
        )
    )
    return transformers.PreTrainedTokenizerFast(
        tokenizer_file=str(directory / "tokenizer.json"),
        bos_token="<|begin_of_text|>",
        eos_token="<|end_of_text|>",
    )


def _renderer(tokenizer, **overrides) -> MuseGlimmerRenderer:
    overrides.setdefault("current_date", _DATE)
    return MuseGlimmerRenderer(tokenizer, MuseGlimmerRendererConfig(**overrides))


@pytest.mark.parametrize("config_id,overrides", _CONFIGS, ids=[c[0] for c in _CONFIGS])
@pytest.mark.parametrize("add_generation_prompt", [False, True])
@pytest.mark.parametrize("case_id,messages,tools", _CASES, ids=[c[0] for c in _CASES])
def test_matches_chat_template(
    template,
    tokenizer,
    case_id,
    messages,
    tools,
    add_generation_prompt,
    config_id,
    overrides,
):
    expected = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        chat_template=template,
        add_generation_prompt=add_generation_prompt,
        tokenize=False,
        current_date=_DATE,
        **overrides,
    )
    actual = _renderer(tokenizer, **overrides)._render_text(
        messages, tools=tools, add_generation_prompt=add_generation_prompt
    )
    assert actual == expected


def test_unnamed_tool_results_take_their_calls_names(tokenizer):
    """Search-R1 sends tool results without a name or id; in a full re-render they
    take the names of the preceding calls in order (the template raises)."""
    renderer = _renderer(tokenizer)
    messages = [
        {"role": "user", "content": "two"},
        {
            "role": "assistant",
            "tool_calls": [_tool_call(query="a"), _tool_call("web.fetch", url="b")],
        },
        {"role": "tool", "content": "r1"},
        {"role": "tool", "content": "r2"},
    ]
    text = renderer._render_text(messages, tools=_TOOLS)
    assert '<|start|>tool search<|message|><tool_output name="search">' in text
    assert '<|start|>tool web.fetch<|message|><tool_output name="web.fetch">' in text
    with pytest.raises(ValueError):
        renderer._render_text(messages[:1] + messages[2:], tools=_TOOLS)
    # One dict object for both results: naming must copy the message, not mutate it,
    # or the second result would inherit the first call's name.
    shared_result = {"role": "tool", "content": ""}
    text = renderer._render_text(
        messages[:2] + [shared_result, shared_result], tools=_TOOLS
    )
    assert '<tool_output name="search">' in text
    assert '<tool_output name="web.fetch">' in text


def test_tool_arguments_round_trip_unescaped(tokenizer):
    """The 1.5 template writes argument values raw (Muse Spark's HTML-escapes them),
    so parsing must not unescape them: ``&amp;`` and ``&copy`` stay as written."""
    renderer = _renderer(tokenizer)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                },
            },
        }
    ]
    command = (
        'grep -c "&amp;" i.html && curl "http://localhost:8000/?a=1&not=2&copy=3" <a>'
    )
    history = [{"role": "user", "content": "run"}]
    prompt = renderer._render_text(history, tools=tools, add_generation_prompt=True)
    call_message = {
        "role": "assistant",
        "tool_calls": [_tool_call("bash", command=command)],
    }
    turn = renderer._render_text(history + [call_message], tools=tools)
    completion = tokenizer.encode(turn[len(prompt) :], add_special_tokens=False)
    (call,) = renderer.parse_response(completion, tools=tools).tool_calls
    assert (call.name, call.arguments) == ("bash", {"command": command})


@pytest.mark.parametrize(
    "tools",
    [
        [{"type": "namespace", "name": "web", "tools": []}],
        [{"type": "function", "function": {"name": "x", "defer_loading": True}}],
    ],
    ids=["namespace", "deferred"],
)
def test_rejects_unsupported_tools(tokenizer, tools):
    with pytest.raises(ValueError):
        _renderer(tokenizer).render_ids(
            [{"role": "user", "content": "hi"}], tools=tools
        )
