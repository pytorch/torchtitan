# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark Open renderer for supervised fine-tuning and generation.

Content parts may be text or images. Each image renders as one ``<|patch|>`` token, which
the multimodal SFT data expands. Built with a ``vision_processor`` (RL image prompts), an
image part ``{"type": "image", "path": ...}`` renders expanded instead, as
``<|image_start|>`` + N x ``<|patch|>`` + ``<|image_end|>``, with N from the patch grid of
the size in the file header (no pixels are decoded). ``multi_modal_data`` then carries
each image's file hash, ``image_grid_thw`` and its ``<|patch|>`` run, as
``Qwen35ImageRefRenderer`` does; the rollout reads the file, and the generator and the
trainer decode it.
"""

from __future__ import annotations

import datetime
import html
import io
import json
import re
from dataclasses import dataclass
from typing import Any, cast, NamedTuple

import numpy as np
from PIL import Image
from renderers import Message, MultiModalData, PlaceholderRange, Renderer, ToolSpec
from renderers.base import (
    attribute_text_segments,
    extract_message_tool_names,
    ParsedResponse,
    ParsedToolCall,
    reject_assistant_in_extension,
    RenderedTokens,
    ToolCallParseStatus,
    trim_to_turn_close,
)
from renderers.parsing import _build_param_type_index, _coerce_arg_value

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.renderer import (
    hash_image_file,
    RendererConfig,
    RendererTokenizerWrapper,
)
from torchtitan.components.tokenizer import HuggingFaceTokenizer


START_STR, MESSAGE_STR = "<|start|>", "<|message|>"
EOM_STR, EOT_STR = "<|eom|>", "<|eot|>"
IMAGE_STR = "<|patch|>"
IMAGE_START_STR, IMAGE_END_STR = "<|image_start|>", "<|image_end|>"

START_ID = 200022
MESSAGE_ID = 200023
EOM_ID = 200007
EOT_ID = 200008
EOS_ID = 200001

_DEFAULT_CUTOFF_DATE = "2026-01-04"
_EFFORT_TO_STRENGTH = (
    ("Reasoning effort", "Reasoning strength"),
    ("Reasoning Effort", "Reasoning Strength"),
    ("reasoning effort", "reasoning strength"),
    ("REASONING EFFORT", "REASONING STRENGTH"),
)
_CHANNEL = re.compile(
    r"(?:to=(?P<recipient>[^\s<|]+))?\s*<\|message\|>(?P<body>.*?)"
    r"(?=<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|<\|start\|>|\Z)",
    re.DOTALL,
)
_ATEM_CALL = re.compile(
    r'<atem:invoke name="(?P<name>[^"]+)">(?P<body>.*?)</atem:invoke>',
    re.DOTALL,
)
_ATEM_PARAMETER = re.compile(
    r'<atem:parameter name="(?P<name>[^"]+)">(?P<value>.*?)' r"</atem:parameter>",
    re.DOTALL,
)
_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})
_TOOL_EXAMPLES = (
    "\n\nHere are examples of how to call functions in the tool set. To make "
    "parallel tool calls, emit each call as its own message (one tool call "
    "per message) in consecutive messages, as shown below:\n"
    "(If the tool namespace is not specified, invoke the function directly "
    "as `example_function_name_1` rather than "
    "`example_tool_name_1.example_function_name_1`)\n\n"
    "to=example_tool_name_1.example_function_name_1\n\n"
    '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.'
    'example_function_name_1">\n<atem:parameter name="example_parameter_1">'
    "value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
    "to=example_tool_name_2.example_function_name_2\n\n"
    '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.'
    'example_function_name_2">\n<atem:parameter name="example_parameter_2">'
    'This is the value for the second parameter\nthat can span\n"multiple" '
    'lines\n</atem:parameter>\n<atem:parameter name="example_parameter_3">'
    "value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
)


@dataclass(kw_only=True, slots=True)
class MuseSparkRendererConfig(RendererConfig):
    reasoning_effort: str = "medium"
    cutoff_date: str = _DEFAULT_CUTOFF_DATE
    current_date: str | None = None

    def __post_init__(self) -> None:
        if self.reasoning_effort not in MuseSparkRenderer.reasoning_strengths:
            raise ValueError(
                "reasoning_effort must be one of "
                f"{tuple(MuseSparkRenderer.reasoning_strengths)}, got "
                f"{self.reasoning_effort!r}"
            )
        if not isinstance(self.cutoff_date, str):
            raise TypeError("cutoff_date must be a string")
        if self.current_date is not None and not isinstance(self.current_date, str):
            raise TypeError("current_date must be a string or None")

    def build(
        self,
        *,
        tokenizer: HuggingFaceTokenizer,
        vision_processor: VisionProcessor | None = None,
    ) -> Renderer:
        """Build the renderer; with ``vision_processor`` (Muse Spark's, e.g.
        ``VisionProcessor.Config(**MUSE_SPARK_VISION_PROCESSOR_KWARGS)``) it renders image
        parts from their files. TitanRL passes ``Controller.Config.vision_processor``."""
        return MuseSparkRenderer(
            RendererTokenizerWrapper(tokenizer),
            reasoning_effort=self.reasoning_effort,
            cutoff_date=self.cutoff_date,
            current_date=self.current_date,
            vision_processor=vision_processor,
        )


class _Piece(NamedTuple):
    text: str
    token_id: int | None
    sampled: bool
    message_index: int
    is_content: bool = False
    prompt_prefix_chars: int = 0


def _normalize_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accept nested/flat dicts and ParsedToolCall objects without mutating messages."""
    normalized_messages = []
    for message in messages:
        tool_calls = message.get("tool_calls")
        if not tool_calls:
            normalized_messages.append(message)
            continue
        normalized_calls: list[dict[str, Any]] = []
        for tool_call in tool_calls:
            if isinstance(tool_call, dict):
                if "function" in tool_call:
                    normalized_calls.append(tool_call)
                    continue
                name = tool_call.get("name")
                arguments = tool_call.get("arguments")
                call_id = tool_call.get("id")
            else:
                name = tool_call.name
                arguments = tool_call.arguments
                call_id = tool_call.id
            normalized_call = {
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            if call_id is not None:
                normalized_call["id"] = call_id
            normalized_calls.append(normalized_call)
        normalized_messages.append({**message, "tool_calls": normalized_calls})
    return normalized_messages


class _ImageFile(NamedTuple):
    hash_value: str
    grid_thw: tuple[int, int, int]
    num_tokens: int


class _MuseImagePlaceholders:
    """Image spans of a Muse Spark prompt, from image files.

    An image part ``{"type": "image", "path": ...}`` becomes ``<|image_start|>`` + N x
    ``<|patch|>`` + ``<|image_end|>``, with N from the patch grid of the file header's
    size. After encoding, `multi_modal_data` finds each image's ``<|patch|>`` run. E.g. a
    640x480 image with Muse Spark's processor (14-pixel patches, 2x2 merge) has a
    ``(1, 34, 46)`` patch grid and renders 391 ``<|patch|>`` tokens.
    """

    def __init__(
        self, vision_processor: VisionProcessor, tokenizer: Any, model_name: str
    ) -> None:
        self._vision_processor = vision_processor
        self._model_name = model_name
        self.image_start_id, self.patch_id, image_end_id = (
            tokenizer.convert_tokens_to_ids(token)
            for token in (IMAGE_START_STR, IMAGE_STR, IMAGE_END_STR)
        )
        if None in (self.image_start_id, self.patch_id, image_end_id):
            raise ValueError(
                f"Image rendering needs {IMAGE_START_STR}, {IMAGE_STR} and "
                f"{IMAGE_END_STR} in the tokenizer."
            )

    def _image(self, part: dict[str, Any]) -> _ImageFile:
        path = part.get("path")
        if path is None:
            raise ValueError(
                f"{self._model_name} image parts need a 'path' to an image file, got "
                f"keys {sorted(part)}."
            )
        with open(path, "rb") as f:
            data = f.read()
        # The header gives the stored size; decoding applies no EXIF rotation either.
        width, height = Image.open(io.BytesIO(data)).size
        grid_thw = self._vision_processor.grid_thw(height, width)
        return _ImageFile(
            hash_image_file(data),
            grid_thw,
            self._vision_processor.num_placeholder_tokens(grid_thw),
        )

    def span(self, part: dict[str, Any]) -> str:
        return (
            IMAGE_START_STR + IMAGE_STR * self._image(part).num_tokens + IMAGE_END_STR
        )

    def multi_modal_data(
        self,
        messages: list[dict[str, Any]],
        token_ids: list[int],
        *,
        start: int = 0,
        previous: MultiModalData | None = None,
    ) -> MultiModalData | None:
        """Place the images of ``messages`` on the ``<|patch|>`` runs of ``token_ids[start:]``.

        Messages render in order and each image part becomes one run, so the n-th image
        part owns the n-th run. ``previous`` holds the images before ``start``.
        """
        images = [
            self._image(part)
            for message in messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if part.get("type") == "image"
        ]
        runs: list[PlaceholderRange] = []
        index = start
        while True:
            try:
                index = token_ids.index(self.image_start_id, index) + 1
            except ValueError:
                break
            end = index
            while end < len(token_ids) and token_ids[end] == self.patch_id:
                end += 1
            runs.append(PlaceholderRange(offset=index, length=end - index))
            index = end
        if [run.length for run in runs] != [image.num_tokens for image in images]:
            raise ValueError(
                f"Rendered image runs {[run.length for run in runs]} do not match the "
                f"messages' images {[image.num_tokens for image in images]}."
            )
        hashes = list(previous.mm_hashes.get("image", [])) if previous else []
        placeholders = (
            list(previous.mm_placeholders.get("image", [])) if previous else []
        )
        items = list(previous.mm_items.get("image", [])) if previous else []
        for image, run in zip(images, runs):
            hashes.append(image.hash_value)
            placeholders.append(run)
            items.append(
                {"pixel_values": None, "image_grid_thw": np.array([image.grid_thw])}
            )
        if not hashes:
            return None
        return MultiModalData(
            mm_hashes={"image": hashes},
            mm_placeholders={"image": placeholders},
            mm_items={"image": items},
        )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _tool_function(tool: dict[str, Any]) -> dict[str, Any]:
    return tool.get("function") or tool


class MuseSparkRenderer:
    """Implements the `renderers.Renderer` Protocol. The class attributes below are the
    published template's constants."""

    is_prefix_stable: bool = False

    model_name = "Muse Spark"
    """Model name for error messages."""
    identity = "You are a helpful AI assistant."
    """First line of the system block."""
    reasoning_strengths = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
    """``reasoning_effort`` -> the ``Reasoning strength: N.`` value."""
    tool_call_instruction = (
        'You can invoke a function by writing a "<atem:function_calls>" block '
        "like the following as part of your reply to the user:\n"
    )
    """The line introducing the ATEM call syntax in the tool definitions."""
    tool_use_constraints = ""
    """Text after the tool-call examples."""
    escape_tool_schemas = False
    """Whether function schema lines escape control sequences like other caller text."""
    html_escape_tool_arguments = True
    """Whether rendered tool-call argument values are HTML-escaped (and so unescaped when
    parsed)."""
    escaped_media_tags: tuple[str, ...] = ("<image>", "<video>", "<audio>")
    """Bare media placeholders broken in caller text."""
    # One image token per image; the processor expands it, as in transformers'
    # MuseSparkProcessor.
    media_placeholders: dict[str, str] = {"image": IMAGE_STR}
    """Content part type -> the token it renders as, without a vision processor."""
    unsupported_media: frozenset[str] = frozenset(
        {
            "input_image",
            "image_url",
            "video",
            "input_video",
            "video_url",
            "audio",
            "input_audio",
            "audio_url",
        }
    )
    """Content part types that raise."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        reasoning_effort: str,
        cutoff_date: str,
        current_date: str | None,
        vision_processor: VisionProcessor | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._cutoff_date = cutoff_date
        self._current_date = current_date
        self._reasoning_effort = reasoning_effort
        self._bos = tokenizer.bos_token or ""
        self._verify_special_ids()
        self._images = (
            None
            if vision_processor is None
            else _MuseImagePlaceholders(vision_processor, tokenizer, self.model_name)
        )

    def _verify_special_ids(self) -> None:
        for token, expected in (
            (START_STR, START_ID),
            (MESSAGE_STR, MESSAGE_ID),
            (EOM_STR, EOM_ID),
            (EOT_STR, EOT_ID),
        ):
            actual = self._tokenizer.convert_tokens_to_ids(token)
            if actual != expected:
                raise ValueError(
                    f"Tokenizer maps {token} to id {actual}, but {self.model_name} "
                    f"expects {expected}."
                )

    def _escape(self, value: Any) -> str:
        text = str(value).replace("<|", "< |")
        for tag in self.escaped_media_tags:
            text = text.replace(tag, "< " + tag[1:])
        return text

    def _escape_header(self, value: Any) -> str:
        return self._escape(value).replace("\r", " ").replace("\n", " ")

    def _escape_attribute(self, value: Any) -> str:
        return html.escape(self._escape_header(value), quote=True).replace(
            "&#x27;", "&#39;"
        )

    def _render_content(self, content: Any, *, expand_images: bool = True) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return self._escape(content)
        images = self._images if expand_images else None
        rendered: list[str] = []
        for part in content:
            kind = part.get("type", "")
            if images is not None and kind == "image":
                # Added after escaping, so these are the only image tokens in the body.
                rendered.append(images.span(part))
            elif kind in self.unsupported_media or (
                images is not None and kind in self.media_placeholders
            ):
                suffix = (
                    "" if kind in self.unsupported_media else " with a vision_processor"
                )
                raise ValueError(
                    f"{self.model_name} rendering does not support {kind!r} content "
                    f"parts{suffix}."
                )
            elif kind in self.media_placeholders:
                rendered.append(self.media_placeholders[kind])
            elif kind in _TEXT_PART_TYPES:
                rendered.append(self._escape(part.get("text", "")))
        return "".join(rendered)

    def _render_tool_definitions(self, tools: list[dict[str, Any]]) -> str:
        parts = [
            "In this environment you have access to a set of tools you can use to "
            "answer the user's question.\n\n",
            self.tool_call_instruction,
            '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
            '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE'
            "</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n",
            "String and scalar parameters should be specified as is, while lists and "
            "objects should use JSON format. Note that spaces for string values are "
            "not stripped. The output is not expected to be valid XML and is parsed "
            "with regular expressions.\n",
            "Here are the functions available in JSONSchema format:\n",
            '// Tool metadata\n{"name": "", "description": ""}\n',
            "// Function schemas",
        ]
        for tool in tools:
            function = _tool_function(tool)
            # As the published template prints a function: a schema without
            # additionalProperties gets "additionalProperties": false appended, and
            # missing parameters become an empty object schema.
            parameters = function.get("parameters") or {}
            if not parameters:
                parameters = {"type": "object", "properties": {}}
            if (
                isinstance(parameters, dict)
                and "additionalProperties" not in parameters
            ):
                parameters = {**parameters, "additionalProperties": False}
            line = _json(
                {
                    "name": function["name"],
                    "description": function.get("description") or "",
                    "parameters": parameters,
                }
            )
            parts.append(
                "\n" + (self._escape(line) if self.escape_tool_schemas else line)
            )
        parts.append(_TOOL_EXAMPLES)
        parts.append(self.tool_use_constraints)
        return "".join(parts)

    def _render_valid_recipients(self, tools: list[dict[str, Any]] | None) -> str:
        lines = [
            "Use the appropriate recipient for each message:\n",
            '\n- "self": private reasoning and tool planning.',
            '\n- "commentary": user-visible intermediate updates while the assistant will '
            "continue working, including messages sent to the user before or between "
            "tool calls.",
        ]
        recipients = ['"self"', '"commentary"']
        if tools:
            first_name = self._escape_header(_tool_function(tools[0])["name"])
            lines.append('\n- "tool" or "[tool name]": the name of the tool to call.')
            recipients.append(f'"[func_name] (e.g., {first_name})"')
        lines.append(
            '\n- "user": messages that end the assistant turn, such as a completed '
            "response or clarification question that waits for the user's reply; do "
            "not use for pre-tool updates or partial responses.\n\n"
        )
        recipients.append('"user"')
        lines.append(f"# Valid recipients: {', '.join(recipients)}.")
        return "".join(lines)

    def _render_atem(self, tool_call: dict[str, Any]) -> str:
        function = tool_call["function"]
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            # OpenAI-format agents (e.g. through a Verifiers interception server)
            # replay their tool calls with JSON-string arguments.
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as error:
                raise ValueError(
                    "tool_call.function.arguments must be a dict or a JSON object string"
                ) from error
        if not isinstance(arguments, dict):
            raise ValueError(
                "tool_call.function.arguments must be a dict or a JSON object string"
            )
        parts = [
            '<atem:function_calls>\n<atem:invoke name="',
            self._escape_attribute(function["name"]),
            '">\n',
        ]
        for name, value in arguments.items():
            if isinstance(value, bool):
                rendered = "true" if value else "false"
            elif value is None:
                rendered = "null"
            elif isinstance(value, (dict, list, tuple)):
                rendered = self._escape(_json(value))
            else:
                rendered = self._escape(value)
            if self.html_escape_tool_arguments:
                rendered = html.escape(rendered, quote=False)
            parts.extend(
                [
                    '<atem:parameter name="',
                    self._escape_attribute(name),
                    '">',
                    rendered,
                    "</atem:parameter>\n",
                ]
            )
        parts.append("</atem:invoke>\n</atem:function_calls>")
        return "".join(parts)

    def _system_body(
        self,
        instructions: str | None,
        tools: list[dict[str, Any]] | None,
    ) -> str:
        parts = [self.identity, f"Knowledge cutoff: {self._cutoff_date}."]
        current_date = self._current_date
        if current_date is None:
            current_date = datetime.datetime.now().strftime("%Y-%m-%d")
        if current_date:
            parts.append(f"Current date: {current_date}.")
        if instructions:
            for source, replacement in _EFFORT_TO_STRENGTH:
                instructions = instructions.replace(source, replacement)
            parts.append(instructions)
        if tools:
            parts.append(self._render_tool_definitions(tools))
        if not instructions or "reasoning strength:" not in instructions.lower():
            strength = self.reasoning_strengths[self._reasoning_effort]
            parts.append(f"Reasoning strength: {strength}.")
        parts.append(self._render_valid_recipients(tools))
        return "\n\n".join(parts)

    @staticmethod
    def _tool_name(message: dict[str, Any], messages: list[dict[str, Any]]) -> str:
        if message.get("name"):
            return message["name"]
        call_id = message.get("tool_call_id")
        for candidate in messages:
            for tool_call in candidate.get("tool_calls") or ():
                if call_id is not None and tool_call.get("id") == call_id:
                    return tool_call["function"]["name"]
        raise ValueError("tool message has no name and no matching tool_call_id")

    def _build(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        add_generation_prompt: bool,
    ) -> list[_Piece]:
        messages = _normalize_tool_calls(messages)
        pieces: list[_Piece] = []
        generation_active = False

        def emit(
            text: str,
            token_id: int | None,
            sampled: bool,
            message_index: int,
            is_content: bool = False,
            prompt_prefix_chars: int = 0,
        ) -> None:
            if text:
                pieces.append(
                    _Piece(
                        text,
                        token_id,
                        sampled,
                        message_index,
                        is_content,
                        prompt_prefix_chars,
                    )
                )

        def block(
            header: str,
            body: str,
            end: str,
            *,
            message_index: int,
            sampled: bool,
            assistant_output: bool = False,
        ) -> None:
            nonlocal generation_active
            if assistant_output:
                starts_generation = not generation_active
                emit(
                    START_STR,
                    START_ID,
                    sampled and not starts_generation,
                    message_index,
                    is_content=sampled and not starts_generation,
                )
                emit(
                    header,
                    None,
                    sampled,
                    message_index,
                    is_content=sampled,
                    prompt_prefix_chars=(len("assistant") if starts_generation else 0),
                )
                emit(
                    MESSAGE_STR,
                    MESSAGE_ID,
                    sampled,
                    message_index,
                    is_content=sampled,
                )
            else:
                generation_active = False
                emit(START_STR, START_ID, False, message_index)
                emit(header, None, False, message_index)
                emit(MESSAGE_STR, MESSAGE_ID, False, message_index)
            emit(body, None, sampled, message_index, is_content=True)
            emit(
                end,
                EOT_ID if end == EOT_STR else EOM_ID,
                sampled,
                message_index,
                is_content=sampled,
            )
            if assistant_output:
                generation_active = end == EOM_STR

        emit(self._bos, self._tokenizer.bos_token_id, False, 0)
        rest = messages
        instructions = None
        if messages and messages[0].get("role") in {"system", "developer"}:
            instructions = self._render_content(messages[0].get("content"))
            rest = messages[1:]
        block(
            "system",
            self._system_body(instructions, tools),
            EOT_STR,
            message_index=0,
            sampled=False,
        )
        self._build_messages(rest, messages, pieces, block)
        if add_generation_prompt:
            index = max(len(messages) - 1, 0)
            emit(START_STR, START_ID, False, index)
            emit("assistant", None, False, index)
        return pieces

    def _build_messages(
        self,
        rest: list[dict[str, Any]],
        all_messages: list[dict[str, Any]],
        pieces: list[_Piece],
        block: Any,
    ) -> None:
        del pieces
        offset = len(all_messages) - len(rest)
        for position, message in enumerate(rest):
            index = offset + position
            role = message.get("role")
            same_role_next = (
                position + 1 < len(rest) and rest[position + 1].get("role") == role
            )
            end = EOM_STR if same_role_next else EOT_STR
            if role in {"system", "developer", "user"}:
                self._build_plain_message(role, message, index, block)
            elif role == "tool":
                self._build_tool_message(message, all_messages, index, block)
            elif role == "assistant":
                self._build_assistant_message(message, end, index, block)
            else:
                raise ValueError(f"Unsupported {self.model_name} chat role: {role!r}")

    def _build_plain_message(
        self,
        role: str,
        message: dict[str, Any],
        index: int,
        block: Any,
    ) -> None:
        body = self._render_content(message.get("content"))
        if (
            role == "user"
            and message.get("render_timestamp")
            and message.get("timestamp")
        ):
            timestamp = message["timestamp"]
            if isinstance(timestamp, str):
                body = f"[{self._escape_header(timestamp)}] {body}"
            elif hasattr(timestamp, "strftime"):
                body = f"[{timestamp.strftime('%a %Y-%m-%d %H:%M %Z').strip()}] {body}"
        block(role, body, EOT_STR, message_index=index, sampled=False)

    def _build_tool_message(
        self,
        message: dict[str, Any],
        all_messages: list[dict[str, Any]],
        index: int,
        block: Any,
    ) -> None:
        name = self._tool_name(message, all_messages)
        body = (
            f'<tool_output name="{self._escape_attribute(name)}">\n'
            f"{self._render_content(message.get('content'))}\n</tool_output>"
        )
        block(
            f"tool {self._escape_header(name)}",
            body,
            EOT_STR,
            message_index=index,
            sampled=False,
        )

    def _build_assistant_message(
        self,
        message: dict[str, Any],
        end: str,
        index: int,
        block: Any,
    ) -> None:
        loss = message.get("loss", True)
        if type(loss) is not bool:
            raise ValueError("assistant message loss must be a bool when provided")
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if reasoning:
            block(
                "assistant to=self",
                self._escape(reasoning),
                EOM_STR,
                message_index=index,
                sampled=loss,
                assistant_output=True,
            )
        body = self._render_content(message.get("content"), expand_images=False)
        tool_calls = message.get("tool_calls")
        if tool_calls:
            if body:
                block(
                    "assistant to=commentary",
                    body,
                    EOM_STR,
                    message_index=index,
                    sampled=loss,
                    assistant_output=True,
                )
            for call_index, tool_call in enumerate(tool_calls):
                call_end = end if call_index == len(tool_calls) - 1 else EOM_STR
                name = tool_call["function"]["name"]
                block(
                    f"assistant to={self._escape_header(name)}",
                    self._render_atem(tool_call),
                    call_end,
                    message_index=index,
                    sampled=loss,
                    assistant_output=True,
                )
            return
        if body or not reasoning:
            recipient = message.get("recipient") or "user"
            if recipient == "user":
                end_turn = True
            elif recipient in {"self", "commentary"}:
                end_turn = False
            elif message.get("end_turn") is not None:
                end_turn = message["end_turn"]
            else:
                end_turn = False
            block(
                f"assistant to={self._escape_header(recipient)}",
                body,
                EOT_STR if end_turn else EOM_STR,
                message_index=index,
                sampled=loss,
                assistant_output=True,
            )

    def _encode(self, piece: _Piece) -> tuple[list[int], list[bool]]:
        if piece.token_id is not None:
            return [piece.token_id], [piece.sampled]
        if not piece.prompt_prefix_chars:
            token_ids = self._tokenizer.encode(piece.text, add_special_tokens=False)
            return token_ids, [piece.sampled] * len(token_ids)

        attributed = attribute_text_segments(
            self._tokenizer,
            [
                (piece.text[: piece.prompt_prefix_chars], False),
                (piece.text[piece.prompt_prefix_chars :], piece.sampled),
            ],
        )
        return (
            [token_id for token_id, _ in attributed],
            [sampled for _, sampled in attributed],
        )

    def _render_text(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = False,
    ) -> str:
        return "".join(
            piece.text
            for piece in self._build(
                messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
            )
        )

    def get_stop_token_ids(self) -> list[int]:
        return [EOT_ID, EOS_ID]

    def render_ids(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        return [
            token_id
            for piece in self._build(
                cast(list[dict[str, Any]], messages),
                tools=cast(list[dict[str, Any]] | None, tools),
                add_generation_prompt=add_generation_prompt,
            )
            for token_id in self._encode(piece)[0]
        ]

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        pieces = self._build(
            cast(list[dict[str, Any]], messages),
            tools=cast(list[dict[str, Any]] | None, tools),
            add_generation_prompt=add_generation_prompt,
        )
        token_ids: list[int] = []
        message_indices: list[int] = []
        sampled_mask: list[bool] = []
        is_content: list[bool] = []
        for piece in pieces:
            encoded, piece_sampled_mask = self._encode(piece)
            token_ids.extend(encoded)
            message_indices.extend([piece.message_index] * len(encoded))
            sampled_mask.extend(piece_sampled_mask)
            if piece.prompt_prefix_chars and piece.is_content:
                is_content.extend(piece_sampled_mask)
            else:
                is_content.extend([piece.is_content] * len(encoded))
        return RenderedTokens(
            token_ids=token_ids,
            message_indices=message_indices,
            sampled_mask=sampled_mask,
            is_content=is_content,
            message_roles=[message.get("role") for message in messages],
            message_tool_names=[message.get("name") for message in messages],
            multi_modal_data=(
                None
                if self._images is None
                else self._images.multi_modal_data(
                    cast(list[dict[str, Any]], messages), token_ids
                )
            ),
        )

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        previous_multi_modal_data: MultiModalData | None = None,
    ) -> RenderedTokens | None:
        """Extend the previous turn's exact tokens with new tool or user messages.

        A full re-render replaces the sampled completion with its parsed, canonical
        form: stripped whitespace, merged reasoning channels, re-serialized tool
        arguments. When the completion was not canonical, the next prompt then stops
        extending it, and training starts a new sample that repeats the history.
        Keeping the sampled tokens verbatim avoids that. The new messages render as in
        ``render``, piece by piece, followed by the generation prompt.

        Returns None, so the caller re-renders, when there is no previous turn, the
        completion did not close its turn with <|eot|>, or the tool results do not
        match the completion's tool calls one to one. Muse Spark tool calls carry no
        ids, so tool results are matched to the calls in order, and a result's own
        ``name``, when given, must agree.

        With images, ``previous_multi_modal_data`` places the previous prompt's images; the
        new messages' images follow them. Without it, a previous prompt with images is
        re-rendered.
        """
        if (
            not previous_prompt_ids
            or not new_messages
            or reject_assistant_in_extension(new_messages)
        ):
            return None
        previous_ids = trim_to_turn_close(
            previous_prompt_ids, previous_completion_ids, {EOT_ID}
        )
        if previous_ids is None:
            return None
        if (
            self._images is not None
            and previous_multi_modal_data is None
            and self._images.image_start_id in previous_prompt_ids
        ):
            return None

        tool_results = [m for m in new_messages if m.get("role") == "tool"]
        tool_names: list[str] = []
        if tool_results:
            calls = self.parse_response(previous_completion_ids, tools=tools).tool_calls
            if len(calls) != len(tool_results):
                return None
            for message, call in zip(tool_results, calls):
                if call.name is None or message.get("name") not in (None, call.name):
                    return None
                tool_names.append(call.name)

        pieces: list[_Piece] = []

        def block(
            header: str,
            body: str,
            end: str,
            *,
            message_index: int,
            sampled: bool,
            assistant_output: bool = False,
        ) -> None:
            del sampled, assistant_output
            for text, token_id, is_content in (
                (START_STR, START_ID, False),
                (header, None, False),
                (MESSAGE_STR, MESSAGE_ID, False),
                (body, None, True),
                (end, EOT_ID if end == EOT_STR else EOM_ID, False),
            ):
                if text:
                    pieces.append(
                        _Piece(text, token_id, False, message_index, is_content, 0)
                    )

        names = iter(tool_names)
        for index, message in enumerate(cast(list[dict[str, Any]], new_messages)):
            role = message.get("role")
            if role == "tool":
                self._build_tool_message(
                    {**message, "name": next(names)}, [], index, block
                )
            elif role in {"system", "developer", "user"}:
                self._build_plain_message(role, message, index, block)
            else:
                return None
        pieces.append(_Piece(START_STR, START_ID, False, -1, False, 0))
        pieces.append(_Piece("assistant", None, False, -1, False, 0))

        token_ids = list(previous_ids)
        message_indices = [-1] * len(previous_ids)
        is_content = [False] * len(previous_ids)
        for piece in pieces:
            encoded, _ = self._encode(piece)
            token_ids.extend(encoded)
            message_indices.extend([piece.message_index] * len(encoded))
            is_content.extend([piece.is_content] * len(encoded))
        return RenderedTokens(
            token_ids=token_ids,
            message_indices=message_indices,
            sampled_mask=[False] * len(token_ids),
            is_content=is_content,
            message_roles=[m.get("role") or "" for m in new_messages],
            message_tool_names=extract_message_tool_names(new_messages),
            multi_modal_data=(
                None
                if self._images is None
                else self._images.multi_modal_data(
                    cast(list[dict[str, Any]], new_messages),
                    token_ids,
                    start=len(previous_ids),
                    previous=previous_multi_modal_data,
                )
            ),
        )

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        # The generation prompt ends after "assistant", so the completion contains
        # the recipient and channel body without needing prompt context.
        del prompt_ids
        text = self._tokenizer.decode(token_ids, skip_special_tokens=False)
        param_index = _build_param_type_index(tools)
        reasoning: list[str] = []
        content: list[str] = []
        tool_calls: list[ParsedToolCall] = []
        for channel in _CHANNEL.finditer(text):
            recipient = channel.group("recipient") or "user"
            body = channel.group("body").strip()
            calls = _parse_atem(
                body,
                param_index=param_index,
                unescape_values=self.html_escape_tool_arguments,
            )
            if calls:
                tool_calls.extend(calls)
            elif recipient == "self":
                reasoning.append(body)
            else:
                content.append(body)
        return ParsedResponse(
            content="\n".join(filter(None, content)).strip(),
            reasoning_content="\n".join(filter(None, reasoning)).strip() or None,
            tool_calls=tool_calls,
        )


def _parse_atem(
    text: str,
    *,
    param_index: dict[str, dict[str, dict[str, Any]]],
    unescape_values: bool,
) -> list[ParsedToolCall]:
    parsed: list[ParsedToolCall] = []
    for match in _ATEM_CALL.finditer(text):
        name = html.unescape(match.group("name"))
        params = param_index.get(name, {})
        arguments: dict[str, Any] = {}
        any_json_fallback = False
        for parameter in _ATEM_PARAMETER.finditer(match.group("body")):
            parameter_name = html.unescape(parameter.group("name"))
            value = parameter.group("value")
            value, used_fallback = _coerce_arg_value(
                html.unescape(value) if unescape_values else value,
                params.get(parameter_name),
            )
            arguments[parameter_name] = value
            any_json_fallback = any_json_fallback or used_fallback
        parsed.append(
            ParsedToolCall(
                raw=match.group(0),
                name=name,
                arguments=arguments,
                status=(
                    ToolCallParseStatus.INVALID_JSON
                    if any_json_fallback
                    else ToolCallParseStatus.OK
                ),
            )
        )
    return parsed
