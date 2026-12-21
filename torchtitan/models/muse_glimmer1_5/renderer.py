# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer 1.5 renderer: chat messages <-> tokens for TorchTitan SFT and RL.

The Muse Glimmer 1.5 chat template is the Muse Spark Open format with different
constants, so `MuseGlimmerRenderer` subclasses `MuseSparkRenderer` and overrides them.
Namespace tools and deferred tools (``defer_loading``) are not supported and raise. With a ``vision_processor`` (RL image
prompts), ``{"type": "image", "path": ...}`` parts render as their placeholder runs, and
other image and video parts raise.

TorchTitan and Verifiers both select it with `CustomRendererConfig`; workers import this
class and validate its options with `MuseGlimmerRendererConfig`.
"""

from __future__ import annotations

from typing import Any, Literal

from renderers.configs import BaseRendererConfig

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.models.muse_spark.renderer import IMAGE_STR, MuseSparkRenderer


class MuseGlimmerRendererConfig(BaseRendererConfig):
    """Muse Glimmer 1.5 renderer config: the template's kwargs, plus the vision processor
    for image prompts."""

    name: Literal["muse_glimmer1_5"] = "muse_glimmer1_5"
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "xhigh"
    """Sizes the reasoning budget, rendered as ``Reasoning strength: <8|32|256|512>.``
    Set ``"low"`` for agentic tasks with a tight token budget: at high effort the model
    can spend the whole budget reasoning and get truncated before it emits a tool call
    or an answer, which scores as a failed rollout."""
    cutoff_date: str = "2026-02-28"
    current_date: str | None = None
    """Pins ``Current date:``; ``None`` renders today's date (as the template does when
    the kwarg is not passed), so pin it for runs that need to be reproducible across
    days. ``""`` omits the line."""

    vision_processor: VisionProcessor.Config | None = None
    """The model's image preprocessing, for image prompts: each image's grid and so its
    number of placeholder tokens. `RenderersConfigAdapter.build(vision_processor=...)`
    sets it; TitanRL passes `Controller.Config.vision_processor`, so the renderer, the
    generator and the trainer share one. None: images render as one ``<|patch|>``."""

    _template_fields = frozenset({"reasoning_effort", "cutoff_date", "current_date"})
    _internal_fields = frozenset({"vision_processor"})


class MuseGlimmerRenderer(MuseSparkRenderer):
    config_class = MuseGlimmerRendererConfig

    model_name = "Muse Glimmer"
    identity = (
        "You are an open source large language model trained by Meta "
        "Superintelligence Labs"
    )
    tool_call_instruction = (
        'You can invoke a function by writing a "<atem:function_calls>" block like '
        "the following:\n"
    )
    tool_use_constraints = (
        "\n\nTool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools "
        "in parallel, emit them across separate messages in the same assistant turn, one "
        "per message."
    )
    escape_tool_schemas = True
    html_escape_tool_arguments = False
    escaped_media_tags = ("<image>", "<video>")
    media_placeholders = {
        "image": IMAGE_STR,
        "input_image": IMAGE_STR,
        "image_url": IMAGE_STR,
        "video": "<|video|>",
        "input_video": "<|video|>",
        "video_url": "<|video|>",
    }
    unsupported_media = frozenset()

    def __init__(
        self,
        tokenizer: Any,
        config: MuseGlimmerRendererConfig | None = None,
    ) -> None:
        config = config or MuseGlimmerRendererConfig()
        super().__init__(
            tokenizer,
            reasoning_effort=config.reasoning_effort,
            cutoff_date=config.cutoff_date,
            current_date=config.current_date,
            vision_processor=(
                None
                if config.vision_processor is None
                else config.vision_processor.build()
            ),
        )

    def _render_tool_definitions(self, tools: list[dict[str, Any]]) -> str:
        for tool in tools:
            function = tool.get("function") or tool
            if tool.get("type") == "namespace" or function.get("defer_loading"):
                raise ValueError(
                    "The Muse Glimmer 1.5 renderer does not support namespace or "
                    "deferred (defer_loading) tools; got "
                    f"{tool.get('name') or function.get('name')!r}."
                )
        return super()._render_tool_definitions(tools)

    def _build_tool_message(
        self,
        message: dict[str, Any],
        all_messages: list[dict[str, Any]],
        index: int,
        block: Any,
    ) -> None:
        """A result with neither ``name`` nor ``tool_call_id`` (Search-R1's) takes the
        name of its call by position among the preceding assistant message's calls, as
        `bridge_to_next_turn` names results; the template raises there."""
        if not message.get("name") and not message.get("tool_call_id"):
            position = 0
            for previous in reversed(all_messages[:index]):
                if previous.get("role") != "tool":
                    calls = (
                        previous.get("tool_calls") or ()
                        if previous.get("role") == "assistant"
                        else ()
                    )
                    if position < len(calls):
                        message = {
                            **message,
                            "name": calls[position]["function"]["name"],
                        }
                    break
                position += 1
        super()._build_tool_message(message, all_messages, index, block)

    @staticmethod
    def _tool_name(message: dict[str, Any], messages: list[dict[str, Any]]) -> str:
        """As the template: the message's ``name``, else the name of the last call with
        its ``tool_call_id``, else the id itself."""
        if message.get("name"):
            return message["name"]
        call_id = message.get("tool_call_id")
        if not call_id:
            raise ValueError("tool message has no name and no matching tool_call_id")
        name = call_id
        for candidate in messages:
            for tool_call in candidate.get("tool_calls") or ():
                if tool_call.get("id") == call_id:
                    name = tool_call["function"]["name"]
        return name
