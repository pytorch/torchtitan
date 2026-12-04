"""Terminus 2, unchanged except that every earlier assistant turn it sends to the model carries a reasoning field.

K2-Horizon's chat template requires a thinking field on every assistant turn in the history. Without one it
raises "Assistant message is missing a thinking field", which vLLM returns as HTTP 400 and Terminus records
as a BadRequestError, ending the trial. Harbor 0.27.0 leaves the field off in three places:
  - harbor/llms/chat.py:114: with interleaved_thinking it adds `reasoning_content` only when it is non-empty
    (15 trials in the first K2-Horizon run on 2026-12-03);
  - harbor/agents/terminus_2/terminus_2.py:1357: when a reply hits max_tokens, Terminus appends the truncated
    reply to the history itself (2 trials in K2-Horizon r1 on 2026-12-03, 2 of ~2,300 calls);
  - terminus_2.py:1135 and 1156: context summarization rebuilds the history from plain assistant turns.
A first version of this file patched only the first; this one adds `reasoning_content: ""` to any assistant
turn without it, on the way into every LLM call, which covers all three. The template accepts an empty
string, and it is the truthful value: no reasoning was produced, or none was kept, for that turn. Turns that
have reasoning are sent exactly as before, and nothing else about the agent changes.

Job config: agents: - import_path: terminus2_keep_empty_reasoning:Terminus2KeepEmptyReasoning (run.sh puts this folder on PYTHONPATH)
"""

import harbor.agents.terminus_2.terminus_2 as _terminus_2


def with_reasoning_field(messages):
    """The history, with `reasoning_content: ""` on assistant turns that have none. Does not modify the input."""
    return [
        {**m, "reasoning_content": ""}
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("reasoning_content") is None
        else m
        for m in messages
    ]


class Terminus2KeepEmptyReasoning(_terminus_2.Terminus2):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # One LLM object serves the agent's Chat (built from self._llm in run()) and the summarization
        # subagents (self._llm.call), so wrapping its call covers every request the agent makes.
        call = self._llm.call

        async def call_with_reasoning_field(*a, **kw):
            if "message_history" in kw:
                kw["message_history"] = with_reasoning_field(kw["message_history"])
            elif len(a) > 1:
                a = (a[0], with_reasoning_field(a[1]), *a[2:])
            return await call(*a, **kw)

        self._llm.call = call_with_reasoning_field
