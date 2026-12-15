"""The data types that flow between the provider, the agent, and the UI.

Four groups, in the order data meets them:

  - tool calls: `ToolCall`, a model-requested invocation with raw JSON args;
  - provider deltas: `Delta` and its parts (`ToolCallDelta`, `Usage`) — one
    streamed chunk, carrying text, reasoning, a call fragment, or usage;
  - agent events: the `Event` union the UI consumes (`TextDelta`,
    `ReasoningDelta`, `ToolStarted`, `ToolFinished`, `Compacted`, `TurnDone`,
    `Error`), i.e. deltas plus the agent's own milestones;
  - hooks: `ToolBlocked`, raised by a `tool_call` hook to veto a call.

These are plain dataclasses with no behaviour beyond parsing and formatting
helpers, so they stay safe to pass around and to serialize into sessions.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any


def new_id() -> str:
    """Short unique id, used for sessions and tool calls."""
    return uuid.uuid4().hex[:12]


@dataclass(slots=True)
class ToolCall:
    """A tool invocation requested by the model."""

    id: str
    name: str
    arguments: str = ""  # raw JSON string, as sent by the provider (may stream in fragments)

    @property
    def parsed(self) -> dict[str, Any]:
        try:
            value = json.loads(self.arguments or "{}")
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass(slots=True)
class ToolCallDelta:
    """A fragment of a streamed tool call."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments: str | None = None


@dataclass(slots=True)
class Usage:
    """Token counts reported by the provider for one request.

    `prompt_tokens` is the request's total input size as the provider sees it.
    Cache fields are optional and endpoint-dependent: some endpoints include
    cached tokens inside `prompt_tokens` and report them again in
    `prompt_tokens_details`, others report cache *savings* separately. Both are
    kept so callers can pick the semantics they need (see Agent._record_usage).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int | None = None  # cached tokens, as an extra field
    reported_cache_tokens: int | None = None  # cache tokens as reported, whatever the convention


@dataclass(slots=True)
class Delta:
    """One streamed chunk from a provider: text, reasoning, a tool-call fragment, or usage."""

    text: str = ""
    reasoning: str = ""
    tool_call: ToolCallDelta | None = None
    usage: Usage | None = None


@dataclass(slots=True)
class TextDelta:
    """Assistant text as it streams in."""

    text: str


@dataclass(slots=True)
class ReasoningDelta:
    """The model's reasoning ("thinking") text, shown as a thoughts block.

    Display-only: it is streamed for the UI but never sent back to the model
    (reasoning is not part of the assistant message history).
    """

    text: str


@dataclass(slots=True)
class ToolStarted:
    """The agent is about to run a tool."""

    call: ToolCall


@dataclass(slots=True)
class ToolFinished:
    """A tool finished; `result` is the (possibly error) tool output."""

    call: ToolCall
    result: str


@dataclass(slots=True)
class TurnDone:
    """The agent finished its work for one user message."""


@dataclass(slots=True)
class Compacted:
    """Older history was summarized to keep the context small."""

    summary: str


@dataclass(slots=True)
class Error:
    """A fatal error during the run."""

    message: str


Event = TextDelta | ReasoningDelta | ToolStarted | ToolFinished | Compacted | TurnDone | Error


class ToolBlocked(Exception):
    """Raise inside a `tool_call` hook to block the tool call."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
