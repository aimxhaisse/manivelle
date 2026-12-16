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
    """A tool invocation requested by the model.

    `intent` is filled in by the agent after the call is assembled: the tool's
    own one-line description of what it is doing and why, plus the argument it
    acts on. It travels with the call to the UI (which shows it instead of the
    raw trace) and into the session log (see `Agent._assistant_entry`).
    """

    id: str
    name: str
    arguments: str = ""  # raw JSON string, as sent by the provider (may stream in fragments)
    intent: Intent | None = None

    @property
    def parsed(self) -> dict[str, Any]:
        try:
            value = json.loads(self.arguments or "{}")
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    def to_dict(self) -> dict[str, Any]:
        data = {"id": self.id, "name": self.name, "arguments": self.arguments}
        if self.intent is not None:
            data["intent"] = self.intent.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        """A stored (or streamed) call, its intent included when there is one."""
        intent = data.get("intent")
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or ""),
            arguments=str(data.get("arguments") or ""),
            intent=Intent.from_dict(intent) if isinstance(intent, dict) else None,
        )


@dataclass(frozen=True, slots=True)
class Intent:
    """A tool's account of one call, in the shape the display wants.

    `what` is the point, in the tool's own words ("read a file"), `where` the
    argument that carries it ("args.path"), `value` that argument's content.
    A tool declares the first two (`Tool.intent`); the agent fills in `value`
    from the arguments of each call, so one declaration covers every use.
    Frozen, because the same declaration is shared by every call.
    """

    what: str = ""
    where: str = ""
    value: str = ""

    @property
    def field(self) -> str:
        """The argument `where` names, without its `args.` prefix ("")."""
        return self.where[len("args.") :] if self.where.startswith("args.") else ""

    def to_dict(self) -> dict[str, str]:
        return {"what": self.what, "where": self.where, "value": self.value}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Intent:
        return cls(
            what=str(data.get("what") or ""),
            where=str(data.get("where") or ""),
            value=str(data.get("value") or ""),
        )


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


class ToolError(TypeError):
    """A tool is not shaped the way the harness needs it to be.

    Raised when a tool is registered without declaring its `intent` — the
    one line the transcript and the session log show for its calls. A
    `TypeError`, so a plugin that hands over something that is not a usable
    tool fails as that, and not as a silent fallback.
    """


class ToolBlocked(Exception):
    """Raise inside a `tool_call` hook to block the tool call."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
