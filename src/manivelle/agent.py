"""The agent: coordinates the model, tools, sessions, and plugin hooks.

Loop per user message:
  1. append the message to the session
  2. request a streamed assistant response (system prompt + branch + tools)
  3. record it; if it contains tool calls, run each and record results
  4. repeat while tool calls exist, otherwise the turn is done

Contents: `Agent` (the loop above, plus tool registration and the two plugin
hooks — `tool_call`, which may veto or replace a call, and `tool_result`),
`Stats` (token and throughput accounting, measured over model-request time
only), the context-window compaction that summarizes old history in place,
and `DEFAULT_SYSTEM`, extended at startup with any `PI.md`/`AGENT.md` found
in the working directory.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .provider import Provider, ProviderError
from .session import Session
from .tools import DEFAULT_TOOLS, Tool, ToolContext
from .types import (
    Compacted,
    Error,
    Event,
    ReasoningDelta,
    TextDelta,
    ToolBlocked,
    ToolCall,
    ToolCallDelta,
    ToolFinished,
    ToolStarted,
    TurnDone,
    Usage,
)

DEFAULT_SYSTEM = """\
You are manivelle, a minimal coding agent running in a terminal.
Work directly: use tools to inspect and change files, run commands, and
verify your work. Prefer small, surgical edits. When done, summarize briefly.
"""

ContextFileNames = ("PI.md", "AGENT.md")

# Plugin hook signatures. Handlers are async callables.
ToolCallHook = Callable[[ToolCall], Awaitable[str | None]]  # str short-circuits the call
ToolResultHook = Callable[[ToolCall, str], Awaitable[None]]


@dataclass(slots=True)
class Stats:
    """Token/turn accounting for the run.

    Rates are measured over model-request time only (the time spent streaming
    from the provider); idle time while waiting for the user does not count.
    """

    prompt_tokens: int = 0  # billed input: every request's total, cache included
    completion_tokens: int = 0
    context_tokens: int = 0  # prompt size of the most recent request
    turns: int = 0
    tool_calls: int = 0
    cached_tokens: int = 0  # of prompt_tokens, the part served from the cache
    request_seconds: float = 0.0  # duration of the most recent request
    request_in_tps: float = 0.0  # prompt tokens/s of the most recent request
    request_out_tps: float = 0.0  # completion tokens/s of the most recent request
    # Per-request token counts: the rates above are per-request, the averages
    # below are cumulative over all requests of the session.
    prompt_tokens_since_last: int = 0
    completion_tokens_since_last: int = 0
    elapsed: float = 0.0  # total model-request time this session

    def reset(self) -> None:
        """Forget everything (used when starting a new session)."""
        self.prompt_tokens = self.completion_tokens = self.context_tokens = 0
        self.cached_tokens = 0
        self.prompt_tokens_since_last = self.completion_tokens_since_last = 0
        self.turns = self.tool_calls = 0
        self.request_seconds = self.request_in_tps = self.request_out_tps = self.elapsed = 0.0

    @property
    def avg_in_tps(self) -> float:
        """Session average input tokens/s."""
        return self.prompt_tokens / self.elapsed if self.elapsed else 0.0

    @property
    def avg_out_tps(self) -> float:
        """Session average output tokens/s."""
        return self.completion_tokens / self.elapsed if self.elapsed else 0.0


def _cache_tokens(usage: Usage) -> int:
    """Cached prompt tokens from a usage report, or 0 when the endpoint says nothing."""
    candidates = [usage.reported_cache_tokens, usage.cached_prompt_tokens]
    return max((c for c in candidates if c), default=0)


COMPACTION_PROMPT = (
    "Summarize the conversation so far. Preserve: the task, decisions made, "
    "file paths touched, command outputs that matter, and pending work. "
    "Be concise; this summary replaces the original messages."
)


class Agent:
    def __init__(
        self,
        provider: Provider,
        *,
        cwd: Path | None = None,
        session: Session | None = None,
        system: str = DEFAULT_SYSTEM,
        tools: list[Tool[Any]] | None = None,
        context_window: int = 400_000,
        compact_at: float = 0.85,
        compact_keep: int = 6,
    ) -> None:
        self.provider = provider
        self.cwd = cwd or Path.cwd()
        self.session = session or Session.create(self.cwd / ".manivelle" / "sessions")
        # Stats belong to this process, so a resumed session starts counting fresh.
        self.stats = Stats()
        self.system = self._build_system(system)
        self.context_window = context_window
        self.compact_at = compact_at
        self.compact_keep = compact_keep
        self.ctx = ToolContext(self.cwd)
        self.tools: dict[str, Tool[Any]] = {}
        self._request_started = time.perf_counter()  # set per model request (see _begin_request)
        self.show_cache_share = True  # show the cached share of input tokens in the UI
        self._hooks: dict[str, list[Callable[..., Any]]] = defaultdict(list)
        for tool in tools if tools is not None else DEFAULT_TOOLS:
            self.register_tool(tool)

    def register_tool(self, tool: Tool[Any]) -> None:
        self.tools[tool.name] = tool

    def new_session(self) -> None:
        """Start a fresh session: new JSONL log, reset stats."""
        self.session = Session.create(self.cwd / ".manivelle" / "sessions")
        self.stats.reset()  # fresh conversation: fresh counters and rates

    def on(self, event: str, handler: Callable[..., Any]) -> None:
        """Subscribe to a hook: "tool_call" or "tool_result" (see module docs)."""
        if event not in ("tool_call", "tool_result"):
            raise ValueError(f"unknown hook: {event!r}")
        self._hooks[event].append(handler)

    async def _emit_tool_call(self, call: ToolCall) -> str | None:
        """Run tool_call hooks. Returns a short-circuit result, or None."""
        for handler in self._hooks["tool_call"]:
            try:
                replacement = await handler(call)
            except ToolBlocked as blocked:
                return f"Blocked by policy: {blocked.reason}"
            if replacement is not None:
                return replacement
        return None

    async def chat(self, text: str) -> AsyncIterator[Event]:
        self.session.append({"role": "user", "content": text})
        while True:
            if summary := await self._maybe_compact():
                yield Compacted(summary)
            messages = [{"role": "system", "content": self.system}, *self.session.messages()]
            content = ""
            reasoning = ""
            calls: dict[int, ToolCall] = {}
            self.stats.turns += 1
            usage_seen = False
            self._begin_request()
            try:
                async for delta in self.provider.stream(messages, self._tool_specs()):
                    if delta.text:
                        content += delta.text
                        yield TextDelta(delta.text)
                    if delta.reasoning:
                        reasoning += delta.reasoning
                        yield ReasoningDelta(delta.reasoning)
                    if delta.usage is not None:
                        usage_seen = True
                        self._record_usage(delta.usage)
                    if delta.tool_call is not None:
                        self._apply_fragment(calls, delta.tool_call)
            except (ProviderError, OSError) as exc:
                self._measure_request()
                yield Error(str(exc))
                return
            self._measure_request()
            if not usage_seen:  # provider gave no usage: estimate context size
                self.stats.context_tokens = len(json.dumps(messages)) // 4
            self.session.append(self._assistant_entry(content, calls, reasoning))
            if not calls:
                yield TurnDone()
                return
            self.stats.tool_calls += len(calls)
            for call in calls.values():
                yield ToolStarted(call)
                result = await self._run_tool(call)
                yield ToolFinished(call, result)
                self.session.append({"role": "tool", "tool_call_id": call.id, "content": result})

    def _tool_specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self.tools.values()]

    def _begin_request(self) -> None:
        """Mark the start of a model request: reset the per-request counters."""
        self._request_started = time.perf_counter()
        self.stats.prompt_tokens_since_last = 0
        self.stats.completion_tokens_since_last = 0

    def _record_usage(self, usage: Usage) -> None:
        """Add one request's usage to the totals.

        Every request re-sends the whole context, so prompt tokens legitimately
        grow super-linearly; `cached_tokens` splits off the part the endpoint
        served from its prompt cache. Endpoints disagree on whether cached
        tokens are already inside `prompt_tokens`: a cache figure larger than
        the reported total must be an extra (add it), anything smaller is a
        subset (count it once) — either way the total never double-counts.
        """
        cache = _cache_tokens(usage)
        prompt_tokens = usage.prompt_tokens + cache if cache > usage.prompt_tokens else usage.prompt_tokens
        self.stats.cached_tokens += cache
        self.stats.prompt_tokens += prompt_tokens
        self.stats.completion_tokens += usage.completion_tokens
        self.stats.prompt_tokens_since_last += prompt_tokens
        self.stats.completion_tokens_since_last += usage.completion_tokens
        self.stats.context_tokens = usage.prompt_tokens

    def _measure_request(self) -> None:
        """Record how long the request took and the rates it produced.

        Rates come from the usage the provider reported; a provider that sends
        none leaves the rate at 0 (tokens are still counted, context estimated).
        """
        seconds = time.perf_counter() - self._request_started
        self.stats.request_seconds = seconds
        self.stats.request_in_tps = self.stats.prompt_tokens_since_last / seconds if seconds > 0 else 0.0
        self.stats.request_out_tps = self.stats.completion_tokens_since_last / seconds if seconds > 0 else 0.0
        self.stats.elapsed += seconds

    @staticmethod
    def _apply_fragment(calls: dict[int, ToolCall], fragment: ToolCallDelta) -> None:
        """Merge one streamed tool-call fragment into the call being assembled."""
        call = calls.setdefault(
            fragment.index, ToolCall(id=fragment.id or f"call_{fragment.index}", name=fragment.name or "")
        )
        if fragment.id:
            call.id = fragment.id
        if fragment.name:
            call.name = fragment.name
        if fragment.arguments:
            call.arguments += fragment.arguments

    @staticmethod
    def _assistant_entry(content: str, calls: dict[int, ToolCall], reasoning: str = "") -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": content or None,
            "tool_calls": [c.to_dict() for c in calls.values()] or None,
            "reasoning": reasoning or None,  # logged for the transcript, never sent back
        }

    async def _maybe_compact(self) -> str | None:
        """Summarize old history when the context grows past compact_at * window."""
        if not self.context_window or self.stats.context_tokens < self.context_window * self.compact_at:
            return None
        messages = self.session.messages()
        if len(messages) <= self.compact_keep:
            return None
        old, recent = messages[: -self.compact_keep], messages[-self.compact_keep :]
        transcript = "\n".join(f"{m['role']}: {m.get('content') or ''}" for m in old)
        summary = ""
        self._begin_request()
        async for delta in self.provider.stream(
            [
                {"role": "system", "content": COMPACTION_PROMPT},
                {"role": "user", "content": transcript},
            ],
            [],
        ):
            if delta.usage is not None:
                self._record_usage(delta.usage)
            summary += delta.text
        self._measure_request()
        self.session.append({"role": "summary", "content": summary.strip()})
        self.stats.context_tokens = 0  # re-measured on the next request
        return summary.strip()

    async def _run_tool(self, call: ToolCall) -> str:
        if replacement := await self._emit_tool_call(call):
            return replacement
        tool = self.tools.get(call.name)
        if tool is None:
            available = ", ".join(self.tools) or "(none)"
            return f"Error: unknown tool {call.name!r}. Available: {available}"
        try:
            result = await tool.execute(call, self.ctx)
        except Exception as exc:  # tool errors go back to the model, not the user
            result = f"Error: {type(exc).__name__}: {exc}"
        for handler in self._hooks["tool_result"]:
            await handler(call, result)
        return result

    def _build_system(self, base: str) -> str:
        parts = [base]
        for name in ContextFileNames:
            context_file = self.cwd / name
            if context_file.is_file():
                parts.append(f"# {name}\n\n{context_file.read_text(errors='replace')}")
        return "\n\n".join(parts)
