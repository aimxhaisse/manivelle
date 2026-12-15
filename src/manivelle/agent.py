"""The agent: coordinates the model, tools, sessions, and plugin hooks.

Loop per user message:
  1. append the message to the session
  2. request a streamed assistant response (system prompt + branch + tools)
  3. record it; if it contains tool calls, run each and record results
  4. repeat while tool calls exist, otherwise the turn is done

Contents: `Agent` (the loop above, plus tool registration and the two plugin
hooks — `tool_call`, which may veto or replace a call, and `tool_result`),
`Stats` (token and throughput accounting, measured over model-request time
only — it mirrors itself into the session so a resumed run reports its history),
the context-window compaction that summarizes old history in place, and
`DEFAULT_SYSTEM`, extended at startup with any `PI.md`/`AGENT.md` found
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
from .session import Session, SessionError, find_session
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
    Counters are mirrored into the session document (`to_dict`/`from_dict`), so
    a restored session reports what its earlier requests cost; the rates are
    re-measured and start fresh.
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

    def to_dict(self) -> dict[str, float]:
        """The session's share of the accounting (what is worth persisting)."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "elapsed": round(self.elapsed, 3),
        }

    def from_dict(self, data: dict[str, Any]) -> None:
        """Restore the persisted counters (anything missing stays at 0)."""
        self.reset()
        for name in ("prompt_tokens", "completion_tokens", "cached_tokens", "turns", "tool_calls"):
            try:
                setattr(self, name, int(data.get(name) or 0))
            except (TypeError, ValueError):
                pass
        try:
            self.elapsed = float(data.get("elapsed") or 0.0)
        except (TypeError, ValueError):
            pass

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
        self._sessions_dir = self.cwd / ".manivelle" / "sessions"
        self.session = session or Session.create(self._sessions_dir)
        self.stats = Stats()
        self.system = self._build_system(system)
        self.context_window = context_window
        self.compact_at = compact_at
        self.compact_keep = compact_keep
        self.ctx = ToolContext(self.cwd)
        self.tools: dict[str, Tool[Any]] = {}
        self._request_started = time.perf_counter()  # set per model request (see _begin_request)
        self._stats_dirty = False  # accounting changed since the last write? (see remember)
        self.show_cache_share = True  # show the cached share of input tokens in the UI
        self._hooks: dict[str, list[Callable[..., Any]]] = defaultdict(list)
        for tool in tools if tools is not None else DEFAULT_TOOLS:
            self.register_tool(tool)
        self.adopt_session(self.session, restore_stats=True)

    def register_tool(self, tool: Tool[Any]) -> None:
        self.tools[tool.name] = tool

    def adopt_session(self, session: Session, *, restore_stats: bool = True) -> Session:
        """Take over a session: stamp its metadata and load its accounting.

        Called for the initial session and whenever the run switches to another
        one (`new_session`, `--resume`, `--session`), so the document always
        describes the conversation it holds — which is what makes it restorable
        later. Returns the session, so it can be used inline.
        """
        self.session = session
        session.cwd = str(self.cwd)
        session.model = getattr(self.provider, "model", "") or session.model
        session.base_url = getattr(self.provider, "base_url", "") or session.base_url
        if restore_stats:
            self.stats.from_dict(session.stats)
        self._stats_dirty = False  # the document already holds these numbers
        return session

    def remember(self) -> bool:
        """Persist the run's accounting into the session document.

        Counters live in the same file as the log, so a restored session can
        report what its history cost. Only a change since the last write is
        saved (the log itself is written by `append`), which keeps a big
        session from being rewritten twice per request.
        """
        if not self._stats_dirty:
            return False
        self._stats_dirty = False
        self.session.stats = self.stats.to_dict()
        self.session.save()
        return True

    def new_session(self) -> Session:
        """Start a fresh session: new document, reset stats, repaired log behind us."""
        self.remember()  # the old document keeps its final numbers
        session = Session.create(self._sessions_dir)
        self.stats.reset()  # fresh conversation: fresh counters and rates
        self.adopt_session(session, restore_stats=False)
        return session

    def resume(self, needle: str) -> Session:
        """Switch to a stored session by id prefix (or path); repair its tail.

        The session in hand is written back first, so switching never loses the
        accounting or the entries it already holds. An unknown id is reported
        before anything is switched.
        """
        if not needle:
            raise SessionError("which session? pass an id prefix (see --list) or /resume <id>")
        session = find_session(self._sessions_dir, needle)
        if session is None:
            raise SessionError(f"no session matching {needle!r} in {self._sessions_dir}")
        self.remember()  # whatever we were doing stays on its own document
        self.adopt_session(session)
        session.repair()  # an interrupted turn must not leave dangling tool calls
        return session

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
            self.remember()  # this request's tokens are part of the session now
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
        self._stats_dirty = True  # the document's copy is stale until remember()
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
        self._stats_dirty = True  # the request took time: the totals moved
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
        self.remember()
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
