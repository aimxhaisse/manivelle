"""The agent: coordinates the model, tools, sessions, and plugin hooks.

Loop per user message:
  1. append the message to the session
  2. request a streamed assistant response (system prompt + branch + tools),
     retrying transient failures and empty answers within a bounded policy
  3. record it; if it contains tool calls, run each and record results
  4. repeat while tool calls exist, otherwise the turn is done

Contents: `Agent` (the loop above, plus tool registration and the two plugin
hooks — `tool_call`, which may veto or replace a call, and `tool_result`),
`Stats` (token accounting — it mirrors itself into the session so a resumed run
reports its history), the context-window compaction that summarizes old history
in place, and `DEFAULT_SYSTEM`, extended at startup with any `AGENT.md` or
`AGENTS.md` found in the working directory.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .provider import Provider, ProviderError
from .retry import RetryPolicy
from .sandbox import Sandbox
from .session import Session, SessionError, find_session
from .tools import DEFAULT_TOOLS, Tool, ToolContext
from .types import (
    Compacted,
    Delta,
    Error,
    Event,
    ReasoningDelta,
    RetryScheduled,
    TextDelta,
    ToolBlocked,
    ToolCall,
    ToolCallDelta,
    ToolError,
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

ContextFileNames = ("AGENT.md", "AGENTS.md")

# Plugin hook signatures. Handlers are async callables.
ToolCallHook = Callable[[ToolCall], Awaitable[str | None]]  # str short-circuits the call
ToolResultHook = Callable[[ToolCall, str], Awaitable[None]]


@dataclass(slots=True)
class Stats:
    """Token/turn accounting for the run.

    Counters are mirrored into the session document (`to_dict`/`from_dict`),
    so a restored session reports what its earlier requests cost.
    """

    prompt_tokens: int = 0  # billed input: every request's total, cache included
    completion_tokens: int = 0
    context_tokens: int = 0  # prompt size of the most recent request
    turns: int = 0
    tool_calls: int = 0
    cached_tokens: int = 0  # of prompt_tokens, the part served from the cache

    def reset(self) -> None:
        """Forget everything (used when starting a new session)."""
        self.prompt_tokens = self.completion_tokens = self.context_tokens = 0
        self.cached_tokens = 0
        self.turns = self.tool_calls = 0

    def to_dict(self) -> dict[str, int]:
        """The session's share of the accounting (what is worth persisting)."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
        }

    def from_dict(self, data: dict[str, Any]) -> None:
        """Restore the persisted counters (anything missing stays at 0)."""
        self.reset()
        for name in ("prompt_tokens", "completion_tokens", "cached_tokens", "turns", "tool_calls"):
            with suppress(TypeError, ValueError):
                setattr(self, name, int(data.get(name) or 0))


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
        sandbox: bool = True,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.provider = provider
        self.retry = retry if retry is not None else RetryPolicy()
        self.cwd = cwd or Path.cwd()
        self._sessions_dir = self.cwd / ".manivelle" / "sessions"
        self.session = session or Session.create(self._sessions_dir)
        self.stats = Stats()
        self.context_window = context_window
        self.compact_at = compact_at
        self.compact_keep = compact_keep
        self.ctx = ToolContext(self.cwd, Sandbox(self.cwd, writable=self.cwd if sandbox else None))
        # The system prompt is built after the sandbox: what it has to say about the
        # mount view depends on whether there is one.
        self.system = self._build_system(system)
        self.tools: dict[str, Tool[Any]] = {}
        self._stats_dirty = False  # accounting changed since the last write? (see remember)
        self._hooks: dict[str, list[Callable[..., Any]]] = defaultdict(list)
        for tool in tools if tools is not None else DEFAULT_TOOLS:
            self.register_tool(tool)
        self.adopt_session(self.session, restore_stats=True)

    def register_tool(self, tool: Tool[Any]) -> None:
        """Add a tool. Every path a tool arrives by goes through here — the
        built-ins, the `tools=` argument, and plugins — so the one rule about
        tools is kept in one place: it has to be able to show what it is doing.
        """
        if not tool.intent.what.strip() and not tool.asks_for_an_account():
            raise ToolError(
                f"{type(tool).__name__} cannot say what a call of it is for: ask the model for the "
                "line (`intent: IntentArg` on its argument model) or declare one "
                "(`intent = Intent(what=...)`)"
            )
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

    def prompts(self) -> list[str]:
        """The prompts of the session in hand, most recent last.

        The log is the history: what a restored session was asked is what a
        resumed run can recall (see `PromptHistory`, which both the TUI and the
        line REPL seed from this, so arrowing back reaches the whole
        conversation and not just what this process typed).
        """
        return self.session.prompts()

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
            try:
                async for event in self._maybe_compact():
                    yield event
            except (ProviderError, OSError) as exc:
                self.remember()
                yield Error(str(exc) or type(exc).__name__)
                return
            messages = [{"role": "system", "content": self.system}, *self.session.messages()]
            content = ""
            reasoning = ""
            calls: dict[int, ToolCall] = {}
            usage_seen = False
            try:
                async for item in self._stream_with_retry(messages, self._tool_specs(), count_turn=True):
                    if isinstance(item, RetryScheduled):
                        # A failed attempt may already have streamed deltas. Start
                        # the next attempt with fresh accumulators; the UI closes
                        # its partial block when it receives this event.
                        content = ""
                        reasoning = ""
                        calls = {}
                        usage_seen = False
                        yield item
                        continue
                    delta = item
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
                self.remember()
                yield Error(str(exc) or type(exc).__name__)
                return
            if not usage_seen:  # provider gave no usage: estimate context size
                self.stats.context_tokens = len(json.dumps(messages)) // 4
            self.remember()  # this request's tokens are part of the session now
            self.session.append(self._assistant_entry(content, calls, reasoning))
            if not calls:
                yield TurnDone()
                return
            self.stats.tool_calls += len(calls)
            for call in calls.values():
                result = await self._run_tool(call)  # which is where the call gets its account
                self._account_logged(call)
                yield ToolStarted(call)
                yield ToolFinished(call, result)
                self.session.append({"role": "tool", "tool_call_id": call.id, "content": result})

    async def _stream_with_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        count_turn: bool = False,
        empty_is_error: bool = True,
    ) -> AsyncIterator[Delta | RetryScheduled]:
        """Stream one logical request, repeating transient failed attempts.

        Deltas are yielded as they arrive, so this does not sacrifice streaming.
        A ``RetryScheduled`` item marks an attempt boundary: callers must discard
        that attempt's accumulated output before consuming the next deltas.
        """
        max_retries = self.retry.max_retries if self.retry.enabled else 0
        for attempt in range(max_retries + 1):
            if count_turn:
                self.stats.turns += 1
                self._stats_dirty = True
            answered = False
            try:
                async for delta in self.provider.stream(messages, tools):
                    if delta.text.strip() or delta.tool_call is not None:
                        answered = True
                    yield delta
                if empty_is_error and not answered:
                    raise ProviderError("model returned an empty response", retryable=True)
                return
            except (ProviderError, OSError) as exc:
                retryable = isinstance(exc, OSError) or (isinstance(exc, ProviderError) and exc.retryable)
                if attempt >= max_retries or not retryable:
                    raise
                retry_number = attempt + 1
                delay = self.retry.delay(retry_number, getattr(exc, "retry_after", None))
                self.remember()  # preserve usage and attempt accounting before sleeping
                yield RetryScheduled(
                    attempt=retry_number,
                    max_attempts=max_retries,
                    delay=delay,
                    message=str(exc) or type(exc).__name__,
                )
                await asyncio.sleep(delay)

    def _account_logged(self, call: ToolCall) -> None:
        """Put one call's account into the entry that logged it.

        The account is read out of the call's arguments when the tool runs, which
        is after the entry is written; without this the log would keep the
        arguments as sent and lose what the run said about them. `messages()`
        drops the field, so this is about the document alone.
        """
        if call.intent is None:
            return  # nothing said: the arguments stand for the call
        for entry in self.session.entries:
            for stored in entry.message.get("tool_calls") or []:
                if stored.get("id") == call.id:
                    stored["intent"] = call.intent.to_dict()
                    return

    def _tool_specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self.tools.values()]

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
        self.stats.context_tokens = usage.prompt_tokens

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
        """The assistant message as it goes into the log.

        Each call carries the account the model gave it, so the log can say what
        the run did without the tool output; the arguments stay, because they
        are the record of what was actually asked for.
        """
        return {
            "role": "assistant",
            "content": content or None,
            "tool_calls": [c.to_dict() for c in calls.values()] or None,
            "reasoning": reasoning or None,  # logged for the transcript, never sent back
        }

    async def _maybe_compact(self) -> AsyncIterator[Compacted | RetryScheduled]:
        """Yield compaction events when the context grows past its threshold.

        The window is the live view (`session.messages()`, which collapses
        everything before the newest summary), so the cut is measured against
        what the model would actually be sent. Nothing is summarized twice: the
        existing summary is carried into the new one rather than re-fed as if it
        were more conversation. Transient compaction requests use the same retry
        policy, but an empty summary still leaves the history untouched.
        """
        if not self.context_window or self.stats.context_tokens < self.context_window * self.compact_at:
            return
        messages = self.session.messages()
        if len(messages) <= self.compact_keep:
            return
        old = messages[: -self.compact_keep]
        # `messages()` leads with the newest summary. Label it, so the model
        # reads it as prior context rather than as conversation to summarize
        # again — otherwise every compaction re-summarizes the last summary.
        lines = [f"{m['role']}: {m.get('content') or ''}" for m in old]
        if old and lines and old[0].get("role") == "user" and self.session.summary():
            lines[0] = f"[Already summarized] {lines[0].partition(': ')[2]}"
        transcript = "\n".join(lines)
        summary = ""
        async for item in self._stream_with_retry(
            [
                {"role": "system", "content": COMPACTION_PROMPT},
                {"role": "user", "content": transcript},
            ],
            [],
            empty_is_error=False,
        ):
            if isinstance(item, RetryScheduled):
                summary = ""  # discard any partial summary from the failed attempt
                yield item
                continue
            if item.usage is not None:
                self._record_usage(item.usage)
            summary += item.text
        summary = summary.strip()
        if not summary:  # an empty summary would replace real history with nothing
            return
        self.session.append({"role": "summary", "content": summary})
        self.stats.context_tokens = 0  # re-measured on the next request
        self.remember()
        yield Compacted(summary)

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
        parts = [base, self.ctx.sandbox.note()]
        for name in ContextFileNames:
            context_file = self.cwd / name
            if context_file.is_file():
                parts.append(f"# {name}\n\n{context_file.read_text(errors='replace')}")
        return "\n\n".join(part for part in parts if part)
