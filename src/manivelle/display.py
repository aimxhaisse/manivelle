"""The display helpers that the plain modes and the TUI share.

Print mode, the line REPL, and the full-screen app all run the same agent and
have to show the same things: the run's stats, the one line a tool call gets,
how much of a tool's output to draw, the list of stored sessions, the answer to
a `/command`. The two plain modes print that text to a terminal and the TUI
mounts it in a widget, so the text is decided here once and the widget is only
a way of drawing it.

Nothing in this module imports Textual. That is the point: print mode
(`manivelle "fix the test"`), `--list`, and the line REPL are all plain
terminal, and none of them should have to pay for the full-screen app. The
colours here are Rich's, which is a text library, not a UI framework.

Contents: `Spinner` (the braille spinner on stderr, for the modes that have no
header to animate), the run stats (`stats_text`, `stats_parts`, `ctx_meter`),
the transcript's tool-call text (`format_call`, `account_of`, `details_of`,
`result_lines`, `is_error_result`), `print_sessions` for `--list`,
`resume_latest` for the `/resume` default, `PromptHistory` (the recall buffer
both REPLs share, seeded from the session), `run_command` for `/commands`, and
the `HELP` text both modes show.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import replace
from itertools import count
from pathlib import Path
from typing import Any

from rich.text import Text

from .agent import Agent
from .session import Session, SessionError, latest_session, list_sessions
from .tools import ACCOUNT_FIELD, one_line
from .types import Intent, RetryScheduled, ToolCall

MAX_RESULT_LINES = 50  # the default preview of a tool output, before the "… more" marker
METER_WIDTH = 10  # cells of the context meter's bar
METER_FULL, METER_EMPTY = "█", "░"  # filled and unfilled meter cells
METER_STOPS = ((0.0, "#3ec46d"), (0.5, "#d8bd3a"), (1.0, "#e0492f"))  # green → yellow → red

HELP = """/help    show this help
/tools   list registered tools
/new     start a fresh session
/resume [id]   pick up a stored session (default: the latest)
/exit    quit (also ctrl+d)"""


class Spinner:
    """A tiny braille spinner on stderr; stops itself on the first agent event.

    Used by print mode and the line REPL; the full-screen TUI animates its
    own spinner in the header instead.
    """

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str = "thinking") -> None:
        self.label = label
        self._task: asyncio.Task[None] | None = None
        self._active = False

    async def start(self) -> None:
        if not sys.stderr.isatty():
            return
        self._active = True
        self._task = asyncio.create_task(self._spin())

    async def _spin(self) -> None:
        for i in count():
            if not self._active:
                return
            sys.stderr.write(f"\r\x1b[2m{self.FRAMES[i % len(self.FRAMES)]} {self.label}\x1b[0m")
            sys.stderr.flush()
            await asyncio.sleep(0.1)

    async def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        sys.stderr.write("\r\x1b[K")
        sys.stderr.flush()


def _fmt_tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def _mix(a: str, b: str, t: float) -> str:
    """Blend two hex colours, `t` of the way from `a` to `b`."""
    ca = tuple(int(a[i : i + 2], 16) for i in (1, 3, 5))
    cb = tuple(int(b[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb, strict=True))


def _meter_colour(fraction: float) -> str:
    """The ramp's colour at `fraction` of the window — green while it is empty,
    red once it is full, blended between two neighbouring stops."""
    fraction = min(max(fraction, 0.0), 1.0)
    for (lo, low), (hi, high) in zip(METER_STOPS, METER_STOPS[1:], strict=True):
        if fraction <= hi:
            return _mix(low, high, 0.0 if hi == lo else (fraction - lo) / (hi - lo))
    return METER_STOPS[-1][1]


def ctx_meter(agent: Agent) -> Text:
    """The context window as a bar, `METER_WIDTH` cells filling green to red,
    with the percentage behind it. No window to fill against: just the label."""
    out = Text()
    if not agent.context_window:
        out.append("ctx off", style="dim")
        return out
    fraction = min(max(agent.stats.context_tokens / agent.context_window, 0.0), 1.0)
    filled = round(fraction * METER_WIDTH) or bool(fraction)  # any context at all gets a cell
    out.append("ctx ", style="dim")
    for i in range(METER_WIDTH):
        out.append(METER_FULL if i < filled else METER_EMPTY, style=_meter_colour((i + 1) / METER_WIDTH) if i < filled else "grey37")
    out.append(f" {100 * fraction:.0f}%", style="bold")
    return out


def stats_parts(agent: Agent) -> tuple[str, str]:
    """The stats line as the text on either side of the context meter — the
    header styles the meter, print mode joins the line plain."""
    s = agent.stats
    return (
        f"↑ {_fmt_tokens(s.prompt_tokens)}  ↓ {_fmt_tokens(s.completion_tokens)}  ·  ",
        f"·  {s.turns} turns  ·  {s.tool_calls} tools",
    )


def sandbox_note(agent: Agent) -> str:
    """Whether the process is running under bubblewrap, for the headers to show.

    Worth a word where it is visible: the mode decides what a command can write,
    and a model that keeps tripping over a read-only path deserves a user who can
    see why.
    """
    return "sandbox" if agent.ctx.sandbox.enabled else ""


def stats_text(agent: Agent, plain: bool = False) -> str:
    """One line of run stats, for print mode and the tests. `plain` (the
    default) draws the context window as a percentage rather than a bar."""
    s = agent.stats
    before, after = stats_parts(agent)
    if plain:
        meter = f"ctx {f'{100 * s.context_tokens / agent.context_window:.0f}%' if agent.context_window else 'off'}"
    else:
        meter = ctx_meter(agent).plain
    return f"{before}{meter}  {after}"


class PromptHistory:
    """Submitted prompts, most recent last — the buffer the arrow keys walk.

    Seeded from the session's own log (`Agent.prompts`), so history is a property
    of the conversation rather than of the process: `--continue`, `/resume`, or a
    plain relaunch recalls what was asked before, not only what this run typed.
    The TUI keeps one per app; the line REPL's is readline's own, seeded the same way.

    `index` counts from the end: -1 is the live draft (nothing recalled).
    `draft` remembers what was typed when navigation began, so walking back
    down restores it.
    """

    def __init__(self, entries: list[str] | None = None) -> None:
        self.entries: list[str] = list(entries or [])
        self.index = -1
        self.draft = ""

    def seed(self, entries: list[str]) -> None:
        """Load the log's prompts (a session was adopted: this run's buffer is not its own)."""
        self.entries = list(entries)
        self.index = -1
        self.draft = ""

    def add(self, text: str) -> None:
        """Record a prompt (ignores empties and immediate repeats)."""
        if text and (not self.entries or self.entries[-1] != text):
            self.entries.append(text)
            self.index = -1

    def prev(self, draft: str = "") -> str | None:
        """Step one back in history; returns the entry, or None when there is
        nothing to recall (an empty history, or the oldest entry already up).

        `draft` is what is in the box when the walk begins, remembered so the
        last `next` puts it back.
        """
        if not self.entries:
            return None
        if self.index == -1:
            self.draft = draft
            self.index = len(self.entries) - 1
        elif self.index > 0:
            self.index -= 1
        return self.entries[self.index]

    def next(self, current: str = "") -> str | None:
        """Step one forward; returns the entry, or the live prompt when the walk
        runs out. `current` is the box as it stands, so pressing `down` on a
        fresh prompt (nothing recalled yet) hands back what was there to edit.
        """
        if self.index == -1:
            return current
        self.index += 1
        if self.index == len(self.entries):
            self.index = -1
            return self.draft
        return self.entries[self.index]


def print_sessions(directory: Path) -> None:
    """`manivelle --list`: stored sessions, most recent first, one line each."""
    infos = list_sessions(directory)
    if not infos:
        print("no sessions", file=sys.stderr)
        return
    for info in infos:
        print(f"{info.id[:12]}  {info.when()}  {info.model or '?'}  {info.entries} entries  {info.title}")


def resume_latest(agent: Agent) -> Session:
    """Switch to the most recently written session (the `/resume` default)."""
    session = latest_session(agent.cwd / ".manivelle" / "sessions")
    if session is None:
        raise SessionError("no sessions to resume")
    return agent.adopt_session(session)


def format_retry(event: RetryScheduled) -> str:
    """One line describing a scheduled model-request retry."""
    detail = one_line(event.message)
    suffix = f": {detail}" if detail else ""
    return f"retry {event.attempt}/{event.max_attempts} in {event.delay:g}s{suffix}"


def format_call(call: ToolCall) -> str:
    """A tool call as the one line it gets in the transcript: `· what · value`.

    That line is the account of the call — the model's own words, read out of the
    call's arguments — so the arguments are never dumped here. An argument block
    is the block's business (`Block._tool_renderable`), and it stays out of the
    account itself.
    """
    line = account_of(call).line()
    return f"· {one_line(line)}" if line else ""


def account_of(call: ToolCall) -> Intent:
    """The account of a call: the one attached to it, or the one in its arguments.

    The account travels in the call's arguments, so a call whose tool the run
    does not have (an unknown name, a replayed log) still has its line — and a
    failed call is exactly when it matters.
    """
    account = call.intent or Intent.from_dict(call.parsed.get(ACCOUNT_FIELD) or {})
    if call.intent is not None or not account.what.strip():
        return account  # the run filled this one in, or there is nothing to read
    return replace(account, value=one_line(str(call.parsed.get(account.field) or "")))


def details_of(call: ToolCall, tools: dict[str, Any]) -> list[str]:
    """What a call was given, one line per argument, the account left out."""
    if tool := tools.get(call.name):
        return tool.details(call)
    return [f"{key}={one_line(value)}" for key, value in call.parsed.items() if key != ACCOUNT_FIELD]


def result_lines(result: str, limit: int = MAX_RESULT_LINES) -> list[str]:
    """Tool output for display: one line per source line, up to `limit` of them.

    Past the limit the last row says how many are left behind, so the cut is
    never silent. `limit` is the caller's: a folded tool block shows a preview,
    an opened one asks for the lot.
    """
    lines = result.splitlines() or ["(no output)"]
    if len(lines) <= limit:
        return lines
    return [*lines[:limit], f"… {len(lines) - limit} more lines"]


def is_error_result(result: str) -> bool:
    return result.startswith(("Error", "Blocked", "Exit code"))


async def run_command(agent: Agent, emit: Callable[[str], Awaitable[None]], text: str) -> bool:
    """Run a /command. Returns False when the REPL should exit.

    `emit` takes the answer whole, lines included: a command has one answer,
    and the TUI draws it as one block (`/help` as five would be five panels).

    `/resume` is not here, because it is about the transcript rather than the
    agent: it means rebuilding the blocks from another document
    (`ManivelleApp._resume`).
    """
    command = text.partition(" ")[0]
    if command in ("/exit", "/quit"):
        return False
    if command == "/help":
        await emit(HELP)
    elif command == "/tools":
        await emit("\n".join(f"{name}: {tool.description}" for name, tool in agent.tools.items()))
    elif command == "/new":
        agent.new_session()
        await emit(f"new session {agent.session.id[:12]}: {agent.session.path}")
    else:
        await emit(f"unknown command {command}; try /help")
    return True

