"""The full-screen TUI, on Textual.

A thin shell over the agent: a header with the run's stats, a transcript of
blocks (one widget per event kind — user message, thinking, tool call, model
output, notice — all sharing one look), and a `TextArea` prompt with
emacs-friendly keys. Wrapping, scrolling, selection, and the editor are all
stock Textual; the only real logic here is turning agent events into blocks.

A tool block shows what the model said the call was for (`format_call`), then
the arguments it was given — folded past `MAX_DETAIL_ROWS` until `enter` on an
empty prompt opens them (`ManivelleApp.action_unfold_arguments`) — and keeps
the output behind `ctrl+t` (`ManivelleApp.action_toggle_trace`), which flips
the whole transcript between the shape of the work and its details. Errors are
shown either way: a failed call is worth reading without asking.

Contents: `Spinner` (the non-TUI spinner, used by print mode and the line
REPL), the display helpers shared with line mode (`stats_text`, `ctx_meter`,
`format_call`, `details_of`, `account_of`, `result_lines`, `trace_notice`,
`print_sessions`, `run_command`),
`PromptHistory`, the widgets (`Transcript`, `Assistant`, `Block`,
`PromptArea`), `ManivelleApp`, and `SessionPicker` (the menu `--resume`
without an id opens).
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
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.css.query import NoMatches
from textual.geometry import Size
from textual.widgets import DataTable, Markdown, Static, TextArea
from textual.timer import Timer
from textual.worker import Worker

from .agent import Agent
from .session import Session, SessionError, SessionInfo, latest_session, list_sessions
from .tools import ACCOUNT_FIELD, one_line
from .types import Compacted, Error, Intent, ReasoningDelta, TextDelta, ToolCall, ToolFinished, ToolStarted, TurnDone

MAX_PROMPT_ROWS = 5  # the prompt box grows with content, up to this many rows
MAX_DETAIL_ROWS = 6  # an argument block shows this many before the rest is folded away
MAX_RESULT_LINES = 50  # tool output lines shown before the "… more" marker
SPINNER_FRAME_SECONDS = 0.15
METER_WIDTH = 10  # cells of the context meter in the header
METER_FULL, METER_EMPTY = "█", "░"  # filled and unfilled meter cells
METER_STOPS = ((0.0, "#3ec46d"), (0.5, "#d8bd3a"), (1.0, "#e0492f"))  # green → yellow → red

HELP = """/help    show this help
/tools   list registered tools
/new     start a fresh session
/resume [id]   pick up a stored session (default: the latest)
/trace   [on|off] show tool output, not just its one line
/exit    quit (also ctrl+d)"""

HINT = "enter send · ctrl+j newline · ctrl+p/ctrl+n history · ctrl+t trace · ctrl+c interrupt · ctrl+d quit"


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
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def _meter_colour(fraction: float) -> str:
    """The ramp's colour at `fraction` of the window — green while it is empty,
    red once it is full, blended between two neighbouring stops."""
    fraction = min(max(fraction, 0.0), 1.0)
    for (lo, low), (hi, high) in zip(METER_STOPS, METER_STOPS[1:]):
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


def trace_notice(on: bool) -> str:
    """What the trace toggle reports, so both REPLs say it the same way."""
    return f"tool trace {'on: output shown' if on else 'off: intents only'}"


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


def result_lines(result: str) -> list[str]:
    """Tool output for display: one line per source line, bounded."""
    lines = result.splitlines() or ["(no output)"]
    if len(lines) <= MAX_RESULT_LINES:
        return lines
    return [*lines[:MAX_RESULT_LINES], f"… {len(lines) - MAX_RESULT_LINES} more lines"]


def is_error_result(result: str) -> bool:
    return result.startswith(("Error", "Blocked", "Exit code"))


async def run_command(agent: Agent, emit: Callable[[str], Awaitable[None]], text: str) -> bool:
    """Run a /command. Returns False when the REPL should exit.

    Two commands are not here, because both are about the transcript rather
    than the agent: `/resume`, which means rebuilding the blocks from another
    document (`ManivelleApp._resume`), and `/trace`, which is a display flag
    (`ManivelleApp.action_toggle_trace`, and the line REPL's own `show_trace`).
    """
    command = text.partition(" ")[0]
    if command in ("/exit", "/quit"):
        return False
    if command == "/help":
        for line in HELP.splitlines():
            await emit(line)
    elif command == "/tools":
        for name, tool in agent.tools.items():
            await emit(f"{name}: {tool.description}")
    elif command == "/new":
        agent.new_session()
        await emit(f"new session {agent.session.id[:12]}: {agent.session.path}")
    else:
        await emit(f"unknown command {command}; try /help")
    return True


class PromptHistory:
    """Submitted prompts, most recent last.

    `index` counts from the end: -1 is the live draft (nothing recalled).
    `draft` remembers what was typed when navigation began, so walking back
    down restores it.
    """

    def __init__(self) -> None:
        self.entries: list[str] = []
        self.index = -1
        self.draft = ""

    def add(self, text: str) -> None:
        """Record a prompt (ignores empties and immediate repeats)."""
        if text and (not self.entries or self.entries[-1] != text):
            self.entries.append(text)
            self.index = -1

    def prev(self, draft: str = "") -> str | None:
        """Step one back in history; returns the entry (None = nothing to recall)."""
        if self.index == -1:
            if not self.entries:
                return None
            self.draft = draft
            self.index = len(self.entries) - 1
        elif self.index > 0:
            self.index -= 1
        else:
            return self.entries[self.index]
        return self.entries[self.index]

    def next(self) -> str | None:
        """Step one forward; returns the entry, or the saved draft when back
        on the live buffer."""
        if self.index == -1:
            return None
        self.index += 1
        if self.index == len(self.entries):
            self.index = -1
            return self.draft
        return self.entries[self.index]


class Transcript(VerticalScroll):
    """The transcript's scroller: follows the tail while output arrives.

    `anchor()` would be the textbook tail-follow, but it is buggy today:
    content shorter than the viewport drives `scroll_y` negative and pushes
    the first message to the bottom of the screen (Textualize/textual#6652),
    and wheeling back down never re-arms the follow (#6667). This is the
    same behaviour minus the bugs: the `virtual_size` reactive notices every
    growth of the content, and while the reader is at the bottom the view
    stays there; scrolling up lets go, and coming back down resumes.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._follow = True

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        self._follow = new_value >= self.max_scroll_y

    def watch_virtual_size(self, old_value: Size, new_value: Size) -> None:
        if self._follow:
            self.scroll_end(animate=False)


class Assistant(Markdown):
    """The model's output: streamed markdown, in one transcript block.

    Markdown paragraphs join soft-wrapped lines — right for prose, wrong for
    a transcript, where every line the model wrote should stay its own line.
    Two trailing spaces are markdown's standard hard break, so every
    *complete* line outside a code fence gets them. Fragments are buffered
    until their last line is complete, so a chunk boundary can never insert
    anything mid-line.
    """

    def __init__(self) -> None:
        super().__init__(classes="block assistant")
        self.text = ""  # the raw output so far
        self._pending = ""  # the fragment after the last newline, not yet parsed
        self._in_fence = False  # inside a code fence: lines go through untouched

    async def feed(self, fragment: str) -> None:
        """Append one streamed chunk (may split anywhere, even mid-line)."""
        self.text += fragment
        complete, _, self._pending = (self._pending + fragment).rpartition("\n")
        if complete:
            await self.append(self._harden(complete + "\n"))

    async def close(self) -> None:
        """Commit the final partial line: the block is done growing."""
        if self._pending:
            await self.append(self._harden(self._pending))
            self._pending = ""

    def _harden(self, text: str) -> str:
        """Add hard breaks to the complete lines of `text`, fences aside."""
        out: list[str] = []
        for line in text.split("\n"):
            if line.lstrip().startswith(("```", "~~~")):
                self._in_fence = not self._in_fence
                out.append(line)
            elif self._in_fence or not line:
                out.append(line)  # code and blank lines stay exactly as they are
            else:
                out.append(f"{line}  ")
        return "\n".join(out)


class Block(Static):
    """One transcript panel: a user message, thinking, a tool call, or a
    notice (model output is the `Assistant` widget).

    Every kind shares the same shape (a left border tinted by kind, see the
    app's CSS), so the eye sorts them at a glance. The source text is kept
    on the widget, so streaming updates are just `set(new_text)` + refresh.

    A tool block holds two things: `source`, what the tool returned, and the
    one line the block shows for it (`render` decides which, following the
    app's `trace`). Switching that line re-renders in place, so the toggle is
    live for the whole conversation, not just for what comes next.
    """

    def __init__(self, kind: str, source: str = "", call: ToolCall | None = None, trace: bool = False) -> None:
        super().__init__(classes=f"block {kind}")
        self.kind = kind
        self.source = source
        self.call = call  # tool blocks only: what was invoked
        self.trace = trace  # tool blocks only: the output, not just the one line
        self.arguments_folded = True  # ... and the arguments, on one line until asked

    def set(self, source: str) -> None:
        """Replace the block's content and re-render it."""
        self.source = source
        self.refresh()

    def set_trace(self, trace: bool) -> None:
        """Show the output or just the one line, without touching what was run."""
        if self.trace != trace:
            self.trace = trace
            self.refresh()

    def toggle_arguments(self) -> None:
        """Show every argument row, or only the first few of them."""
        self.arguments_folded = not self.arguments_folded
        self.refresh()

    def render(self) -> Any:
        match self.kind:
            case "thinking":
                out = Text("💭 thinking\n", style="bold italic")
                out.append(self.source)
                return out
            case "tool":
                return self._tool_renderable()
            case "user":
                return self._user_renderable()
            case _:
                return Text(self.source)

    def _user_renderable(self) -> Text:
        lines = self.source.splitlines() or [""]
        out = Text(f"❯ {lines[0]}", style="bold")
        for line in lines[1:]:
            out.append(f"\n  {line}", style="dim")
        return out

    def _tool_renderable(self) -> Text:
        out = Text()
        out.append(f"⚙ {self.call.name if self.call else 'tool'}", style="bold")
        if self.call and (summary := format_call(self.call)):
            out.append(f" {summary}", style="dim")
        if self.call and (rows := self.argument_rows()):
            # what the call was given: the arguments the head did not already
            # show, one row each, folded onto the first few until asked for
            shown = MAX_DETAIL_ROWS if self.arguments_folded else len(rows)
            for line in rows[:shown]:
                out.append(f"\n{line}", style="dim")
            if len(rows) > shown:
                out.append(f"\n{self._fold_note(len(rows) - shown)}", style="dim italic")
        if self.source and (self.trace or is_error_result(self.source)):
            tone = "red" if is_error_result(self.source) else "dim"
            for line in result_lines(self.source):
                out.append(f"\n{line}", style=tone)
        elif self.source:  # trace off: the output is still there, one row down
            out.append(f"\n{self._hidden_note()}", style="dim italic")
        return out

    def argument_rows(self) -> list[str]:
        """The rows this block shows for the call: its arguments, less any the
        head already printed — an account that names its argument and shows it
        says it once, not twice."""
        if self.call is None:
            return []
        head = format_call(self.call)
        return [row for row in details_of(self.call, self.run_tools()) if row not in head]

    def run_tools(self) -> dict[str, Any]:
        """The run's tools: how to read the arguments of a call it has."""
        app = self.app
        return app.agent.tools if isinstance(app, ManivelleApp) else {}

    def _fold_note(self, hidden: int) -> str:
        """How to get the folded arguments back."""
        return f"· {hidden} more — enter to show them"

    def _hidden_note(self) -> str:
        """Where the output went while the trace is off, and how to get it back."""
        lines = len(result_lines(self.source))  # the marker included: a cut output says so too
        plural = "" if lines == 1 else "s"
        return f"· {lines} line{plural} of output hidden — ctrl+t to show it"


class PromptArea(TextArea):
    """The prompt box: enter sends, ctrl+j inserts a newline, ctrl+p/ctrl+n
    recall history. An enter with nothing typed is not a send: it opens the
    arguments of the last tool block (`ManivelleApp.action_unfold_arguments`).

    Everything else is stock `TextArea` — already emacs friendly
    (ctrl+a/ctrl+e line ends, ctrl+k/ctrl+w/ctrl+u kill, ctrl+z undo) — and the
    box grows with its content up to `MAX_PROMPT_ROWS`, then scrolls inside
    itself."""

    BINDINGS = [
        Binding("ctrl+j", "insert_newline", "insert newline"),
        Binding("ctrl+p", "history_prev", "previous prompt"),
        Binding("ctrl+n", "history_next", "next prompt"),
    ]

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()  # TextArea would otherwise insert a newline
            if self.text.strip() or not await self.app.action_unfold_arguments():
                await self.app.action_submit()  # nothing typed: enter unfolds, it does not send
            return
        await super()._on_key(event)

    def action_insert_newline(self) -> None:
        self.insert("\n")

    def action_history_prev(self) -> None:
        self.app.action_history_prev()

    def action_history_next(self) -> None:
        self.app.action_history_next()

    def _fit(self) -> None:
        """Size the box to its content: one row to start, up to MAX_PROMPT_ROWS.

        The count is of *visual* rows (`wrapped_document.height`), so a
        soft-wrapped line grows the box too; past the cap the text scrolls
        inside the box instead of eating the transcript.
        """
        rows = min(max(1, self.wrapped_document.height), MAX_PROMPT_ROWS)
        self.styles.height = rows + 2  # +2: the border rows


class ManivelleApp(App[None]):
    """The full-screen REPL: stats header, transcript, prompt box.

    All terminal mechanics (alt screen, raw keys, bracketed paste, mouse
    scrolling, wrapping) belong to Textual; this class only turns agent
    events into blocks and runs turns as workers.
    """

    TITLE = "manivelle"
    ENABLE_COMMAND_PALETTE = False  # ctrl+p belongs to prompt history here

    CSS = """
    #header { height: 1; background: $boost; padding: 0 1; }
    #transcript { height: 1fr; padding: 0 1; }
    /* Every block is the same shape: a left border tinted by kind, so the
       eye sorts thinking / tool / output at a glance. */
    .block { width: 100%; height: auto; margin: 0 0 1 0; border-left: thick $panel; padding: 0 0 0 1; }
    .user { border-left: thick $accent; }
    .thinking { border-left: thick $secondary; }
    .tool { border-left: thick $primary; }
    .notice { border-left: thick $warning; }
    .error { border-left: thick $error; }
    #prompt { height: 3; border: round $accent; scrollbar-size: 0 0; }
    #hint { height: 1; color: $text-muted; padding: 0 1; }
    """

    BINDINGS = [
        Binding("ctrl+c", "interrupt", "interrupt / clear", priority=True),
        Binding("ctrl+t", "toggle_trace", "tool output", priority=True),
        Binding("ctrl+d", "exit_app", "quit", priority=True),
    ]

    def __init__(self, agent: Agent) -> None:
        super().__init__()
        self.agent = agent
        self.history = PromptHistory()
        self._thinking: Block | None = None  # the open thinking block, if any
        self._assistant: Assistant | None = None  # the open output block, if any
        self._tools: dict[str, Block] = {}  # tool blocks, by call id
        self._busy = False
        self._pending: list[str] = []  # prompts submitted mid-turn, run after it
        self._turn: Worker | None = None
        self._spinner: Timer | None = None
        self._frame = 0
        self.trace = False  # tool blocks show one line; ctrl+t shows the output too

    def compose(self) -> ComposeResult:
        yield Static("", id="header")
        yield Transcript(id="transcript")
        yield PromptArea(id="prompt", placeholder="ask manivelle…  (/help)")
        yield Static(HINT, id="hint")

    async def on_mount(self) -> None:
        await self._replay()  # a continued session opens with its own history
        self._refresh_header()
        self.query_one("#prompt", PromptArea).focus()

    # -- transcript ---------------------------------------------------------

    def _transcript(self) -> Transcript:
        return self.query_one("#transcript", Transcript)

    async def _add(self, widget: Any) -> Any:
        await self._transcript().mount(widget)
        return widget

    async def _notice(self, text: str, kind: str = "notice") -> None:
        await self._close()
        await self._add(Block(kind, text))

    async def _emit(self, line: str) -> None:
        await self._notice(line)

    async def _close(self) -> None:
        """Close the open streaming blocks: the next delta opens a new one.

        This is what keeps a tool result, a fresh thought, or a new turn's
        answer in its own block instead of splicing onto earlier content.
        """
        if self._assistant is not None:
            await self._assistant.close()  # commit its final partial line
        self._thinking = None
        self._assistant = None

    async def _stream_assistant(self, text: str) -> None:
        if self._assistant is None:
            self._assistant = await self._add(Assistant())
        await self._assistant.feed(text)

    async def _stream_thinking(self, text: str) -> None:
        if self._thinking is None:
            self._thinking = await self._add(Block("thinking"))
        self._thinking.set(self._thinking.source + text)

    async def _replay(self) -> None:
        """Rebuild the transcript from the session's log (resume/continue)."""
        self._transcript().remove_children()
        await self._close()
        self._tools.clear()
        for entry in self.agent.session.entries:
            message = entry.message
            role = message.get("role")
            if role == "user":
                await self._add_user(str(message.get("content") or ""))
            elif role == "summary":
                await self._notice("… context compacted")
            elif role == "tool":
                if block := self._tool_block(str(message.get("tool_call_id"))):
                    block.set(str(message.get("content") or ""))
            elif role == "assistant":
                if reasoning := message.get("reasoning"):
                    await self._stream_thinking(reasoning)
                for call in message.get("tool_calls") or []:
                    self._tools[call["id"]] = await self._add_tool_call(ToolCall.from_dict(call))
                if content := message.get("content"):
                    self._assistant = await self._add(Assistant())
                    await self._assistant.feed(content)
                    await self._assistant.close()
                    self._assistant = None
            await self._close()  # every entry is its own blocks

    async def _add_user(self, text: str) -> None:
        await self._close()
        await self._add(Block("user", text))

    async def _add_tool_call(self, call: ToolCall) -> Block:
        """A tool block for a call, showing its one line and waiting for the result."""
        return await self._add(Block("tool", call=call, trace=self.trace))

    def _tool_block(self, call_id: str) -> Block | None:
        """The block a result belongs to, by the id of the call it answers."""
        return self._tools.get(call_id)

    # -- the turn pipeline ----------------------------------------------------

    async def _on_event(self, event: object) -> None:
        match event:
            case TextDelta(text=text):
                await self._stream_assistant(text)
            case ReasoningDelta(text=text):
                await self._stream_thinking(text)
            case ToolStarted(call=call):
                await self._close()
                self._tools[call.id] = await self._add_tool_call(call)
            case ToolFinished(call=call, result=result):
                await self._close()
                if block := self._tool_block(call.id):
                    block.set(result)
            case Compacted(summary=summary):
                await self._notice(f"… context compacted ({len(summary)}-char summary)")
            case Error(message=message):
                await self._notice(f"✗ {message}", "error")
            case TurnDone():
                await self._close()

    def _start_turn(self, text: str) -> None:
        if self._turn is not None and not self._turn.is_finished:
            self._pending.append(text)  # runs after the current turn finishes
            return
        self._set_busy(True)
        self._turn = self.run_worker(self._run(text))

    async def _run(self, text: str) -> None:
        try:
            async for event in self.agent.chat(text):
                await self._on_event(event)
        except asyncio.CancelledError:
            self.agent.session.repair()  # an interrupted turn must not leave dangling tool calls
            await self._notice("(interrupted)")
        except Exception as exc:  # a stray bug must not kill the whole UI
            await self._notice(f"✗ {exc}", "error")
        finally:
            await self._close()
            self._set_busy(False)
            if self._pending:
                self._start_turn(self._pending.pop(0))

    # -- header ---------------------------------------------------------------

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy and self._spinner is None:
            self._spinner = self.set_interval(SPINNER_FRAME_SECONDS, self._spin)
        elif not busy and self._spinner is not None:
            self._spinner.stop()
            self._spinner = None
        self._refresh_header()

    def _spin(self) -> None:
        self._frame += 1
        self._refresh_header()

    def _refresh_header(self) -> None:
        try:
            header = self.query_one("#header", Static)
        except NoMatches:
            return  # the timer fired during app teardown
        out = Text()
        out.append("◆ manivelle", style="bold")
        out.append(f"  {self.agent.provider.model} · {self.agent.session.id[:8]}", style="dim")
        out.append("  ·  ")
        if self._busy:
            out.append(f"{Spinner.FRAMES[self._frame % len(Spinner.FRAMES)]} ", style="bold")
        before, after = stats_parts(self.agent)
        out.append(before)
        out.append_text(ctx_meter(self.agent))
        out.append(f"  {after}")
        header.update(out)

    # -- input ----------------------------------------------------------------

    async def action_submit(self) -> None:
        area = self.query_one("#prompt", PromptArea)
        text = area.text.strip()
        if not text:
            return
        self.history.add(text)
        area.text = ""
        await self._add_user(text)
        if text.partition(" ")[0] == "/resume":
            await self._resume(text)
        elif text.partition(" ")[0] == "/trace":
            await self.action_toggle_trace()  # the command is the key: same flag, same notice
        elif text.startswith("/"):
            if not await run_command(self.agent, self._emit, text):
                self.exit()
        else:
            self._start_turn(text)

    async def _resume(self, text: str) -> None:
        """`/resume [id]`: switch session and rebuild the transcript with it."""
        needle = text.partition(" ")[2].strip()
        try:
            session = self.agent.resume(needle) if needle else resume_latest(self.agent)
        except (SessionError, OSError) as exc:
            await self._notice(str(exc), "error")
            return
        await self._replay()
        await self._notice(f"resumed {session.id[:12]}: {session.title()} ({len(session.entries)} entries)")

    def action_interrupt(self) -> None:
        if self._turn is not None and not self._turn.is_finished:
            self._turn.cancel()
            return
        self.query_one("#prompt", PromptArea).text = ""
        self.history.index = -1
        self.history.draft = ""

    async def action_unfold_arguments(self) -> bool:
        """Open the call of the tool block last in view, if it has rows to show.

        Enter does double duty in the prompt box: it submits a message, and with
        nothing typed it opens the arguments of the call on screen — the one
        thing a block holds back that is worth a key of its own. Returns whether
        it had something to open, so the prompt knows not to submit an empty
        message.
        """
        last = None
        for block in self.query(".block.tool"):
            if block.argument_rows():
                last = block  # the transcript is in order, so the last one is the nearest
        if last is None:
            return False
        last.toggle_arguments()
        return True

    async def action_toggle_trace(self) -> None:
        """ctrl+t: show tool output, or only the one line each call is about.

        Every block on screen follows at once — a transcript you can flip
        between the shape of the work and its details. The session log keeps
        both either way; this is only about what is drawn.
        """
        self.trace = not self.trace
        for block in self._tools.values():
            block.set_trace(self.trace)
        await self._notice(trace_notice(self.trace))

    def action_exit_app(self) -> None:
        self.exit()

    def action_history_prev(self) -> None:
        area = self.query_one("#prompt", PromptArea)
        if entry := self.history.prev(area.text):
            self._recall(area, entry)

    def action_history_next(self) -> None:
        area = self.query_one("#prompt", PromptArea)
        if (entry := self.history.next()) is not None:
            self._recall(area, entry)

    def _recall(self, area: PromptArea, entry: str) -> None:
        area.text = entry
        lines = entry.splitlines() or [""]
        area.cursor_location = (len(lines) - 1, len(lines[-1]))  # (row, column)

    @on(PromptArea.Changed)
    def _grow(self, event: PromptArea.Changed) -> None:
        event.text_area._fit()


class SessionPicker(App[None]):
    """Choose which session to resume: `--resume` with no id lands here.

    A stock Textual `DataTable` — it owns the cursor, the highlight, the
    column sizing, and the scrolling, so nothing here has to. Enter opens
    the row under the cursor, esc takes the most recent.
    """

    CSS = """
    #picker-title { height: 1; background: $boost; text-style: bold; padding: 0 1; }
    #picker { height: 1fr; border-top: round $accent; border-bottom: round $accent;
              scrollbar-size: 0 0; }
    #picker-hint { height: 1; color: $text-muted; padding: 0 1; }
    """

    BINDINGS = [Binding("escape", "cancel", "resume the latest", priority=True)]

    def __init__(self, infos: list[SessionInfo]) -> None:
        super().__init__()
        self.infos = infos
        self.chosen: SessionInfo | None = None

    def compose(self) -> ComposeResult:
        yield Static(f"resume a session · {len(self.infos)} stored", id="picker-title")
        table = DataTable(id="picker", cursor_type="row", zebra_stripes=True)
        table.add_column("session")
        table.add_column("when")
        table.add_column("model")
        table.add_column("what was asked")
        for info in self.infos:
            table.add_row(info.id[:12], info.when(), info.model or "?", info.title, key=info.id)
        yield table
        yield Static("enter resume · up/down choose · esc the latest · ctrl+c quit", id="picker-hint")

    def on_mount(self) -> None:
        self.query_one("#picker", DataTable).focus()

    @on(DataTable.RowSelected)
    def _chosen(self, event: DataTable.RowSelected) -> None:
        self.chosen = next((info for info in self.infos if info.id == event.row_key), None)
        self.exit()

    def action_cancel(self) -> None:
        self.chosen = None  # the caller falls back to the latest session
        self.exit()


async def pick_session(infos: list[SessionInfo]) -> SessionInfo | None:
    """Ask which session to resume (None: cancel, i.e. take the latest)."""
    if not infos:
        return None
    picker = SessionPicker(infos)
    await picker.run_async()
    return picker.chosen


async def fullscreen_repl(agent: Agent) -> None:
    await ManivelleApp(agent).run_async()