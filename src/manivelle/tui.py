"""Full-screen TUI, built on Textual.

The hand-rolled ANSI renderer (alt screen, raw key parsing, cursor
placement, editor box) is gone — Textual provides all of that. What stays
here is what Textual can't know about:

  - `Repl`: the agent-event pipeline (markdown streaming, thoughts/recap
    blocks), pure state, no widgets — unit-testable on its own;
  - `ManivelleApp`: a thin shell that drains the pipeline into widgets
    (status bar, transcript log, live line, prompt box) and runs turns;
  - the /commands and the formatting helpers shared with line mode.

Contents, in the order a turn meets them:

  - `Spinner`, `repair_interrupted`: the non-TUI spinner and the session
    repair that answers tool calls an interrupt left dangling;
  - the status bar (`ctx_meter`, `rate_stats`, `stats_line`,
    `status_pieces`, `git_branch`): token/throughput/context reporting, also
    used by print mode and line mode;
  - event styling (`format_tool_call` — including the wrap that keeps a long
    command under the gutter — `format_tool_result`, `format_thoughts`,
    `format_block_header`, `wrap_text`) and `Screen`, the bounded buffer of
    finished lines, with `render_event` filling it;
  - `run_command` (the /commands, including `/resume`), `PromptHistory`,
    `replay_session` (an old session's log rendered back into the transcript),
    `SessionPicker` (the menu `--resume` without an id opens), and `Repl`, the
    widget-free event pipeline;
  - the widgets: `PromptArea` (the editor box) and `ManivelleApp`, which
    wires it all together (MOTD, widget sync, input, turns).
"""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from itertools import count
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.widgets import DataTable, Static, TextArea
from textual.timer import Timer
from textual.worker import Worker

from . import banner
from .agent import Agent
from .selectable_log import Log
from .session import Session, SessionError, SessionInfo, latest_session, list_sessions
from .ansi import (
    ACCENT,
    ANSI_RE,
    BOLD,
    BRAND,
    DIM,
    ERR,
    GREY,
    OK,
    PROMPT,
    RESET,
    RECAP,
    THOUGHT,
    WARN,
    _char_width,
    _width,
    truncate_to_width,
)
from .markdown import Markdown
from .types import Compacted, Error, ReasoningDelta, TextDelta, ToolCall, ToolFinished, ToolStarted, TurnDone

MAX_BODY_LINES = 1000
SPINNER_FRAME_SECONDS = 0.15
MAX_PROMPT_ROWS = 5  # the prompt box grows with content, up to this many rows
# Truncation cap for block previews (tool output, thoughts): the pipeline is
# widget-free and doesn't know the terminal width, so it caps absurdly long
# lines here; Textual wraps everything else at the real width.
PREVIEW_COLS = 200

HELP = """/help    show this help
/tools   list registered tools
/stats   token and throughput stats for this session
/nocache hide the cached-token share in the status bar
/new     start a fresh session
/resume [id]   pick up a stored session (default: the latest)
/exit    quit (also Ctrl-D)"""

HINT = "enter send · ctrl+j newline · up/down history · ctrl+c interrupt/copy/clear · ctrl+d quit"


class Spinner:
    """A tiny braille spinner on stderr; stops itself on the first agent event.

    Used by print mode and the line REPL; the full-screen TUI animates its
    own spinner in the status bar instead.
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
            sys.stderr.write(f"\r{DIM}{self.FRAMES[i % len(self.FRAMES)]} {self.label}{RESET}")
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


def repair_interrupted(agent: Agent) -> None:
    """Keep the session valid after an interrupt: answer any dangling tool calls."""
    agent.session.repair()


def _fmt_tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def _fmt_rate(rate: float) -> str:
    return f"{rate:.0f}" if rate >= 10 else f"{rate:.1f}"


def _fmt_seconds(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}m{rest:02d}s"


def ctx_meter(agent: Agent) -> str:
    """A 10-cell block meter for context usage: ▰▰▰▱▱▱▱▱▱▱ 30%."""
    if not agent.context_window:
        return f"{DIM}ctx off{RESET}"
    frac = min(1.0, agent.stats.context_tokens / agent.context_window)
    filled = round(frac * 10)
    color = OK if frac < 0.5 else WARN if frac < agent.compact_at else ERR
    bar = f"{color}{'▰' * filled}{'▱' * (10 - filled)}{RESET}"
    return f"{DIM}ctx{RESET} {bar} {DIM}{100 * frac:.0f}%{RESET}"


def rate_stats(agent: Agent) -> list[str]:
    """Throughput pieces for the status bar: last request, then session average."""
    s = agent.stats
    if not s.request_seconds:
        return []
    return [
        f"{DIM}last{RESET} {_fmt_rate(s.request_in_tps)}↑/{_fmt_rate(s.request_out_tps)}↓ tok/s",
        f"{DIM}avg{RESET} {_fmt_rate(s.avg_in_tps)}↑/{_fmt_rate(s.avg_out_tps)}↓ tok/s",
    ]


def stats_line(agent: Agent, *, cache: bool = True) -> str:
    """One-line summary of the run: tokens, throughput, context, turns, tools.

    The sent-token piece carries its cached share (unless `cache` is off), so
    the input total is never mistaken for freshly-tokenized work.
    """
    return " · ".join(status_pieces(agent, cache=cache))


def git_branch(cwd: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(cwd), "branch", "--show-current"], capture_output=True, text=True, timeout=2
        )
        return result.stdout.strip()
    except Exception:
        return ""


def status_pieces(agent: Agent, *, cache: bool = True) -> list[str]:
    s = agent.stats
    pieces = [
        f"{ACCENT}↑{RESET} {_fmt_tokens(s.prompt_tokens)} sent",
        *(
            [f"{DIM}({100 * s.cached_tokens / s.prompt_tokens:.0f}% cached){RESET}"]
            if cache and s.prompt_tokens and s.cached_tokens
            else []
        ),
        f"{OK}↓{RESET} {_fmt_tokens(s.completion_tokens)} recv",
        *rate_stats(agent),
        ctx_meter(agent),
        f"{s.turns} turns",  # the whole conversation, not just this run's part
        f"{s.tool_calls} tools",
    ]
    if s.elapsed:
        pieces.append(_fmt_seconds(s.elapsed))
    return pieces


def resume_latest(agent: Agent) -> Session:
    """Switch to the most recently written session (the `/resume` default)."""
    session = latest_session(agent.cwd / ".manivelle" / "sessions")
    if session is None:
        raise SessionError("no sessions to resume")
    return agent.adopt_session(session)


def session_detail(agent: Agent) -> list[str]:
    """The session block of `/stats`: document, history, and what it's about."""
    session = agent.session
    return [
        f"  {DIM}session{RESET} {ACCENT}{session.id[:12]}{RESET} {DIM}created {session.created}{RESET}",
        f"  {DIM}file   {RESET}{session.path}",
        f"  {DIM}log    {RESET}{len(session.entries)} entries, {agent.stats.turns} turns",
        f"  {DIM}about  {RESET}{session.title()}",
    ]


def print_sessions(directory: Path) -> None:
    """`manivelle --list`: stored sessions, most recent first, one line each."""
    infos = list_sessions(directory)
    if not infos:
        print(f"{DIM}no sessions in {directory}{RESET}")
        return
    for info in infos:
        print(
            " ".join(
                [
                    f"{ACCENT}{info.id[:12]}{RESET}",
                    f"{DIM}{info.when()}{RESET}",
                    f"{info.model or '?'}",
                    f"{DIM}{info.entries} entries · {info.turns} turns · {_fmt_tokens(info.prompt_tokens)} in{RESET}",
                    info.title,
                ]
            )
        )


RESULT_PREVIEW_LINES = 6  # tool-output lines shown before the "… more" marker


def is_error_result(result: str) -> bool:
    return result.startswith(("Error", "Blocked", "Exit code"))


# Tool-call headers: arguments follow the ⚙ name inline, and the header wraps
# at this width (the terminal may be narrower, and then it wraps sooner).
CALL_HEADER_COLS = 100
GUTTER_COLS = 6  # the "  ⚙ " / "  │ " prefix every row of a block carries
ARG_PREVIEW_CHARS = 120  # one argument's value is cut here: a glance, not the payload


def _gutter(icon: str, tone: str, cols: int) -> str:
    """The dim gutter a block's rows share: `  │ `, or just the icon when cramped."""
    return f"  {tone}{icon}{RESET} " if cols >= GUTTER_COLS else f"  {tone}{icon}{RESET}"


def _value_summary(value: Any) -> str:
    """One argument's value as a single line of plain text.

    Newlines become spaces and the whole value is cut to `ARG_PREVIEW_CHARS`:
    the header is a glance, not the payload (the tool's result carries the rest).
    """
    text = " ".join(str(value).split())
    return truncate_to_width(text, ARG_PREVIEW_CHARS - 1) + "…" if _width(text) > ARG_PREVIEW_CHARS else text


def wrap_text(text: str, width: int) -> list[str]:
    """Wrap plain text to `width` display columns, breaking on word boundaries.

    Wide (CJK) glyphs count as two columns, and a word longer than the line is
    broken rather than pushed off the screen. Returns one plain (unstyled) line
    per row; the caller styles them, so every row can carry the gutter.
    """
    if width <= 0:
        return [text]
    rows: list[str] = []
    row = ""
    row_width = 0
    for word in text.split():
        word_width = _width(word)
        if word_width > width:  # an unbreakable word: cut it to fit
            for chunk in _chunk(word, width):
                if row:
                    rows.append(row)
                    row, row_width = "", 0
                rows.append(chunk)
            continue
        if row and row_width + 1 + word_width > width:
            rows.append(row)
            row, row_width = word, word_width
            continue
        row = f"{row} {word}" if row else word
        row_width += word_width + int(bool(row_width))
    if row:
        rows.append(row)
    return rows or [""]


def _chunk(word: str, width: int) -> list[str]:
    """Cut one over-long word into pieces of at most `width` columns."""
    chunks: list[str] = []
    piece, piece_width = "", 0
    for char in word:
        char_width = _char_width(char)
        if piece and piece_width + char_width > width:
            chunks.append(piece)
            piece, piece_width = "", 0
        piece += char
        piece_width += char_width
    if piece:
        chunks.append(piece)
    return chunks


def format_tool_call(call: ToolCall, cols: int = CALL_HEADER_COLS) -> list[str]:
    """The ⚙ header of a tool invocation, wrapped like the result block.

    The first row carries the icon and the tool name; the arguments follow after
    a `·` while they fit, and everything that does not fold onto further rows
    under the same gutter — so a long command reads as one bounded block instead
    of spilling over to the left margin.
    """
    head = f"{DIM}⚙{RESET} {ACCENT}{BOLD}{call.name}{RESET}"
    args = call.parsed
    if not args:
        return [f"  {head}"]
    # A command is the summary on its own; other tools list their arguments.
    if command := str(args.get("command", "")).strip():
        pieces = [_value_summary(command)]
    else:
        pieces = [f"{key}={_value_summary(value)}" for key, value in args.items()]
    body_width = max(20, cols - GUTTER_COLS)
    inline_width = body_width - _width(head) - 3  # " ⚙ name · " eats into the first row
    rows: list[str] = []
    for index, piece in enumerate(pieces):
        # Each argument wraps on its own, so `path=` never drags `content=` along.
        rows.extend(wrap_text(piece, inline_width if index == 0 and inline_width > 0 else body_width))
    out = [f"  {head} {DIM}·{RESET} {DIM}{rows[0]}{RESET}"]
    indent = " " * (GUTTER_COLS - _width(f"  {DIM}│{RESET}"))  # line up under the first row's text
    out += [f"  {DIM}│{RESET}{indent}{DIM}{row}{RESET}" for row in rows[1:]]
    return out


def format_tool_result(result: str, cols: int) -> list[str]:
    """Tool output as dim gutter lines: a bounded preview, errors in red.

    Lines are cut at the terminal width (the block stays one line per source
    line — wrapping output would blur where one line ends and the next starts).
    """
    tone = ERR if is_error_result(result) else DIM
    body_cols = max(20, cols - GUTTER_COLS)
    lines = result.splitlines() or ["(no output)"]
    shown = lines[:RESULT_PREVIEW_LINES]
    gutter = _gutter("│", tone, cols)
    out = [f"  {gutter}{tone}{truncate_to_width(line, body_cols)}{RESET}" for line in shown]
    if len(lines) > len(shown):
        out.append(f"  {_gutter('│', DIM, cols)}{DIM}… {len(lines) - len(shown)} more lines{RESET}")
    return out


def format_block_header(icon: str, label: str, tone: str) -> str:
    """The header line of a side-channel block (thoughts, recap)."""
    return f"  {tone}{icon}{RESET} {tone}{BOLD}{label}{RESET}"


def format_thoughts(text: str, cols: int) -> list[str]:
    """Reasoning as a thoughts block: gutter lines in the thought tone.

    Like tool output, the block stays colored end to end — the tone never
    falls back to white when the thoughts finish.
    """
    tone = THOUGHT
    lines = text.splitlines() or ["(no thoughts)"]
    gutter = _gutter("│", tone, cols)
    body_cols = max(20, cols - GUTTER_COLS)
    return [
        format_block_header("💭", "thoughts", tone),
        *(f"  {gutter}{tone}{truncate_to_width(line, body_cols)}{RESET}" for line in lines),
    ]


def _strip_style(line: str) -> str:
    """A line without ANSI styling (for pattern matching block headers)."""
    return ANSI_RE.sub("", line).rstrip()


_RECAP_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:\*\*)?\s*(?:summary|recap|wrap[- ]?up|tl;?dr)\s*(?:\*\*)?\s*:?\s*$",
    re.IGNORECASE,
)


class Screen:
    """The transcript: a bounded buffer of finished, styled lines.

    Only complete lines live here — half-streamed text stays inside the
    Markdown renderer, so ordering is preserved by construction and every
    rendered line is fully styled. `serial` counts every line ever added
    (even after the head is trimmed), which lets the TUI detect that a
    rebuild is needed instead of mirroring blindly.
    """

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.serial = 0

    def add(self, line: str) -> None:
        self.lines.append(line)
        self.serial += 1
        del self.lines[:-MAX_BODY_LINES]  # bound memory

    def extend(self, lines: list[str]) -> None:
        for line in lines:
            self.add(line)

    def blank_before(self) -> None:
        """Exactly one blank line between blocks (never two, never at top)."""
        if self.lines and self.lines[-1] != "":
            self.add("")

    def clear(self) -> None:
        """Empty the buffer (the transcript is about to be rebuilt from scratch)."""
        self.lines.clear()


def render_event(screen: Screen, markdown: Markdown, event: object, cols: int) -> None:
    """Turn one agent event into transcript lines.

    Spacing rules, minimal by design:
      - prose streams through the markdown renderer; only complete lines land;
      - any block (tool, compaction, error) first flushes the renderer, so
        prose never floats below later content;
      - one blank line separates a block from surrounding prose, never two;
      - a turn ends with exactly one blank line.
    """
    if isinstance(event, TextDelta):
        screen.extend(markdown.feed(event.text))
        return
    if isinstance(event, ReasoningDelta):
        # Thoughts are streamed live by the Repl (see live/tone handling);
        # here they land committed, still in the thought tone.
        return
    screen.extend(markdown.flush())  # prose never floats after a block
    if isinstance(event, ToolStarted):
        screen.blank_before()
        screen.extend(format_tool_call(event.call))
    elif isinstance(event, ToolFinished):
        screen.extend(format_tool_result(event.result, cols))
        screen.add("")  # breathing room before the model's next words
    elif isinstance(event, Compacted):
        screen.blank_before()
        screen.add(f"  {WARN}…{RESET} {DIM}context compacted ({len(event.summary)}-char summary){RESET}")
    elif isinstance(event, TurnDone):
        while screen.lines and screen.lines[-1] == "":
            screen.lines.pop()
        screen.add("")
    elif isinstance(event, Error):
        screen.blank_before()
        screen.add(f"  {ERR}✗ {event.message}{RESET}")


def echo_user(content: object, screen: Screen) -> None:
    """An instruction as transcript lines: the ❯ line, continuation lines dim."""
    lines = str(content or "").splitlines() or [""]
    screen.blank_before()
    screen.add(f"{BOLD}{PROMPT}❯{RESET} {BOLD}{lines[0]}{RESET}")
    for line in lines[1:]:
        screen.add(f"{DIM}  {line}{RESET}")
    screen.add("")  # breathing room between the instruction and the reply


def replay_session(session: Session, screen: Screen, markdown: Markdown, cols: int = PREVIEW_COLS) -> None:
    """Rebuild the transcript of a stored session into `screen`.

    Used when a run picks up an old session. The log holds everything that was
    said and done, so rendering it through the same formatters the live
    pipeline uses — markdown renderer, ⚙ tool headers, 💭 thought blocks — makes
    the restored conversation look like the one that happened.
    """
    for entry in session.entries:
        message = entry.message
        role = message.get("role")
        if role == "user":
            echo_user(message.get("content"), screen)
            continue
        if role == "summary":
            screen.blank_before()
            summary = str(message.get("content") or "")
            screen.add(f"  {WARN}…{RESET} {DIM}context compacted ({len(summary)}-char summary){RESET}")
            continue
        if role == "tool":
            # Tool results follow their call, which renders the header itself.
            screen.extend(format_tool_result(str(message.get("content") or ""), cols))
            screen.add("")
            continue
        if role != "assistant":
            continue
        if reasoning := message.get("reasoning"):
            screen.blank_before()
            screen.extend(format_thoughts(str(reasoning), cols))
            screen.add("")
        if message.get("tool_calls"):
            for call in message["tool_calls"]:
                screen.blank_before()
                screen.extend(format_tool_call(ToolCall(**call)))
            continue
        if content := message.get("content"):
            screen.blank_before()
            screen.extend(markdown.feed(str(content)))


def run_command(
    agent: Agent,
    add: Callable[[str], None],
    text: str,
    replay: Callable[[], None] | None = None,
) -> bool:
    """Run a /command. Returns False when the REPL should exit.

    `replay` (when the caller has a transcript to fill) redraws it from the
    session's log, so `/resume` can show the conversation it just picked up.
    """
    command = text.partition(" ")[0]
    if command in ("/exit", "/quit"):
        return False
    if command == "/help":
        for line in HELP.splitlines():
            add(DIM + line + RESET)
    elif command == "/tools":
        for name, tool in agent.tools.items():
            add(f"  {DIM}{name}{RESET}: {tool.description}")
    elif command == "/nocache":
        agent.show_cache_share = not agent.show_cache_share
        state = "shown" if agent.show_cache_share else "hidden"
        add(f"  {DIM}cached-token share {state}{RESET}")
    elif command == "/stats":
        add(f"  {DIM}session stats{RESET}")
        for line in session_detail(agent):
            add(line)
        for line in stats_line(agent, cache=True).split(" · "):
            add(f"  {DIM}·{RESET} {line}")
    elif command == "/new":
        agent.new_session()
        add(f"{DIM}new session {ACCENT}{agent.session.id[:12]}{RESET}{DIM}: {agent.session.path}{RESET}")
    elif command.startswith("/resume"):
        needle = text.partition(" ")[2].strip()
        try:
            session = agent.resume(needle) if needle else resume_latest(agent)
        except (SessionError, OSError) as exc:
            add(f"  {ERR}{exc}{RESET}")
        else:
            if replay is not None:
                replay()  # the restored conversation first ...
            add(f"{DIM}resumed {ACCENT}{session.id[:12]}{RESET}{DIM}: {session.title()} ({len(session.entries)} entries){RESET}")
    else:
        add(f"unknown command {command}; try /help")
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
            self.index = -1  # a new entry becomes the current position

    def prev(self, draft: str = "") -> str | None:
        """Step one back in history; returns the entry (None = nothing to recall).

        `draft` is the current buffer, remembered when navigation starts so
        `next` can restore it at the end.
        """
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
        on the live buffer (index -1 means "draft", not "nothing")."""
        if self.index == -1:
            return None
        self.index += 1
        if self.index == len(self.entries):
            self.index = -1
            return self.draft
        return self.entries[self.index]


class Repl:
    """The agent-event pipeline: events in, transcript lines + live fragment out.

    Deliberately widget-free (pure state): Textual never touches it, so the
    whole streaming/ordering/thoughts/recap logic stays unit-testable. The
    app sets `on_update` and drains `screen`/`live` into widgets after every
    event.
    """

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.screen = Screen()
        self.markdown = Markdown()
        self.on_update: Callable[[], None] | None = None  # app hook: sync widgets
        self.live = ""  # in-progress streamed line, shown grey (word-by-word)
        self.live_tone = GREY  # color of the live line (thought tone while reasoning)
        self.thoughts = ""  # reasoning buffer, committed as a block when reasoning ends
        self.recap = False  # current response is a ✦ recap block (tone applied below)
        self.recap_md: Markdown | None = None  # recap-tone renderer while a recap streams
        self.answer_seen = False  # text of the current response has started

    def add_user(self, text: str) -> None:
        """Echo the submitted instruction into the transcript."""
        echo_user(text, self.screen)

    def handle_event(self, event: object) -> None:
        self._process(event)
        self._notify()

    def _notify(self) -> None:
        if self.on_update is not None:
            self.on_update()

    def _process(self, event: object) -> None:
        if isinstance(event, ReasoningDelta):
            # Thoughts stream live in the thought tone; when reasoning ends
            # (any other event) they commit as a 💭 block — never white.
            # They bypass the prose renderer: the block is formatted from the
            # `thoughts` buffer, so feeding the same text to `markdown` would
            # emit it twice (once here, once inside the block).
            self.thoughts += event.text
            self.live = event.text.rsplit("\n", 1)[-1]
            self.live_tone = THOUGHT
            return
        if self.thoughts:
            self._end_thoughts()  # answer text or a tool call closes the thoughts block
        if isinstance(event, TextDelta):
            if not self.answer_seen:
                self.answer_seen = True
                self._start_recap(event.text)  # a leading summary/recap heading starts a ✦ block
            # Word-by-word streaming: completed lines go to the screen styled;
            # the partial line stays live until its \n arrives.
            if self.recap:
                completed, self.live = self._recap_stream(event.text)
                self.live_tone = RECAP
            else:
                completed, self.live = self.markdown.stream(event.text)
                self.live_tone = GREY
            self.screen.extend(completed)
            return
        if isinstance(event, ToolStarted):
            self.answer_seen = False  # a tool round resets the recap guess
            self.recap = False  # a tool block ends any recap in progress
            self.recap_md = None
        # Blocks (tools, compaction, errors) end the live line: whatever is
        # still in flight must land *before* the block, otherwise the next
        # streamed line gets spliced onto it ("about this" + "checking").
        self._close_live_line()
        render_event(self.screen, self.markdown, event, PREVIEW_COLS)

    def _close_live_line(self) -> None:
        """Commit the half-streamed line so a block can follow it cleanly.

        The renderer only emits a line once its newline arrives; a tool call
        can land mid-line, so the fragment has to be flushed here (and the
        recap renderer with it) before the block is rendered.
        """
        self.screen.extend(self.markdown.flush())
        if self.recap_md is not None:
            self.screen.extend(self.recap_md.flush())
            self.recap_md = None
        self.live = ""
        self.live_tone = GREY

    def _start_recap(self, first_text: str) -> None:
        """Start a ✦ recap block when the response opens with a summary line.

        The end-of-turn summary is called a *recap* here. Detection is
        conservative: only a leading heading/bold line that is nothing but
        the word counts ("Summary:", "Recap", "**Wrap-up**", ...); everything
        after it streams in recap tone below the block header.
        """
        first_line = first_text.split("\n", 1)[0]
        if not _RECAP_RE.match(_strip_style(first_line).strip()):
            return
        self.recap = True
        self.recap_md = Markdown()
        self.recap_md.with_tone(RECAP)
        self.screen.blank_before()
        self.screen.add(format_block_header("✦", "recap", RECAP))

    def _recap_stream(self, text: str) -> tuple[list[str], str]:
        """Stream text inside the recap block (recap tone, heading skipped)."""
        assert self.recap_md is not None
        completed = self.recap_md.feed(text)
        # Drop the block's own heading: the ✦ recap header already says it.
        if completed and _RECAP_RE.match(_strip_style(completed[0]).strip()):
            completed = completed[1:]
        return completed, self.recap_md._partial

    def _end_thoughts(self) -> None:
        """Commit the accumulated reasoning as a 💭 thoughts block (once)."""
        text = self.thoughts.strip()
        self.thoughts = ""
        self.live = ""
        self.live_tone = GREY
        if not text:
            return
        self.screen.blank_before()
        self.screen.extend(format_thoughts(text, PREVIEW_COLS))
        self.screen.add("")  # breathing room before the answer/tool block

    def replay_session(self) -> None:
        """Rebuild the transcript from the session's log (see `replay_session`).

        The log *is* the conversation, so the transcript is cleared first:
        resuming mid-session replaces what is on screen instead of repeating it.
        """
        self.screen.clear()
        replay_session(self.agent.session, self.screen, self.markdown)
        self.screen.add("")  # the restored log ends where you now type

    async def run_turn(self, text: str) -> None:
        """Drive one agent turn through the pipeline."""
        try:
            async for event in self.agent.chat(text):
                self.handle_event(event)
        except asyncio.CancelledError:
            self.interrupted()
        finally:
            self.end_turn()
            self._notify()

    def end_turn(self) -> None:
        """Close out a turn: commit trailing thoughts/recap, never drop a partial line."""
        self._end_thoughts()
        if self.recap and self.recap_md:
            self.screen.extend(self.recap_md.flush())
            self.recap_md = None
        self.live = ""
        self.live_tone = GREY
        self.recap = False
        self.answer_seen = False
        self.screen.extend(self.markdown.flush())

    def interrupted(self) -> None:
        """After a cancelled turn: repair the session and say so."""
        self._end_thoughts()
        self.screen.extend(self.markdown.flush())
        repair_interrupted(self.agent)
        self.screen.add(f"{DIM}(interrupted){RESET}")


class PromptArea(TextArea):
    """The prompt box: enter sends, up/down recall history at the buffer
    edges (Textual's TextArea has no history of its own). ctrl+j inserts a
    newline, ctrl+a/ctrl+e jump to the ends of the whole prompt (Home/End
    stay line-local); everything else (editing, paste, undo) is stock
    TextArea."""

    BINDINGS = [
        Binding("ctrl+j", "newline", "insert newline"),
        Binding("up", "history_up", "previous prompt"),
        Binding("down", "history_down", "next prompt"),
    ]

    async def _on_key(self, event: events.Key) -> None:
        # These are handled here, *not* as bindings: the app checks bindings
        # around the widget's key handling, and a priority binding for enter
        # would fire before queued character inserts land (a fast "type text
        # + enter" burst could then submit empty or half-typed). Handling the
        # keys in the widget's own handler keeps the event stream in order.
        if event.key == "enter":
            event.stop()
            # suppress the base-class handlers: TextArea would otherwise
            # insert a newline for "enter" *after* we submit
            event.prevent_default()
            self.action_submit()
            return
        if event.key == "ctrl+a":
            # the start of the whole prompt, not just the line (Home: line)
            event.stop()
            event.prevent_default()
            self.cursor_location = (0, 0)
            return
        if event.key == "ctrl+e":
            # ... and the end of the whole prompt (End: line)
            event.stop()
            event.prevent_default()
            last = self.document.line_count - 1
            self.cursor_location = (last, len(self.document[last]))
            return
        await super()._on_key(event)

    def _fit(self) -> None:
        """Size the box to its content: one row to start, up to MAX_PROMPT_ROWS.

        The count is of *visual* rows (`wrapped_document.height`), so a line
        longer than the box soft-wraps into another row and the box grows to
        show it — instead of hiding the wrapped text behind a one-row window.
        """
        rows = max(1, self.wrapped_document.height)
        self.styles.height = min(rows, MAX_PROMPT_ROWS) + 2  # +2: border rows

    def _on_resize(self) -> None:
        super()._on_resize()  # re-wrap the document at the new width
        self._fit()  # ... and refit the box to the new wrap

    # Textual resolves a binding's action on the widget that declares it
    # (not up the DOM), so the app-owned ones are thin delegates.

    def action_newline(self) -> None:
        self.insert("\n")

    def action_submit(self) -> None:
        self.app.action_submit()

    def action_history_up(self) -> None:
        self.app.action_history_up()

    def action_history_down(self) -> None:
        self.app.action_history_down()


class ManivelleApp(App[None]):
    """The full-screen REPL: status bar, transcript log, live line, prompt.

    All terminal mechanics (alt screen, raw keys, bracketed paste, mouse
    scrolling, wrapping) belong to Textual; this class only wires the agent
    pipeline (`Repl`) to widgets and runs turns as workers.
    """

    TITLE = "manivelle"

    CSS = """
    #bar { height: 1; background: $boost; }
    #bar-title { width: 1fr; }
    #bar-stats { width: auto; }
    #motd { height: auto; }
    /* No scrollbar: the tail is always visible, and scrolling up parks the
       view (the scrollbar-gutter would otherwise steal two columns). */
    #log { height: 1fr; overflow-y: auto; scrollbar-size: 0 0; }
    #live { height: auto; display: none; }
    #hint { height: 1; color: $text-muted; }
    #input { height: 3; border: round $accent; }  /* +2: the border rows */
    """

    BINDINGS = [
        Binding("ctrl+c", "interrupt", "interrupt / copy / clear", priority=True),
        Binding("ctrl+d", "exit_app", "quit", priority=True),
    ]

    def __init__(self, agent: Agent) -> None:
        super().__init__()
        self.agent = agent
        self.repl = Repl(agent)
        self.history = PromptHistory()
        self.branch = git_branch(agent.cwd)
        self._frame = 0  # MOTD animation frame
        self._settle_at = 0  # the frame at which the intro is over (see _start_motd_timer)
        self._sent = 0  # transcript lines already written to the log
        self._seen = 0  # Screen.serial at the last sync
        self._busy = False
        self._pending: list[str] = []  # prompts submitted mid-turn, run after it
        self._turn: Worker | None = None
        self._motd_timer: Timer | None = None  # the MOTD animation clock

    def compose(self) -> ComposeResult:
        with Horizontal(id="bar"):
            yield Static("", id="bar-title", markup=False)
            yield Static("", id="bar-stats", markup=False)
        yield Static("", id="motd", markup=False)
        yield Log(id="log", max_lines=MAX_BODY_LINES, wrap=True)
        yield Static("", id="live", markup=False)
        yield PromptArea(id="input", placeholder="ask manivelle…  (/help)")
        yield Static(HINT, id="hint", markup=False)

    async def on_mount(self) -> None:
        self.repl.on_update = self._sync
        if self.agent.session.entries:
            self.repl.replay_session()  # a continued session starts with its own history
        self._sync()
        self._refresh_bar()
        self.query_one("#input", PromptArea).focus()
        self.set_interval(SPINNER_FRAME_SECONDS, self._refresh_bar)
        self._refresh_motd()
        self._start_motd_timer()

    def _start_motd_timer(self) -> None:
        """Start the MOTD's animation clock (see `_tick_motd` for when it stops)."""
        if self._motd_timer is not None:
            return
        rows = banner.wordmark(self.size.width if self.is_mounted else 0)
        self._motd_timer = self.set_interval(banner.TYPEOUT_FRAME_SECONDS, self._tick_motd)
        self._settle_at = banner.settle_frame(rows) + 1

    def _motd(self) -> str:
        """The startup block: ASCII-art wordmark, tagline, and the run's facts.

        The art lives in its own widget (not the transcript) so it can animate
        without disturbing the log; it hides itself once the user types, when
        the transcript starts filling the screen.
        """
        cols = self.size.width if self.is_mounted else 0
        lines = banner.banner_lines(self._frame, cols=cols)
        lines += [
            f"  {DIM}model {self.agent.provider.model} · {self.agent.provider.base_url}{RESET}",
            f"  {DIM}session {self.agent.session.path.name} · {self.agent.cwd}{RESET}",
            f"  {DIM}/help  /tools  /stats  /new  /exit{RESET}",
            "",
        ]
        return "\n".join(lines)

    @property
    def _talking(self) -> bool:
        """Whether the session has left the MOTD alone: any transcript line."""
        return bool(self.repl.screen.lines)

    def _refresh_motd(self) -> None:
        try:
            motd = self.query_one("#motd", Static)
        except NoMatches:
            return  # the app is shutting down
        talking = self._talking
        motd.styles.display = "none" if talking else "block"
        if not talking:
            motd.update(Text.from_ansi(self._motd()))

    def _tick_motd(self) -> None:
        """Advance the MOTD animation, and stand down when the word is complete.

        The intro is one-shot: once the last column is typed the picture is
        finished, so the clock stops rather than redrawing a still image every
        frame (it also stops for good once the user starts typing).
        """
        if self._talking:
            return
        self._frame += 1
        if self._frame == self._settle_at and self._motd_timer is not None:
            self._motd_timer.stop()  # the intro is over: the word is complete
            self._motd_timer = None
        self._refresh_motd()

    def _sync(self) -> None:
        """Mirror the pipeline into the widgets: new transcript lines, live line."""
        try:
            log = self.query_one("#log", Log)
            live = self.query_one("#live", Static)
        except NoMatches:
            return  # the app is shutting down
        screen = self.repl.screen
        fresh = screen.lines[self._sent:]
        # The transcript can shrink under us (TurnDone trims trailing blanks)
        # or trim its head (MAX_BODY_LINES); either way a rebuild is the answer.
        if len(screen.lines) < self._sent or screen.serial - self._seen > len(fresh):
            log.clear()
            fresh = screen.lines
            self._sent = 0
        # No follow-the-tail bookkeeping here: the log is *anchored* (see
        # selectable_log.Log), so Textual's compositor pins the view to the
        # bottom while new lines arrive, releases it when the reader scrolls
        # up, and re-anchors when they come back down.
        for line in fresh:
            log.write(Text.from_ansi(line))
        self._sent = len(screen.lines)
        self._seen = screen.serial
        if self.repl.live:
            # The live line *is* the tail while something streams, so the view
            # follows it: the thoughts and the half-written answer stay on screen.
            live.update(Text.from_ansi(f"{self.repl.live_tone}{self.repl.live}{RESET}"))
            live.styles.display = "block"
        else:
            live.update("")
            live.styles.display = "none"
        self._refresh_motd()  # the MOTD yields the screen to the transcript

    def _refresh_bar(self) -> None:
        try:
            bar_title = self.query_one("#bar-title", Static)
            bar_stats = self.query_one("#bar-stats", Static)
        except NoMatches:
            return  # the timer fired during app teardown
        title = f"{BOLD}{BRAND}◆ manivelle{RESET}{DIM} · {self.agent.provider.model}{RESET}"
        # Which conversation this is — and the id `--resume`/`/resume` wants.
        title += f"{DIM} · {RESET}{ACCENT}{self.agent.session.id[:12]}{RESET}"
        if self.branch:
            title += f"{DIM} · {RESET}{ACCENT}{self.branch}{RESET}"
        right = ""
        if self._busy:
            frame = Spinner.FRAMES[int(time.monotonic() / SPINNER_FRAME_SECONDS) % len(Spinner.FRAMES)]
            right = f"{ACCENT}{frame}{RESET} "
        right += " · ".join(status_pieces(self.agent, cache=self.agent.show_cache_share))
        bar_title.update(Text.from_ansi(title))
        bar_stats.update(Text.from_ansi(right))

    def action_submit(self) -> None:
        area = self.query_one("#input", PromptArea)
        text = area.text.strip()
        if not text:
            return
        self.history.add(text)
        area.text = ""
        self.repl.add_user(text)
        if text.startswith("/"):
            if not run_command(self.agent, self.repl.screen.add, text, self.repl.replay_session):
                self.exit()
        else:
            self._start_turn(text)
        self._sync()

    def action_interrupt(self) -> None:
        if self._turn is not None and not self._turn.is_finished:
            self._turn.cancel()
            return
        # ctrl+c doubles as "copy" while text is selected in the transcript;
        # only when nothing is selected does it clear the prompt.
        if (selected := self.screen.get_selected_text()) is not None:
            self.copy_to_clipboard(selected)
            return
        self.query_one("#input", PromptArea).text = ""
        self.history.index = -1
        self.history.draft = ""

    def action_exit_app(self) -> None:
        self.exit()

    def action_history_up(self) -> None:
        area = self.query_one("#input", PromptArea)
        if area.cursor_location[0] == 0 and (entry := self.history.prev(area.text)) is not None:
            self._recall(area, entry)
        else:
            area.action_cursor_up()

    def action_history_down(self) -> None:
        area = self.query_one("#input", PromptArea)
        last_row = max(0, int(area.virtual_size.height) - 1)
        if area.cursor_location[0] >= last_row and self.history.index != -1:
            if (entry := self.history.next()) is not None:
                self._recall(area, entry)
        else:
            area.action_cursor_down()

    def _recall(self, area: PromptArea, entry: str) -> None:
        area.text = entry
        lines = entry.splitlines() or [""]
        area.cursor_location = (len(lines) - 1, len(lines[-1]))  # (row, column)

    @on(PromptArea.Changed)
    def _grow(self, event: PromptArea.Changed) -> None:
        """The prompt box grows with its content: one row to start, up to five.

        Height follows *visual* rows: a long line that soft-wraps past the
        right edge grows the box just like an explicit newline does. Past the
        cap the box holds still and the text scrolls inside it, so a long
        paste can never eat the transcript.
        """
        event.text_area._fit()

    def _start_turn(self, text: str) -> None:
        if self._turn is not None and not self._turn.is_finished:
            self._pending.append(text)  # runs after the current turn finishes
            return
        self._busy = True
        self._refresh_bar()
        self._turn = self.run_worker(self._run(text))

    async def _run(self, text: str) -> None:
        try:
            await self.repl.run_turn(text)
        except Exception as exc:  # a stray bug must not kill the whole UI
            self.repl.screen.blank_before()
            self.repl.screen.add(f"  {ERR}✗ {exc}{RESET}")
            self._sync()
        finally:
            self._busy = False
            self.branch = git_branch(self.agent.cwd)  # the agent may have committed
            self._refresh_bar()
            if self._pending:
                self._start_turn(self._pending.pop(0))


class SessionPicker(App[None]):
    """Choose which session to resume: `--resume` with no id lands here.

    A stock Textual `DataTable` — it owns the cursor, the highlight, the column
    sizing, and the scrolling, so nothing here has to. One row per session, four
    columns; enter opens the row under the cursor, esc takes the most recent
    (what `--continue` does).
    """

    CSS = """
    /* The whole screen: a header, the list, a hint — no floating box, nothing
       to align, no margins for the terminal to show through. */
    #picker-title { height: 1; background: $boost; text-style: bold; padding: 0 1; }
    #picker { height: 1fr; border-top: round $accent; border-bottom: round $accent; }
    #picker-hint { height: 1; color: $text-muted; padding: 0 1; }
    """

    BINDINGS = [Binding("escape", "cancel", "resume the latest", priority=True)]

    def __init__(self, infos: list[SessionInfo]) -> None:
        super().__init__()
        self.infos = infos
        self.chosen: SessionInfo | None = None

    def compose(self) -> ComposeResult:
        yield Static(f"resume a session · {len(self.infos)} stored", id="picker-title")
        # The table sizes its own columns to the content; the widest cell (the
        # topic) decides the width, and a narrow terminal clips it (see
        # `_on_resize`, which drops the topic column before the facts).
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

    def _on_resize(self, event: events.Resize) -> None:
        """A narrower terminal drops the topic column instead of squeezing the facts.

        The table sizes its columns to their content, so on a small terminal the
        *first* columns would be the ones clipped — and those identify the
        session. Here the least important column goes first, and only when it
        genuinely does not fit: a column's render width already carries the
        cursor and the cell padding, so the widths can be compared as they are.
        """
        table = self.query_one("#picker", DataTable)
        columns = table.ordered_columns  # the Column objects, in display order
        widths = [column.get_render_width(table) for column in columns]
        # The widget's own size can still be 0 on the first resize (before it is
        # laid out), so the app's size is the floor; minus the table's border.
        room = max(table.size.width, event.size.width) - 2
        if not widths or sum(widths) <= room:
            return  # everything fits: leave the table alone
        if len(columns) > 1:
            table.remove_column(columns[-1].key)
            self._on_resize(event)  # ... and re-check what is left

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
    # `run_async` returns nothing once the app has popped itself: the choice is
    # whatever the handler stored (None when it was cancelled).
    return picker.chosen


async def fullscreen_repl(agent: Agent) -> None:
    await ManivelleApp(agent).run_async()
