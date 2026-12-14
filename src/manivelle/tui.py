"""Full-screen TUI: status bar, scrolling body, bottom editor box.

Hand-rolled ANSI (alternate screen, absolute cursor placement), no deps.
Layout: row 1 status bar; rows 2..body body (top-aligned, padded); last rows
the editor box, always pinned to the bottom.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import termios
import tty
from collections.abc import Callable
from contextlib import suppress
from itertools import count
from pathlib import Path
from typing import Any

from .agent import Agent
from .ansi import (
    ACCENT,
    BAR_BG,
    BOLD,
    BRAND,
    DIM,
    ERR,
    OK,
    PROMPT,
    RED,
    RESET,
    WARN,
    LineFormatter,
    _width,
    truncate_to_width,
    wrap_line,
)
from .editor import Editor, Key, KeyParser
from .provider import ProviderError
from .session import Session
from .types import Compacted, Error, TextDelta, ToolFinished, ToolStarted, TurnDone

TICK_SECONDS = 0.06
SPINNER_FRAME_SECONDS = 0.15
MAX_BODY_LINES = 1000
BOX_CHROME = 3  # │ + space + … + │ columns consumed by the editor box frame

HELP = """/help    show this help
/tools   list registered tools
/stats   token and throughput stats for this session
/nocache hide the cached-token share in the status bar
/new     start a fresh session
/exit    quit (also Ctrl-D)"""


class Spinner:
    """A tiny braille spinner on stderr; stops itself on the first agent event."""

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


class Screen:
    """Scrolling body buffer with a streaming-line tail."""

    def __init__(self, formatter: Callable[..., str] | None = None) -> None:
        self.lines: list[str] = []
        self.current = ""  # line currently being streamed
        self.formatter = formatter

    def add(self, line: str) -> None:
        # Anything committed while a half-streamed line is pending would land
        # AFTER it in render() (which draws current last), splitting the
        # transcript: commands at the top, talk at the bottom. Commit first.
        flush_current(self)
        self.lines.append(line)
        del self.lines[:-MAX_BODY_LINES]  # bound memory

    def append_text(self, text: str) -> None:
        parts = (self.current + text).split("\n")
        self.current = parts.pop()
        for part in parts:
            self.add(self.formatter(part, final=True) if self.formatter else part)


def flush_current(screen: Screen) -> None:
    """Commit the half-streamed line to the body.

    A reply not ending in newline would otherwise stay in screen.current and
    render() draws it after ALL committed lines — making it float below later
    content (commands, next turns) and wreck the spacing. Screen.add() calls
    this so ordering is preserved by construction.
    """
    if screen.current:
        screen.lines.append(screen.current)
        screen.current = ""


def separate_from_output(screen: Screen, pending: bool) -> bool:
    """Emit one blank line after tool output, once per reply.

    Tool results end flush against the model's next prose, so a reply that
    follows command output reads as a continuation of it. The flag is returned
    so the caller clears it: subsequent deltas in the same reply must not add
    more separators.
    """
    if not pending:
        return False
    flush_current(screen)  # commit any half-streamed line before the gap
    screen.add("")
    return True


def repair_interrupted(agent: Agent) -> None:
    """Keep the session valid after an interrupt: answer any dangling tool calls."""
    last = agent.session.entries[-1].message if agent.session.entries else None
    if last and last.get("role") == "assistant" and last.get("tool_calls"):
        for tc in last["tool_calls"]:
            agent.session.append({"role": "tool", "tool_call_id": tc["id"], "content": "Interrupted by user."})


# ---------------------------------------------------------------- status bar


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


def build_bar(left: str, pieces: list[str], spinner: str, cols: int) -> str:
    """Status bar: left title + right stats, trimmed to fit cols.

    The spinner counts toward the width budget; pieces are dropped from the
    tail until everything fits, and the result is truncated as a last resort
    so the bar can never wrap (a wrapped bar would shift the whole frame).
    """
    while pieces and _width(left) + _width(spinner) + _width(" · ".join(pieces)) + 1 > cols:
        pieces.pop()
    right = (spinner + " ") if spinner else ""
    right += " · ".join(pieces)
    bar = f"{BAR_BG}{left}{' ' * max(0, cols - _width(left) - _width(right))}{right}{RESET}"
    return truncate_to_width(bar, cols)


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
        f"turn {s.turns}",
        f"{s.tool_calls} tools",
    ]
    if s.elapsed:
        pieces.append(_fmt_seconds(s.elapsed))
    return pieces


# ------------------------------------------------------------ event styling


def result_preview(result: str) -> str:
    lines = result.strip().splitlines()
    return lines[0][:120] if lines else ""


def is_error_result(result: str) -> bool:
    return result.startswith(("Error", "Blocked", "Exit code"))


def run_command(agent: Agent, add: Callable[[str], None], text: str) -> bool:
    """Run a /command. Returns False when the REPL should exit."""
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
        for line in stats_line(agent, cache=True).split(" · "):
            add(f"  {DIM}·{RESET} {line}")
    elif command == "/new":
        agent.session = Session.create(agent.cwd / ".manivelle" / "sessions")
        agent.stats.reset()  # fresh conversation: fresh counters and rates
        add(f"{DIM}new session: {agent.session.path}{RESET}")
    else:
        add(f"unknown command {command}; try /help")
    return True


# ------------------------------------------------------- full-screen REPL

# Zero-argument editor actions, dispatched by key name.
_EDITOR_ACTIONS: dict[str, str] = {
    "backspace": "backspace",
    "delete": "delete",
    "delete_word": "delete_word",
    "word_left": "word_left",
    "word_right": "word_right",
    "home": "home",
    "end": "end",
    "kill_line": "kill_line",
    "yank": "yank",
}
_ARROW_MOVES: dict[str, tuple[int, int]] = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
# ctrl+left/right jump by word; ctrl+up/down move a whole line (emacs-style).
_CTRL_ARROW_ACTIONS: dict[str, str] = {
    "ctrl_left": "word_left_hard",
    "ctrl_right": "word_right_hard",
    "ctrl_up": "move_up_line",
    "ctrl_down": "move_down_line",
}


async def fullscreen_repl(agent: Agent) -> None:
    screen = Screen(formatter=LineFormatter())
    editor = Editor()
    parser = KeyParser()
    status = ""  # non-empty -> show spinner frame in the bar
    branch = git_branch(agent.cwd)
    phase = "input"  # "input" | "chat"
    after_tool_output = False  # True once a tool result landed; gap the next reply
    turn_task: asyncio.Task[None] | None = None
    editor_cursor_col = 5  # updated by editor_block for the cursor row
    scroll_offset = 0  # body rows scrolled up from the bottom (0 = follow tail)
    submissions: asyncio.Queue[str | None] = asyncio.Queue()
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    def title_left() -> str:
        left = f"{BOLD}{BRAND}◆ manivelle{RESET}{DIM} · {agent.provider.model}{RESET}"
        if branch:
            left += f"{DIM} · {RESET}{ACCENT}{branch}{RESET}"
        return left

    def spinner_frame() -> str:
        if not status:
            return ""
        frame = Spinner.FRAMES[int(asyncio.get_running_loop().time() / SPINNER_FRAME_SECONDS) % len(Spinner.FRAMES)]
        return f"{ACCENT}{frame}{RESET}"

    def editor_block(box_rows: int) -> list[str]:
        nonlocal editor_cursor_col
        cols = shutil.get_terminal_size().columns
        block = [f"{DIM}╭{'─' * (cols - 2)}╮{RESET}"]
        # Overflow rows are display-only (a collapsed marker); the cursor only
        # ever lives on a real editor row, i.e. visible_rows index - len(lines).
        shown_rows = editor.visible_rows
        has_marker = editor.has_overflow
        for i, line in enumerate(shown_rows):
            if i == 0 and has_marker:
                # Overflow marker row: dimmed, truncated, never holds the cursor.
                shown = truncate_to_width(line, max(0, cols - BOX_CHROME - 2))
                pad = max(0, cols - BOX_CHROME - 2 - _width(shown))
                block.append(f"{DIM}│{RESET} {DIM}{shown}{' ' * pad}{DIM}│{RESET}")
                continue
            # Index within the real buffer lines (marker row shifts it by one).
            j = i - 1 if has_marker else i
            prefix = f"{BOLD}{PROMPT}❯{RESET} " if j == 0 else f"{DIM}  {RESET}"
            wp = _width(prefix)
            budget = max(0, cols - BOX_CHROME - wp)
            # Long lines scroll horizontally around the cursor instead of
            # truncating at the start (which would freeze the visible edit).
            start = 0
            if j == editor.row and len(line) > budget:
                start = max(0, min(editor.col, len(line)) - budget + 1)
            shown = line[start : start + budget]
            pad = max(0, cols - BOX_CHROME - wp - _width(shown))
            block.append(f"{DIM}│{RESET} {prefix}{shown}{' ' * pad}{DIM}│{RESET}")
            if j == editor.row:
                editor_cursor_col = min(3 + wp + max(0, editor.col - start), cols - 1)
        block.append(f"{DIM}╰{'─' * (cols - 2)}╯{RESET}")
        hint = (
            "enter send · ctrl+j newline · ctrl+k/y cut-paste · ctrl+c clear/interrupt · ctrl+d quit"
            if phase == "input"
            else "working… ctrl+c interrupts · you can keep typing"
        )
        block.append(f"{DIM}{truncate_to_width(hint, cols)}{RESET}")  # must not wrap
        return block[-(box_rows - 4) :] if box_rows > 5 else block

    def render() -> None:
        nonlocal scroll_offset
        cols, rows = shutil.get_terminal_size()  # terminal_size is (columns, lines)
        block = editor_block(rows)
        body_h = max(0, rows - 1 - len(block))
        body = [*screen.lines, screen.current] if screen.current else list(screen.lines)
        visible: list[str] = []
        for line in body:
            visible.extend(wrap_line(line, cols))
        # New content always extends the buffer; clamp the offset so a stale
        # scroll never shows rows that no longer exist (or hides new ones).
        max_offset = max(0, len(visible) - body_h)
        scroll_offset = min(scroll_offset, max_offset)
        end = len(visible) - scroll_offset
        window = visible[max(0, end - body_h) : end]
        visible = [*window, *[""] * (body_h - len(window))]  # pad so the box stays pinned
        # A one-line scroll indicator when the body is scrolled up.
        if scroll_offset > 0:
            visible[0] = f"{DIM}↑ {scroll_offset} line(s) above — wheel up to see more{RESET}"

        def out(line: str) -> str:
            # \033[K erases from the cursor: on a full-width line the cursor
            # sits in pending-wrap on the last column, so EL would eat it.
            return line if _width(line) >= cols else line + "\033[K"

        # Row 1: status bar. Then body. Then editor box (pinned to bottom).
        # \r\n separators: raw mode disables ONLCR, so a bare \n keeps column.
        bar = build_bar(title_left(), status_pieces(agent, cache=agent.show_cache_share), spinner_frame(), cols)
        frame = [f"\033[H{out(bar)}"]
        frame.extend(out(line) for line in visible)
        frame.extend(out(line) for line in block)
        # Tail sequences must NOT be newline-separated: an LF on the bottom row
        # scrolls the screen, desyncing the absolute cursor placement that follows.
        tail = "\033[J"
        if phase == "input":
            box_top = rows - len(block) + 1
            tail += f"\033[{box_top + 1 + editor.row};{editor_cursor_col}H\033[?25h"
        else:
            tail += "\033[?25l"
        sys.stdout.write("\r\n".join(frame) + tail)
        sys.stdout.flush()

    def handle_event(event: object) -> None:
        nonlocal status, after_tool_output
        status = ""
        if isinstance(event, TextDelta):
            if separate_from_output(screen, after_tool_output):
                after_tool_output = False
            screen.append_text(event.text)
        elif isinstance(event, ToolStarted):
            arguments = ", ".join(f"{k}={v!r}" for k, v in event.call.parsed.items())
            screen.add(f"  {DIM}⚙{RESET} {ACCENT}{event.call.name}{RESET} {DIM}{arguments[:120]}{RESET}")
        elif isinstance(event, ToolFinished):
            tone = ERR if is_error_result(event.result) else OK
            screen.add(f"  {tone}✓{RESET} {DIM}{result_preview(event.result)}{RESET}")
            after_tool_output = True  # the reply after this result needs a gap
        elif isinstance(event, Compacted):
            screen.add(f"  {WARN}…{RESET} {DIM}context compacted ({len(event.summary)}-char summary){RESET}")
        elif isinstance(event, TurnDone):
            after_tool_output = False  # a turn never ends with a pending gap
            flush_current(screen)
            # Normalize turn endings: drop the model's trailing blank lines,
            # then add exactly one separator.
            while screen.lines and screen.lines[-1] == "":
                screen.lines.pop()
            screen.add("")
        elif isinstance(event, Error):
            screen.add(f"  {ERR}✗ {event.message}{RESET}")

    async def run_turn(text: str) -> None:
        nonlocal status, after_tool_output
        status = "thinking"
        try:
            async for event in agent.chat(text):
                handle_event(event)
        except asyncio.CancelledError:
            after_tool_output = False  # no pending gap survives an interrupt
            repair_interrupted(agent)
            flush_current(screen)
            screen.add(f"{DIM}(interrupted){RESET}")
        except (ProviderError, OSError) as exc:
            screen.add(f"{RED}error: {exc}{RESET}")
        finally:
            status = ""
            flush_current(screen)  # never leave a half-streamed line floating

    def _insert_paste(text: str) -> None:
        """Insert a paste verbatim; the full text is kept even past MAX_LINES.

        Trailing newlines are dropped so a paste at end-of-line does not push
        the cursor onto a fresh line. Overflowing lines are stashed in the
        editor's overflow and shown as a collapsed marker (see visible_rows);
        the buffer itself is never truncated.
        """
        editor.insert(text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n"))

    def handle_key(key: Key) -> None:
        nonlocal turn_task, scroll_offset
        match key.name:
            case "text":
                editor.insert(key.text)
            case "paste":
                _insert_paste(key.text)
            case "newline":
                editor.newline()
            case "submit":
                submit()
            case "scroll_up":
                scroll_offset += 1  # wheel up: look further back
            case "scroll_down":
                scroll_offset = max(0, scroll_offset - 1)  # wheel down: back toward the tail
            case "cancel":
                if turn_task is not None:
                    turn_task.cancel()
                elif editor.text.strip() or editor.has_overflow:
                    editor.reset()
            case "quit":
                if not editor.text.strip() and not editor.has_overflow:
                    submissions.put_nowait(None)
            case _:
                if (move := _ARROW_MOVES.get(key.name)) is not None:
                    editor.move(*move)
                elif action := _EDITOR_ACTIONS.get(key.name) or _CTRL_ARROW_ACTIONS.get(key.name):
                    editor._yank.clear()  # any edit invalidates the kill ring
                    getattr(editor, action)()

    def submit() -> None:
        # The full buffer goes to the model, overflow rows included; only the
        # display collapses them.
        nonlocal scroll_offset
        text = ("\n".join(editor._overflow + editor.lines)).strip()
        if text:
            editor.reset()
            scroll_offset = 0  # a new message always starts at the tail
            submissions.put_nowait(text)

    def on_stdin() -> None:
        try:
            data = os.read(fd, 65536)
        except OSError:
            return
        if not data:
            submissions.put_nowait(None)
            return
        for key in parser.feed(data):
            handle_key(key)

    async def tick() -> None:
        while True:
            render()
            await asyncio.sleep(TICK_SECONDS)

    def banner() -> None:
        width = min(shutil.get_terminal_size().columns - 4, 64)
        title = f"{BOLD}{BRAND}◆ manivelle{RESET}{DIM}  a minimal coding agent{RESET}"
        screen.add("")
        screen.add(f"  {DIM}╭{'─' * width}╮{RESET}")
        screen.add(f"  {DIM}│{RESET}{title}{' ' * max(0, width - _width(title))}{DIM}│{RESET}")
        screen.add(f"  {DIM}╰{'─' * width}╯{RESET}")
        screen.add(f"  {DIM}model {agent.provider.model} · {agent.provider.base_url}{RESET}")
        screen.add(f"  {DIM}session {agent.session.path.name} · {agent.cwd}{RESET}")
        screen.add(f"  {DIM}/help  /tools  /stats  /new  /exit{RESET}")
        screen.add("")

    async def main_loop() -> None:
        nonlocal branch, phase, turn_task
        while True:
            item = await submissions.get()
            if item is None:  # ctrl+d / EOF
                return
            # Exactly one blank line between previous content and this instruction.
            if screen.lines and screen.lines[-1] != "":
                screen.add("")
            lines = item.splitlines()
            screen.add(f"{BOLD}{PROMPT}❯{RESET} {BOLD}{lines[0]}{RESET}")
            for line in lines[1:]:
                screen.add(f"{DIM}  {line}{RESET}")
            screen.add("")  # breathing room between the instruction and the reply
            if item.startswith("/"):
                if not run_command(agent, screen.add, item):
                    return
                continue
            phase = "chat"
            turn_task = asyncio.create_task(run_turn(item))
            await turn_task
            turn_task = None
            phase = "input"
            branch = git_branch(agent.cwd)  # the agent may have committed

    loop = asyncio.get_running_loop()
    # alt screen + bracketed paste + X10 mouse reporting (wheel scrolls the body)
    sys.stdout.write("\033[?1049h\033[2J\033[?2004h\033[?1000h\033[?1006h")
    tty.setraw(fd)
    loop.add_reader(fd, on_stdin)
    ticker = asyncio.create_task(tick())
    try:
        banner()
        await main_loop()
    finally:
        ticker.cancel()
        loop.remove_reader(fd)
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        with suppress(asyncio.CancelledError):
            await ticker
        sys.stdout.write("\033[?25h\033[?1006l\033[?1000l\033[?2004l\033[?1049l")
        sys.stdout.flush()