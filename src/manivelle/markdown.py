"""Markdown rendering for the terminal.

`Markdown` is a small incremental renderer: feed it streamed text, get back
finished, ANSI-styled lines. It is safe to feed character by character — the
lines emitted for completed input are identical to rendering the whole text
at once (see tests/test_markdown.py).

Supported: fenced code (syntax highlighted), headings, bold/italic/strike,
inline code, links, lists (bulleted, ordered, checkboxes), blockquotes,
horizontal rules, and pipe tables (buffered until the table block ends, then
rendered column-aligned).
"""

from __future__ import annotations

import re

from .ansi import ACCENT, BOLD, BRAND, DIM, RESET, UNDERLINE, _width

# ------------------------------------------------------------- inline syntax

_INLINE_RE = re.compile(
    r"`(?P<code>[^`\n]+)`"  # `code`
    r"|!?\[(?P<text>[^\]\n]*)\]\((?P<url>[^)\s]+)\)"  # [link](url), ![image](url)
    r"|\*\*(?P<b>\S(?:.*?\S)?)\*\*"  # **bold**
    r"|__(?P<b2>\S(?:.*?\S)?)__"
    r"|~~(?P<s>\S(?:.*?\S)?)~~"  # ~~strike~~
    r"|(?<![*\w])\*(?P<i>\S(?:.*?\S)?)\*(?!\w)"  # *italic*
    r"|(?<![\w_])_(?P<i2>\S(?:.*?\S)?)_(?!\w)"
)


def render_inline(text: str) -> str:
    """Apply inline markdown (code, links, bold, italic, strike) to one line."""

    def repl(m: re.Match[str]) -> str:
        if (code := m.group("code")) is not None:
            return f"{ACCENT}{code}{RESET}"
        if m.group("url") is not None:
            label = m.group("text") or m.group("url")
            out = f"{UNDERLINE}{ACCENT}{label}{RESET}"
            if m.group("text") and m.group("text") != m.group("url"):
                out += f" {DIM}({m.group('url')}){RESET}"
            return out
        if (bold := m.group("b") or m.group("b2")) is not None:
            return f"{BOLD}{bold}{RESET}"
        if (strike := m.group("s")) is not None:
            return f"{DIM}~~{strike}~~{RESET}"
        return f"\033[3m{m.group('i') or m.group('i2')}{RESET}"  # italic

    return _INLINE_RE.sub(repl, text)


# ------------------------------------------------------------ code highlighting

_TOKEN_RE = re.compile(
    r"(?P<comment>\#.*$)"
    r"|(?P<string>(?:[fbrn]{0,2})?(?:\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'))"
    r"|(?P<keyword>\b(?:def|class|return|if|elif|else|for|while|import|from|as|with|try|except|finally"
    r"|lambda|yield|await|async|pass|break|continue|in|is|not|and|or|None|True|False|raise|assert|del"
    r"|match|case|global|nonlocal|function|var|const|let|public|private|static|void|int|float|double"
    r"|struct|enum|impl|fn|mut|pub|use|mod|package|func|type|interface|extends|implements)\b)"
    r"|(?P<number>\b\d[\d_]*(?:\.\d+)?\b)"
    r"|(?P<decorator>@\w+)"
    r"|(?P<func>\b[A-Za-z_]\w*(?=\())"
)
_TOKEN_COLORS = {
    "comment": DIM,
    "string": "\033[38;5;114m",
    "keyword": "\033[1;38;5;176m",
    "number": "\033[38;5;179m",
    "decorator": "\033[38;5;214m",
    "func": ACCENT,
}


def highlight_code(line: str) -> str:
    """Best-effort syntax highlighting for one line of a code block."""

    def repl(match: re.Match[str]) -> str:
        color = _TOKEN_COLORS.get(match.lastgroup or "", "")
        return f"{color}{match.group()}{RESET}" if color else match.group()

    return _TOKEN_RE.sub(repl, line)


# ------------------------------------------------------------- block rendering

_HEADING_STYLES = {1: f"{BOLD}{BRAND}", 2: BOLD, 3: f"{BOLD}{ACCENT}"}
_FENCE_RE = re.compile(r"^(?P<fence>`{3,}|~{3,})\s*(?P<lang>\S*)\s*$")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^[\s|:\-]+$")
_LIST_RE = re.compile(r"^(?P<indent>\s*)(?P<marker>[-*+]|\d{1,9}[.)])\s+(?P<text>.*)$")
_CHECK_RE = re.compile(r"^\[([ xX])\]\s+(?P<text>.*)$")


class Markdown:
    """Turns streamed markdown text into styled terminal lines.

    Feed chunks of text; each call returns the lines that are now complete.
    Call `flush()` at the end of a message to emit a trailing partial line,
    close an open fence, and render a buffered table.
    """

    def __init__(self) -> None:
        self._partial = ""  # line fragment not yet terminated by \n
        self._fence: str | None = None  # language of the open fence, if any
        self._table: list[str] = []  # raw rows of the table being buffered
        self._tone: str | None = None  # override: style every emitted line with this color
        self._prefix = ""  # gutter prepended to every emitted line (side-channel blocks)

    def with_tone(self, tone: str | None) -> None:
        """Style all subsequent output with `tone` (None: back to normal).

        Used for side-channel blocks (thoughts, recap): every completed line
        keeps the block color until the block ends, so nothing turns white.
        """
        self._tone = tone

    def with_prefix(self, prefix: str) -> None:
        """Prefix every emitted line with `prefix` (a styled gutter).

        Side-channel blocks stream their body through this renderer, so the
        gutter belongs on each completed line — not only on the block that is
        committed at the end (see Repl._process).
        """
        self._prefix = prefix

    def _paint(self, lines: list[str]) -> list[str]:
        """Apply the block tone and gutter to lines the renderer produced."""
        tone, prefix = self._tone, self._prefix
        if not tone and not prefix:
            return lines
        out = []
        for line in lines:
            if not line:
                out.append(f"{prefix}{tone}{RESET}" if prefix else "")
                continue
            out.append(f"{prefix}{tone}{line}{RESET}" if tone else f"{prefix}{line}")
        return out

    def feed(self, text: str) -> list[str]:
        out: list[str] = []
        parts = (self._partial + text).split("\n")
        self._partial = parts.pop()
        for line in parts:
            out.extend(self._line(line))
        return self._paint(out)

    def stream(self, text: str) -> tuple[list[str], str]:
        """Feed text like `feed`, but also return the live in-progress line.

        Returns (completed_lines, live_fragment). Only lines terminated by a
        newline are completed (and thus styled); the live fragment is the raw
        in-progress text, which callers render grey until it completes. The
        fragment is never styled here, so block state (fences, headings,
        tables) always sees whole lines — identical to `feed`.
        """
        completed = self.feed(text)
        return completed, self._partial

    def flush(self) -> list[str]:
        """Emit whatever is left at the end of a message; reset all state."""
        out: list[str] = []
        if self._partial:
            out.extend(self._line(self._partial))
            self._partial = ""
        out.extend(self._end_table())
        self._fence = None
        return self._paint(out)

    # -- one complete line ----------------------------------------------------

    def _line(self, line: str) -> list[str]:
        if self._fence is not None:
            if _FENCE_RE.match(line.strip()):  # closing fence
                self._fence = None
                return [f"{DIM}{line.strip()}{RESET}"]
            return [highlight_code(line)]
        if _FENCE_RE.match(stripped := line.strip()):  # opening fence
            self._fence = stripped
            return [f"{DIM}{stripped}{RESET}"]
        if _TABLE_ROW_RE.match(line):
            self._table.append(line)  # rendered when the table block ends
            return []
        out = self._end_table()
        if not stripped:
            return [*out, ""]
        if match := re.match(r"^(#{1,6})\s+(.*)$", stripped):
            level, text = len(match.group(1)), match.group(2)
            return [*out, f"{_HEADING_STYLES.get(level, BOLD + DIM)}{render_inline(text)}{RESET}"]
        if re.match(r"^(?:-{3,}|\*{3,}|_{3,}|─{3,})$", stripped):
            return [*out, f"{DIM}{'─' * 40}{RESET}"]
        if stripped.startswith(">"):
            return [*out, f"{DIM}▎{RESET} {render_inline(stripped.lstrip('> ').rstrip())}"]
        if match := _LIST_RE.match(line):
            return [*out, self._list_item(match)]
        return [*out, render_inline(line)]

    @staticmethod
    def _list_item(match: re.Match[str]) -> str:
        indent, marker, text = match.group("indent"), match.group("marker"), match.group("text")
        if checkbox := _CHECK_RE.match(text):
            box = "☑" if checkbox.group(1).lower() == "x" else "☐"
            bullet = f"{ACCENT}{box}{RESET}"
            text = checkbox.group("text")
        elif marker[0].isdigit():
            bullet = f"{ACCENT}{marker}{RESET}"
        else:
            bullet = f"{ACCENT}•{RESET}"
        return f"{indent}{bullet} {render_inline(text)}"

    # -- tables ---------------------------------------------------------------

    def _end_table(self) -> list[str]:
        rows, self._table = self._table, []
        if not rows:
            return []
        parsed = [[c.strip() for c in row.strip().strip("|").split("|")] for row in rows]
        is_sep = [bool(_TABLE_SEP_RE.match(row)) and "-" in row for row in rows]
        cells = [[render_inline(c) for c in row] for row, sep in zip(parsed, is_sep) if not sep]
        if not cells:
            return []
        widths = [max(_width(row[i]) for row in cells if i < len(row)) for i in range(max(map(len, cells)))]
        out = [f"{DIM}{'─' * (sum(widths) + 3 * len(widths) + 1)}{RESET}"]
        for n, row in enumerate(cells):
            body = ""
            for i, w in enumerate(widths):
                cell = row[i] if i < len(row) else ""
                body += f" {cell}{' ' * (w - _width(cell))} "
            style = BOLD if n == 0 else ""
            out.append(f"{DIM}│{RESET}{style}{body}{RESET}")
        return out