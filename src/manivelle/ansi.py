"""ANSI styling primitives: colors, display-width math, wrapping, truncation,
and the markdown/syntax formatter for streamed assistant text."""

from __future__ import annotations

import re
import unicodedata

BOLD, RESET = "\033[1m", "\033[0m"
DIM = "\033[38;5;242m"  # soft gray
CYAN, GREEN, RED = "\033[36m", "\033[32m", "\033[31m"
BRAND = "\033[1;38;5;141m"  # violet wordmark
ACCENT = "\033[38;5;75m"  # blue (sent, tool names, spinner)
PROMPT = "\033[1;38;5;45m"  # bright cyan ❯
OK = "\033[38;5;78m"  # green
WARN = "\033[38;5;214m"  # amber (context near threshold)
ERR = "\033[38;5;203m"  # red
BAR_BG = "\033[48;5;236m"  # status bar fill
KEYWORD = "\033[1;38;5;176m"  # syntax: violet-bold
STRING = "\033[38;5;114m"  # syntax: soft green
NUMBER = "\033[38;5;179m"  # syntax: amber

ANSI_RE = re.compile(r"\033\[[0-9;?]*[a-zA-Z]")


def _char_width(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _width(line: str) -> int:
    """Display width of a (possibly ANSI-styled) line."""
    return sum(_char_width(ch) for ch in ANSI_RE.sub("", line))


def truncate_to_width(s: str, width: int) -> str:
    """ANSI-aware hard truncation to `width` display columns."""
    if _width(s) <= width:
        return s
    out = ""
    w = 0
    i = 0
    while i < len(s):
        if s[i] == "\x1b" and (m := ANSI_RE.match(s, i)):
            out += m.group()
            i = m.end()
            continue
        cw = _char_width(s[i])
        if w + cw > width:
            break
        out += s[i]
        w += cw
        i += 1
    return out + RESET


def wrap_line(line: str, cols: int) -> list[str]:
    """Hard-wrap a (possibly ANSI-styled) line to `cols` display columns.

    Never splits inside an escape sequence; without this, a long line would
    wrap in the terminal, consume an extra row, and push the editor box off
    the bottom of the screen.
    """
    if cols <= 0 or _width(line) <= cols:
        return [line]
    out: list[str] = []
    current = ""
    width = 0
    i = 0
    while i < len(line):
        if line[i] == "\x1b" and (m := ANSI_RE.match(line, i)):
            current += m.group()
            i = m.end()
            continue
        ch = line[i]
        cw = _char_width(ch)
        if width + cw > cols:
            out.append(current)
            current, width = "", 0
        current += ch
        width += cw
        i += 1
    out.append(current)
    return out


# ------------------------------------------------- markdown/code formatting

_TOKEN_RE = re.compile(
    r"(?P<comment>\#.*$)"
    r"|(?P<string>(?:[fbrn]{0,2})?(?:\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'))"
    r"|(?P<keyword>\b(?:def|class|return|if|elif|else|for|while|import|from|as|with|try|except|finally"
    r"|lambda|yield|await|async|pass|break|continue|in|is|not|and|or|None|True|False|raise|assert|del"
    r"|match|case|global|nonlocal)\b)"
    r"|(?P<number>\b\d[\d_]*(?:\.\d+)?\b)"
    r"|(?P<decorator>@\w+)"
    r"|(?P<func>\b[A-Za-z_]\w*(?=\())"
)
_TOKEN_COLORS = {"comment": DIM, "string": STRING, "keyword": KEYWORD, "number": NUMBER, "decorator": WARN, "func": ACCENT}


def highlight_code(line: str) -> str:
    def repl(match: re.Match[str]) -> str:
        color = _TOKEN_COLORS.get(match.lastgroup or "", "")
        return f"{color}{match.group()}{RESET}" if color else match.group()

    return _TOKEN_RE.sub(repl, line)


def highlight_prose(line: str) -> str:
    if line.lstrip().startswith("#"):
        return f"{BOLD}{BRAND}{line}{RESET}"
    line = re.sub(r"\*\*(.+?)\*\*", rf"{BOLD}\1{RESET}", line)
    line = re.sub(r"`([^`]+)`", rf"{ACCENT}\1{RESET}", line)
    return line


class LineFormatter:
    """Renders streamed assistant text: fenced code gets syntax highlighting,
    prose gets #headings, **bold**, and `code` spans."""

    def __init__(self) -> None:
        self.in_code = False

    def __call__(self, line: str, final: bool = True) -> str:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            if final:  # never toggle state on a partial line during streaming
                self.in_code = not self.in_code
            return f"{DIM}{stripped}{RESET}"
        if self.in_code:
            return highlight_code(line)
        return highlight_prose(line)