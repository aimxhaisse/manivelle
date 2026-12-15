"""ANSI styling primitives: colors, display-width math, truncation.

Contents: the tone constants shared by the renderers (`BRAND`, `ACCENT`,
`DIM`/`GREY` for muted and live text, `THOUGHT`/`RECAP` for the side-channel
blocks, `OK`/`WARN`/`ERR` for status), `ANSI_RE` for stripping escape
sequences, and the width helpers — `_width` (display columns of a styled
line, counting wide CJK glyphs as two) and `truncate_to_width` (cut a styled
string without breaking its escape sequences).
"""

from __future__ import annotations

import re
import unicodedata

BOLD, RESET = "\033[1m", "\033[0m"
DIM = "\033[38;5;242m"  # soft gray
GREY = "\033[38;5;245m"  # light grey: live streaming text (brighter than DIM)
THOUGHT = "\033[38;5;103m"  # muted violet: reasoning ("thoughts") blocks
RECAP = "\033[38;5;144m"  # warm sand: the end-of-turn summary ("recap") block
RED = "\033[31m"
BRAND = "\033[1;38;5;141m"  # violet wordmark
ACCENT = "\033[38;5;75m"  # blue (sent, tool names, spinner)
PROMPT = "\033[1;38;5;45m"  # bright cyan ❯
OK = "\033[38;5;78m"  # green
WARN = "\033[38;5;214m"  # amber (context near threshold)
ERR = "\033[38;5;203m"  # red
UNDERLINE = "\033[4m"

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

