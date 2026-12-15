"""The startup MOTD: the manivelle wordmark, typed out once, then waving.

The wordmark is fixed artwork (a crisp figlet-style rendering, which reads far
better than any hand-rolled block font). The intro animates *color* over those
fixed glyphs, never the glyph characters — replacing characters with shade
blocks destroys the letterforms and turns the word into mush.

The word types itself out left to right, then settles into the wave, which
keeps shimmering as the word is finished. This is the one and only banner:
nothing to select, configure, or disable.

Contents: the artwork constants (`WORDMARK`, `BIG_WORDMARK`, `RAMP`, the
timing/fit knobs), the frame functions that turn a frame number into colored
cells (`typeout_art`, `wave_art`, `art_for`), and `banner_lines`, which
renders those cells into styled terminal lines. The art functions return
`int | None` cells — a 256-color index, or None for "no ink here" (a space in
the artwork, or a column the reveal hasn't reached).
"""

from __future__ import annotations

from .ansi import DIM, RESET

BANNER_TAGLINE = "a minimal coding agent"

# The wordmark: fixed artwork (rows padded to a rectangle so the MOTD never
# jitters). The compact rendering is the default — it reads cleanly and leaves
# the transcript room; `BIG_WORDMARK` is the roomy-terminal variant.
WORDMARK: tuple[str, ...] = (
    '                 _         _ _     ',
    ' _ __  __ _ _ _ (_)_ _____| | |___ ',
    "| '  \\/ _` | ' \\| \\ V / -_) | / -_)",
    '|_|_|_\\__,_|_||_|_|\\_/\\___|_|_\\___|',
)
BIG_WORDMARK: tuple[str, ...] = (
    '                       _           _ _      ',
    ' _ __ ___   __ _ _ __ (_)_   _____| | | ___ ',
    "| '_ ` _ \\ / _` | '_ \\| \\ \\ / / _ \\ | |/ _ \\",
    '| | | | | | (_| | | | | |\\ V /  __/ | |  __/',
    '|_| |_| |_\\__,_|_| |_|_| \\_/ \\___|_|_|\\___| ',
)

# The color ramp the wave walks through: brand violet through blue and cyan
# and back. Palindromic, so a sweep wraps without a visible seam.
RAMP: tuple[int, ...] = (141, 177, 147, 117, 81, 45, 75, 111)

INDENT = 2  # banner_lines indents every row by this much
MIN_COLS = 30  # below this there's no room for art at all
BIG_COLS = 120  # at/above this the big wordmark is used; below it, the compact one
TYPEOUT_FRAME_SECONDS = 0.05  # the MOTD's animation tick (the write-head is quick)
TYPEOUT_STEP = 2  # columns revealed per frame (1 column would show bare stems)


def wordmark(cols: int = 0) -> tuple[str, ...]:
    """The wordmark to draw in `cols` columns.

    The compact rendering is the default at every width (it reads cleanly and
    leaves the transcript room); only a genuinely roomy terminal gets the big
    one. Unknown width (0) is treated as compact: the caller re-renders as
    soon as it knows the real width.
    """
    if cols and cols >= BIG_COLS:
        return BIG_WORDMARK
    return WORDMARK


def _ramp_at(index: int) -> int:
    """A ramp color, wrapping (the ramp is palindromic, so this is seamless)."""
    return RAMP[index % len(RAMP)]


def typeout_head(frame: int, rows: tuple[str, ...] = WORDMARK) -> int:
    """The column the write-head is on at `frame` (clamped to the word).

    The head starts past the first column: figlet's leftmost columns hold only
    the tall stems of the first letters, so revealing them alone draws three
    vertical bars and reads as broken art rather than a word being typed.
    """
    width = max(map(len, rows), default=0)
    return min(width - 1, TYPEOUT_STEP + frame * TYPEOUT_STEP)


def settle_frame(rows: tuple[str, ...] = WORDMARK) -> int:
    """The frame at which the intro has finished and the wave takes over."""
    return max(0, (max(map(len, rows), default=0) - 1) // TYPEOUT_STEP)


def typeout_art(frame: int = 0, rows: tuple[str, ...] = WORDMARK) -> list[list[int | None]]:
    """Typed out left to right; the write-head column is brightest."""
    head = typeout_head(frame, rows)
    out = []
    for row, line in enumerate(rows):
        cells: list[int | None] = []
        for col, ch in enumerate(line):
            if ch == " " or col > head:
                cells.append(None)  # a space, or not typed yet
            elif col == head:
                cells.append(231)  # the write-head: white-hot
            else:
                cells.append(_ramp_at(col + row + frame))  # settled, shimmering
        out.append(cells)
    return out


def wave_art(frame: int = 0, rows: tuple[str, ...] = WORDMARK) -> list[list[int | None]]:
    """A bright band of color sweeping diagonally across the word."""
    return [
        [None if ch == " " else _ramp_at(col + 2 * row + frame) for col, ch in enumerate(line)]
        for row, line in enumerate(rows)
    ]


def intro_frames(rows: tuple[str, ...] = WORDMARK) -> int:
    """How many frames the intro runs before the wave takes over."""
    return settle_frame(rows) + 1


def wave_period(rows: tuple[str, ...] = WORDMARK) -> int:
    """How many distinct frames the wave has before it repeats (the ramp's period)."""
    return len(RAMP)


def art_for(frame: int, rows: tuple[str, ...] = WORDMARK) -> list[list[int | None]]:
    """The colored cells for `frame`.

    The intro is one-shot: past its settle frame the word renders as the wave,
    so it keeps shimmering instead of freezing mid-reveal.
    """
    if frame > settle_frame(rows):
        return wave_art(frame - settle_frame(rows) - 1, rows)
    return typeout_art(frame, rows)


def banner_lines(
    frame: int = 0,
    *,
    tagline: str = BANNER_TAGLINE,
    indent: str = " " * INDENT,
    cols: int = 0,
) -> list[str]:
    """Styled MOTD lines: the art, then the tagline dim below it.

    Every glyph keeps its own character; only the color moves, so the word
    stays readable at every frame. `cols` (0 = unknown) picks the wordmark
    size; an empty list means a terminal too cramped for art at all.
    """
    if cols and cols < MIN_COLS:
        return []
    rows = wordmark(cols)
    art = art_for(frame, rows)
    lines: list[str] = []
    for line, cells in zip(rows, art):
        styled = ""
        for ch, color in zip(line, cells):
            if ch == " ":
                styled += " "  # the artwork's own whitespace, unstyled
            elif color is None:
                styled += f"{RESET}{DIM} {RESET}"  # not typed yet: a dim gap
            else:
                styled += f"\033[38;5;{color}m{ch}"
        lines.append(f"{indent}{styled}{RESET}")
    if tagline:
        lines.append(f"{indent}{DIM}{tagline}{RESET}")
    return lines
