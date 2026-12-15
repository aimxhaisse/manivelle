"""The startup MOTD: the manivelle wordmark, animated by color.

The wordmark itself is fixed artwork (a crisp figlet-style rendering, which
reads far better than any hand-rolled block font). The flavors animate *color*
over those fixed glyphs, never the glyph characters — replacing characters
with shade blocks destroys the letterforms and turns the word into mush.

Flavors, selectable with `--banner` (or `banner = ` in the config, or
`MANIVELLE_BANNER`):

  wave     a bright band of color sweeps diagonally across the word
  breathe  the whole word pulses between dim and brand, slowly
  typeout  the word types itself out once, then settles into `wave`
  plain    the wordmark in the brand color, static
  none     no art at all (just the one-line header)

`typeout` is a one-shot intro: it reveals the word, hands over to `wave`, and
stays there (see `settle_frame`). Every flavor is otherwise a pure function of
`(frame,)`, so the animation needs no state beyond a frame counter.
"""

from __future__ import annotations

from .ansi import BRAND, DIM, RESET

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

# The color ramp the flavors walk through: brand violet through blue and cyan
# and back. Palindromic, so a sweep wraps without a visible seam.
RAMP: tuple[int, ...] = (141, 177, 147, 117, 81, 45, 75, 111)

BANNERS = ("wave", "breathe", "typeout", "plain", "none")
BANNER_DEFAULT = "typeout"

INDENT = 2  # banner_lines indents every row by this much
MIN_COLS = 30  # below this there's no room for art at all
BIG_COLS = 120  # at/above this the big wordmark is used; below it, the compact one
BANNER_FRAME_SECONDS = 0.12  # animation tick of the TUI MOTD
TYPEOUT_FRAME_SECONDS = 0.05  # the write-head wants a faster tick
TYPEOUT_STEP = 2  # columns revealed per frame (1 column would show bare stems)

#: the flavor `typeout` settles into once it has typed the word
TYPEOUT_SETTLES = "wave"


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


# ------------------------------------------------------------------- flavors
# Each returns rows of `int | None`: a 256-color index, or None for "no ink
# here" (a space in the artwork, or a column the reveal hasn't reached).


def wave_art(frame: int = 0, rows: tuple[str, ...] = WORDMARK) -> list[list[int | None]]:
    """A bright band of color sweeps diagonally across the word."""
    return [
        [None if ch == " " else _ramp_at(col + 2 * row + frame) for col, ch in enumerate(line)]
        for row, line in enumerate(rows)
    ]


def breathe_art(frame: int = 0, rows: tuple[str, ...] = WORDMARK) -> list[list[int | None]]:
    """The word pulses between dim and brand: a slow breath, in and out."""
    cycle = 2 * len(RAMP)
    level = frame % cycle
    if level >= len(RAMP):
        level = cycle - level  # mirror the second half: out, then in
    return [
        [None if ch == " " else _ramp_at(level + col // 6) for col, ch in enumerate(line)]
        for line in rows
    ]


def typeout_head(frame: int, rows: tuple[str, ...] = WORDMARK) -> int:
    """The column the write-head is on at `frame` (clamped to the word).

    The head starts past the first column: figlet's leftmost columns hold only
    the tall stems of the first letters, so revealing them alone draws three
    vertical bars and reads as broken art rather than a word being typed.
    """
    width = max(map(len, rows), default=0)
    return min(width - 1, TYPEOUT_STEP + frame * TYPEOUT_STEP)


def settle_frame(rows: tuple[str, ...] = WORDMARK) -> int:
    """The frame at which `typeout` has finished and hands over to `wave`."""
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


_FLAVORS = {
    "wave": wave_art,
    "breathe": breathe_art,
    "typeout": typeout_art,
}

#: flavors that are not animated
STATIC = ("plain", "none")


def resolve(name: str | None) -> str:
    """Validate a flavor name; anything else falls back to `plain`."""
    if name in _FLAVORS or name in STATIC:
        return name  # type: ignore[return-value]
    return "plain"


def animated(name: str) -> bool:
    """Whether a flavor moves at all (`plain` and `none` are still)."""
    return name in _FLAVORS


def frame_seconds(name: str) -> float:
    """Tick for a flavor's animation (the write-head wants a faster one)."""
    return TYPEOUT_FRAME_SECONDS if name == "typeout" else BANNER_FRAME_SECONDS


def frames_of(name: str, rows: tuple[str, ...] = WORDMARK) -> int:
    """How many distinct frames a flavor has before the animation repeats.

    `typeout` runs once and then settles into `wave`, so its own period is the
    length of the intro; past that the wave takes over.
    """
    if name == "typeout":
        return settle_frame(rows) + 1
    if name == "breathe":
        return 2 * len(RAMP)  # in and out
    return len(RAMP)  # the wave's ramp period


# ------------------------------------------------------------------ rendering


def art_for(name: str, frame: int, rows: tuple[str, ...] = WORDMARK) -> list[list[int | None]]:
    """The colored cells for `name` at `frame`.

    `typeout` is a one-shot intro: past its settle frame it renders as `wave`,
    so the word keeps shimmering instead of freezing mid-reveal.
    """
    if name == "typeout" and frame > settle_frame(rows):
        return wave_art(frame - settle_frame(rows) - 1, rows)
    return _FLAVORS[name](frame, rows)


def banner_lines(
    name: str,
    frame: int = 0,
    *,
    tagline: str = BANNER_TAGLINE,
    indent: str = " " * INDENT,
    tone: str = BRAND,
    cols: int = 0,
) -> list[str]:
    """Styled MOTD lines: the art, then the tagline dim below it.

    Every glyph keeps its own character; only the color moves, so the word
    stays readable at every frame. `cols` (0 = unknown) picks the wordmark
    size; an empty list means no art at all.
    """
    flavor = resolve(name)
    if flavor == "none" or (cols and cols < MIN_COLS):
        return []
    rows = wordmark(cols)
    lines: list[str] = []
    if flavor == "plain":
        lines = [f"{indent}{tone}{row}{RESET}" for row in rows]
    else:
        art = art_for(flavor, frame, rows)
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