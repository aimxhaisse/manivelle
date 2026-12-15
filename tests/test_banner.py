"""The MOTD: the wordmark artwork, its color wave, and their fit rules."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from manivelle import banner, cli
from manivelle.ansi import _width

ANSI = re.compile(r"\033\[[0-9;?]*[a-zA-Z]")
COLOR = re.compile(r"\033\[38;5;(\d+)m")


def _plain(line: str) -> str:
    return ANSI.sub("", line)


def _colors(line: str) -> list[int]:
    return [int(match) for match in COLOR.findall(line)]


# ------------------------------------------------------------------- artwork


def test_both_wordmarks_are_rectangles() -> None:
    """Fixed artwork must not have ragged rows: the MOTD would jitter."""
    for rows in (banner.WORDMARK, banner.BIG_WORDMARK):
        assert len({len(row) for row in rows}) == 1, rows


def test_the_wordmark_reads_as_manivelle() -> None:
    """The artwork is the word, not an abstraction of it."""
    for rows in (banner.WORDMARK, banner.BIG_WORDMARK):
        text = "".join(rows)
        assert text.count("_") > 10  # figlet-style underbars
        assert "|" in text  # figlet-style stems


def test_the_default_wordmark_is_the_compact_one() -> None:
    """The compact rendering is the default; the big one needs room."""
    assert max(map(len, banner.WORDMARK)) < max(map(len, banner.BIG_WORDMARK))
    assert len(banner.WORDMARK) <= len(banner.BIG_WORDMARK)


def test_wordmark_picks_the_size_that_fits() -> None:
    """Compact below BIG_COLS, big at/above it; unknown width stays compact."""
    assert banner.wordmark(0) is banner.WORDMARK  # unknown: the safe one
    assert banner.wordmark(banner.BIG_COLS - 1) is banner.WORDMARK
    assert banner.wordmark(banner.BIG_COLS) is banner.BIG_WORDMARK
    assert banner.wordmark(200) is banner.BIG_WORDMARK  # plenty of room


# ------------------------------------------------------------ the type-out intro


def test_typeout_reveals_left_to_right() -> None:
    """Early frames ink fewer columns; the last one inks the whole word."""

    def inked(frame: int) -> int:
        return sum(1 for row in banner.typeout_art(frame, banner.WORDMARK) for cell in row if cell is not None)

    frames = banner.intro_frames()
    assert inked(0) < inked(frames // 2) < inked(frames)
    # and it never un-reveals
    counts = [inked(frame) for frame in range(frames)]
    assert counts == sorted(counts)


def test_typeout_ends_with_the_whole_word() -> None:
    """Once typed, every glyph of the wordmark is colored."""
    art = banner.typeout_art(banner.intro_frames() - 1, banner.WORDMARK)
    for row, cells in zip(banner.WORDMARK, art):
        for ch, cell in zip(row, cells):
            assert (cell is None) == (ch == " ")


def test_typeout_never_shows_a_frame_of_bare_stems() -> None:
    """The regression: figlet's leftmost columns hold only tall stems, so a
    column-by-column reveal from column 0 draws three vertical bars and the
    word looks broken rather than typed. Every frame must show real letters.
    """
    for rows in (banner.WORDMARK, banner.BIG_WORDMARK):
        for frame in range(banner.settle_frame(rows) + 1):
            art = banner.typeout_art(frame, rows)
            # a legible frame has ink in more than one row, and the artwork's
            # horizontal strokes (the x-height/underbars) get inked too
            inked_rows = [row for row in art if any(cell is not None for cell in row)]
            assert len(inked_rows) >= 2, (frame, inked_rows)
            assert any(
                rows[r][c] in "_/" and any(cell is not None for cell in art[r])
                for r in range(len(rows))
                for c in range(len(rows[r]))
            ), frame


def test_typeout_head_starts_past_the_stem_columns() -> None:
    """The write-head never starts at column 0 (see the test above)."""
    assert banner.typeout_head(0, banner.WORDMARK) > 0
    assert banner.typeout_head(0, banner.BIG_WORDMARK) > 0


def test_typeout_head_advances_and_clamps() -> None:
    """It moves right, and stops at the end of the word."""
    rows = banner.WORDMARK
    width = max(map(len, rows)) - 1
    heads = [banner.typeout_head(frame, rows) for frame in range(banner.settle_frame(rows) + 4)]
    assert heads == sorted(heads)  # never retreats
    assert heads[-1] == width  # clamped to the word


# ------------------------------------------------------------------- the wave


def test_the_wave_keeps_the_artwork_characters() -> None:
    """The whole point: animation recolors the glyphs, never replaces them.

    A wave that swaps characters for shade blocks turns the word to mush.
    """
    rows = banner.WORDMARK
    for frame in range(banner.wave_period()):
        art = banner.wave_art(frame, rows)
        for row, cells in zip(rows, art):
            for ch, cell in zip(row, cells):
                assert (cell is None) == (ch == " ")  # spaces empty, glyphs colored


def test_the_wave_wraps_to_its_period() -> None:
    """The frame counter wraps, so frame N equals frame N+period."""
    rows = banner.WORDMARK
    period = banner.wave_period()
    assert banner.wave_art(0, rows) == banner.wave_art(period, rows)


def test_the_wave_sweeps_across_the_word() -> None:
    """The bright band moves: the color of a fixed cell changes over frames."""
    first = banner.wave_art(0, banner.WORDMARK)
    later = banner.wave_art(3, banner.WORDMARK)
    changed = sum(
        1
        for row_a, row_b in zip(first, later)
        for a, b in zip(row_a, row_b)
        if a is not None and a != b
    )
    assert changed > 10  # a real sweep, not a static tint


def test_the_wave_only_ever_uses_ramp_colors() -> None:
    """Every glyph is painted from the ramp: no stray or default colors."""
    allowed = set(banner.RAMP) | {231}  # plus the white-hot write-head
    for frame in range(banner.intro_frames()):
        for row in banner.art_for(frame, banner.WORDMARK):
            for cell in row:
                assert cell is None or cell in allowed


def test_the_intro_hands_over_to_the_wave() -> None:
    """One-shot intro: past the settle frame it renders as the wave, forever."""
    rows = banner.WORDMARK
    settle = banner.settle_frame(rows)
    after = banner.art_for(settle + 1, rows)
    assert after == banner.wave_art(0, rows)
    # and it keeps moving rather than freezing on the last typed frame
    later = {tuple(tuple(row) for row in banner.art_for(settle + 1 + f, rows)) for f in range(6)}
    assert len(later) > 1


def test_intro_frames_covers_the_intro() -> None:
    """`intro_frames` counts the settle frame, where the word is complete."""
    rows = banner.WORDMARK
    assert banner.intro_frames(rows) == banner.settle_frame(rows) + 1


# ------------------------------------------------------------------ styling


def test_banner_lines_style_the_art_and_the_tagline() -> None:
    lines = banner.banner_lines(0)
    assert len(lines) == len(banner.WORDMARK) + 1  # art rows + tagline
    assert "\033[" in lines[0] and banner.RESET in lines[0]  # the art is colored
    assert _colors(lines[0])  # ... with real ramp colors
    assert banner.DIM in lines[-1]
    assert banner.BANNER_TAGLINE in _plain(lines[-1])


def test_styled_lines_keep_the_artwork() -> None:
    """Stripping the ANSI leaves the wordmark exactly as authored."""
    known = {row.rstrip() for row in banner.WORDMARK + banner.BIG_WORDMARK}
    for frame in (0, 5):
        lines = [_plain(line).rstrip() for line in banner.banner_lines(frame)]
        art = [line for line in lines if line.strip() and banner.BANNER_TAGLINE not in line]
        assert art, frame
        for line in art:
            assert line.strip() in known or line.lstrip().startswith(("|", "_")), (frame, line)


def test_the_wordmark_column_never_moves() -> None:
    """Every row carries the same indent, so the block never shifts sideways.

    (Measured as the prefix before the artwork, not `lstrip`: the figlet
    wordmark's first row legitimately starts with spaces.)
    """
    for frame in range(banner.intro_frames() + banner.wave_period()):
        lines = [_plain(line) for line in banner.banner_lines(frame)]
        prefixes = {line[: banner.INDENT] for line in lines if line.strip()}
        assert prefixes == {" " * banner.INDENT}, (frame, prefixes)


def test_the_only_banner_is_the_one_rendered() -> None:
    """No flavors, no selection: the module offers exactly one MOTD."""
    for gone in ("BANNERS", "BANNER_DEFAULT", "resolve", "animated", "frame_seconds", "breathe_art"):
        assert not hasattr(banner, gone), gone
    # ... and `banner_lines` takes no flavor, so none can be passed
    assert "name" not in inspect.signature(banner.banner_lines).parameters


# ------------------------------------------------------------------- fitting


def test_cramped_terminals_drop_the_art() -> None:
    assert banner.banner_lines(0, cols=banner.MIN_COLS - 1) == []


def test_wide_terminals_get_the_big_wordmark() -> None:
    """A roomy terminal draws the big artwork, not the compact one."""
    lines = banner.banner_lines(0, cols=200)
    assert len(lines) == len(banner.BIG_WORDMARK) + 1  # art rows + tagline


def test_narrow_terminals_get_the_compact_wordmark() -> None:
    """Below BIG_COLS the compact artwork is used, and it still fits."""
    compact = max(map(len, banner.WORDMARK)) + banner.INDENT
    big = max(map(len, banner.BIG_WORDMARK)) + banner.INDENT
    assert compact < big  # the premise: the compact one fits where the big doesn't
    assert compact >= banner.MIN_COLS  # ... and it's above the art floor
    lines = [_plain(line) for line in banner.banner_lines(0, cols=compact)]
    assert lines
    assert max(map(_width, lines)) <= compact  # everything fits
    assert banner.BANNER_TAGLINE in lines[-1]
    assert any("|" in line for line in lines)  # the compact artwork was drawn


def test_unknown_width_means_no_fit_check() -> None:
    """cols=0 (width unknown) still renders art, at the compact size."""
    assert banner.banner_lines(0, cols=0) == banner.banner_lines(0)


# ----------------------------------------------------------------- CLI silence


def test_there_is_no_banner_switch_anywhere() -> None:
    """The MOTD is not configurable: no flag, no env var, no config key."""
    assert "--banner" not in cli.build_parser().format_help()
    assert not hasattr(cli, "resolve_banner")
    assert "MANIVELLE_BANNER" not in Path(cli.__file__).read_text()