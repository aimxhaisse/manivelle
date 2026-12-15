"""The MOTD: the wordmark artwork, the color flavors, and their fit rules."""

from __future__ import annotations

import argparse
import re

import pytest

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


# ------------------------------------------------------------------- flavors


def test_every_flavor_keeps_the_artwork_characters() -> None:
    """The whole point: animation recolors the glyphs, never replaces them.

    A flavor that swaps characters for shade blocks turns the word to mush.
    (`typeout` is the exception: it starts mostly untyped, so it's checked
    separately for its reveal.)
    """
    rows = banner.WORDMARK
    for name in ("wave", "breathe"):
        for frame in range(banner.frames_of(name, rows)):
            art = _FLAVORS_art(name, frame, rows)
            for row, cells in zip(rows, art):
                for ch, cell in zip(row, cells):
                    assert (cell is None) == (ch == " ")  # spaces empty, glyphs colored


def _FLAVORS_art(name: str, frame: int, rows: tuple[str, ...]) -> list:
    return banner._FLAVORS[name](frame, rows)


def test_flavors_actually_change_color() -> None:
    """A flavor that never changes color isn't an animation."""
    for name in banner._FLAVORS:
        frames = {tuple(tuple(row) for row in _FLAVORS_art(name, f, banner.WORDMARK)) for f in range(banner.frames_of(name))}
        assert len(frames) > 1, name


def test_flavors_wrap_to_their_period() -> None:
    """The frame counter wraps, so frame N equals frame N+period.

    `typeout` never repeats (it reveals once, then shimmers), so it's excluded.
    """
    rows = banner.WORDMARK
    for name in ("wave", "breathe"):
        period = banner.frames_of(name, rows)
        assert _FLAVORS_art(name, 0, rows) == _FLAVORS_art(name, period, rows)


def test_wave_sweeps_across_the_word() -> None:
    """The bright band moves: the color of a fixed cell changes over frames."""
    first = _FLAVORS_art("wave", 0, banner.WORDMARK)
    later = _FLAVORS_art("wave", 3, banner.WORDMARK)
    changed = sum(
        1
        for row_a, row_b in zip(first, later)
        for a, b in zip(row_a, row_b)
        if a is not None and a != b
    )
    assert changed > 10  # a real sweep, not a static tint


def test_breathe_pulses_out_and_back() -> None:
    """The pulse brightens then dims again, and the shape never changes."""
    rows = banner.WORDMARK
    period = banner.frames_of("breathe", rows)
    frames = [_FLAVORS_art("breathe", frame, rows) for frame in range(period)]
    assert frames[0] != frames[period // 4]  # it changes over the cycle
    assert frames[0] == frames[period // 2]  # ... and comes back around
    # which cells are inked never changes: only the color moves
    shape = [[cell is None for cell in row] for row in frames[0]]
    for frame in frames:
        assert [[cell is None for cell in row] for row in frame] == shape


def test_typeout_reveals_left_to_right() -> None:
    """Early frames ink fewer columns; the last frame inks the whole word."""

    def inked(frame: int) -> int:
        art = _FLAVORS_art("typeout", frame, banner.WORDMARK)
        return sum(1 for row in art for cell in row if cell is not None)

    frames = banner.frames_of("typeout")
    assert inked(0) < inked(frames // 2) < inked(frames)
    # and it never un-reveals
    counts = [inked(frame) for frame in range(frames)]
    assert counts == sorted(counts)


def test_typeout_ends_with_the_whole_word() -> None:
    """Once typed, every glyph of the wordmark is colored."""
    art = _FLAVORS_art("typeout", banner.frames_of("typeout"), banner.WORDMARK)
    for row, cells in zip(banner.WORDMARK, art):
        for ch, cell in zip(row, cells):
            assert (cell is None) == (ch == " ")


# ------------------------------------------------------------------ styling


def test_banner_lines_style_the_art_and_the_tagline() -> None:
    lines = banner.banner_lines("wave", 0)
    assert len(lines) == len(banner.WORDMARK) + 1  # art rows + tagline
    assert "\033[" in lines[0] and banner.RESET in lines[0]  # the art is colored
    assert _colors(lines[0])  # ... with real ramp colors
    assert banner.DIM in lines[-1]
    assert banner.BANNER_TAGLINE in _plain(lines[-1])


def test_plain_uses_the_brand_tone() -> None:
    """The static flavor is the brand violet, not a ramp."""
    lines = banner.banner_lines("plain", 0)
    assert all(banner.BRAND in line for line in lines[:-1])


def test_styled_lines_keep_the_artwork() -> None:
    """Stripping the ANSI leaves the wordmark exactly as authored."""
    known = {row.rstrip() for row in banner.WORDMARK + banner.BIG_WORDMARK}
    for name in ("wave", "breathe", "plain"):
        for frame in (0, 5):
            lines = [_plain(line).rstrip() for line in banner.banner_lines(name, frame)]
            art = [line for line in lines if line.strip() and banner.BANNER_TAGLINE not in line]
            assert art, (name, frame)
            for line in art:
                assert line.strip() in known or line.lstrip().startswith(("|", "_")), (name, frame, line)


def test_the_wordmark_column_never_moves() -> None:
    """Every row carries the same indent, so the block never shifts sideways.

    (Measured as the prefix before the artwork, not `lstrip`: the figlet
    wordmark's first row legitimately starts with spaces.)
    """
    for name in banner.BANNERS:
        for frame in range(max(banner.frames_of(name), 1)):
            lines = [_plain(line) for line in banner.banner_lines(name, frame)]
            if name == "none":
                assert lines == []  # no art, nothing to align
                continue
            prefixes = {line[: banner.INDENT] for line in lines if line.strip()}
            assert prefixes == {" " * banner.INDENT}, (name, frame, prefixes)


def test_plain_is_static_and_none_is_empty() -> None:
    assert banner.banner_lines("plain", 0) == banner.banner_lines("plain", 99)
    assert banner.banner_lines("none") == []
    assert not banner.animated("plain")
    assert not banner.animated("none")
    assert banner.animated("wave")


def test_unknown_flavor_falls_back_to_plain() -> None:
    assert banner.resolve("nope") == "plain"
    assert banner.resolve(None) == "plain"
    assert banner.resolve("wave") == "wave"
    assert banner.resolve("none") == "none"


# ------------------------------------------------------------------- fitting


def test_cramped_terminals_drop_the_art() -> None:
    assert banner.banner_lines("wave", 0, cols=banner.MIN_COLS - 1) == []


def test_wide_terminals_get_the_big_wordmark() -> None:
    """A roomy terminal draws the big artwork, not the compact one."""
    lines = banner.banner_lines("wave", 0, cols=200)
    assert len(lines) == len(banner.BIG_WORDMARK) + 1  # art rows + tagline


def test_narrow_terminals_get_the_compact_wordmark() -> None:
    """Below BIG_COLS the compact artwork is used, and it still fits."""
    compact = max(map(len, banner.WORDMARK)) + banner.INDENT
    big = max(map(len, banner.BIG_WORDMARK)) + banner.INDENT
    assert compact < big  # the premise: the compact one fits where the big doesn't
    assert compact >= banner.MIN_COLS  # ... and it's above the art floor
    lines = [_plain(line) for line in banner.banner_lines("wave", 0, cols=compact)]
    assert lines
    assert max(map(_width, lines)) <= compact  # everything fits
    assert banner.BANNER_TAGLINE in lines[-1]
    assert any("|" in line for line in lines)  # the compact artwork was drawn


def test_unknown_width_means_no_fit_check() -> None:
    """cols=0 (width unknown) still renders art, at the compact size."""
    assert banner.banner_lines("wave", 0, cols=0) == banner.banner_lines("wave", 0)


# ------------------------------------------------------------- CLI selection


def _args(**overrides: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "banner": None, "model": None, "base_url": None, "config": None,
        "extension": [], "session": None, "continue_": False, "system": "", "prompt": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_banner_flag_wins_over_env_config_and_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Precedence: CLI flag > env var > config file > default."""
    monkeypatch.delenv("MANIVELLE_BANNER", raising=False)
    assert cli.resolve_banner(_args(banner="breathe"), {"banner": "wave"}) == "breathe"
    assert cli.resolve_banner(_args(), {"banner": "wave"}) == "wave"
    monkeypatch.setenv("MANIVELLE_BANNER", "typeout")
    assert cli.resolve_banner(_args(), {"banner": "wave"}) == "typeout"
    monkeypatch.delenv("MANIVELLE_BANNER")
    assert cli.resolve_banner(_args(), {}) == banner.BANNER_DEFAULT


def test_bad_banner_names_degrade_instead_of_failing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo (or a non-string config value) must never block a session."""
    monkeypatch.delenv("MANIVELLE_BANNER", raising=False)
    assert cli.resolve_banner(_args(banner="nope"), {}) == "plain"
    assert cli.resolve_banner(_args(), {"banner": 42}) == "plain"
    assert cli.resolve_banner(_args(banner=None), {"banner": None}) == banner.BANNER_DEFAULT


def test_the_parser_accepts_the_flag() -> None:
    assert cli.build_parser().parse_args(["--banner", "wave"]).banner == "wave"
    assert "--banner" in cli.build_parser().format_help()

# ------------------------------------------------------------ typeout intro


def test_typeout_never_shows_a_frame_of_bare_stems() -> None:
    """The regression: figlet's leftmost columns hold only tall stems, so a
    column-by-column reveal from column 0 draws three vertical bars and the
    word looks broken rather than typed. Every frame must show real letters.
    """
    for rows in (banner.WORDMARK, banner.BIG_WORDMARK):
        for frame in range(banner.settle_frame(rows) + 1):
            art = banner.typeout_art(frame, rows)
            # a legible frame has ink in more than one row, and at least one
            # horizontal stroke (the x-height/underbar), not just stems
            inked_rows = [row for row in art if any(cell is not None for cell in row)]
            assert len(inked_rows) >= 2, (frame, inked_rows)
            horizontal = any(
                rows[r][c] in "_/" and any(cell is not None for cell in art[r])
                for r in range(len(rows))
                for c in range(len(rows[r]))
            )
            assert horizontal, frame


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


def test_typeout_settles_into_wave() -> None:
    """One-shot intro: past the settle frame it renders as wave, forever."""
    rows = banner.WORDMARK
    settle = banner.settle_frame(rows)
    # at the settle frame the word is fully revealed...
    revealed = banner.typeout_art(settle, rows)
    for line, cells in zip(rows, revealed):
        for ch, cell in zip(line, cells):
            assert (cell is None) == (ch == " ")
    # ... and the next frame is the wave, not more typing
    after = banner.art_for("typeout", settle + 1, rows)
    assert after == banner.wave_art(0, rows)
    # and it keeps animating rather than freezing
    later = {tuple(tuple(row) for row in banner.art_for("typeout", settle + 1 + f, rows)) for f in range(6)}
    assert len(later) > 1


def test_typeout_period_covers_the_intro() -> None:
    """`frames_of` covers the intro; the wave takes over past it."""
    rows = banner.WORDMARK
    assert banner.frames_of("typeout", rows) == banner.settle_frame(rows) + 1


def test_the_default_flavor_is_typeout() -> None:
    assert banner.BANNER_DEFAULT == "typeout"
    assert banner.BANNER_DEFAULT in banner.BANNERS
