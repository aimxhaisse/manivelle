"""The transcript log widget: writes, pruning, wrapping, and selection."""

from __future__ import annotations

import asyncio

from rich.text import Text

from textual.app import App
from textual.geometry import Offset
from textual.selection import Selection

from manivelle.selectable_log import Log


class Host(App[None]):
    """A tiny app that hosts a Log (the widget needs a screen to render on)."""

    def __init__(self, log: Log) -> None:
        super().__init__()
        self._log = log

    def compose(self):
        yield self._log


# ------------------------------------------------------------------- writes


def test_write_and_clear() -> None:
    """Lines accumulate; clear empties the log and the selection with it."""

    async def scenario() -> None:
        log = Log(id="log")
        async with Host(log).run_test(size=(40, 10)) as pilot:
            log.write(Text("one"))
            log.write("two")
            await pilot.pause()
            assert len(log.lines) == 2
            assert log.virtual_size.height == 2
            log.clear()
            await pilot.pause()
            assert log.lines == []
            assert log.virtual_size == (0, 0)

    asyncio.run(scenario())


def test_max_lines_prunes_the_head() -> None:
    """Past the cap the oldest lines fall off, and the rest stay intact."""

    async def scenario() -> None:
        log = Log(id="log", max_lines=3)
        async with Host(log).run_test(size=(40, 10)) as pilot:
            for i in range(5):
                log.write(f"line {i}")
            await pilot.pause()
            assert [line.plain for line in log.lines] == ["line 2", "line 3", "line 4"]
            assert log.virtual_size.height == 3
            # the cache was shifted with the lines: rendering still works
            strip = log.render_line(0)
            assert "line 2" in strip.text

    asyncio.run(scenario())


def test_anchored_writes_follow_the_tail() -> None:
    """The log is anchored: new lines keep the view pinned to the bottom."""

    async def scenario() -> None:
        log = Log(id="log")
        async with Host(log).run_test(size=(40, 6)) as pilot:
            for i in range(20):
                log.write(f"line {i}")
                await pilot.pause()
            assert log.scroll_offset.y == log.max_scroll_y > 0

    asyncio.run(scenario())


def test_scrolling_up_parks_the_view_until_the_bottom() -> None:
    """Scrolling up releases the anchor; writing back down re-anchors."""

    async def scenario() -> None:
        log = Log(id="log")
        async with Host(log).run_test(size=(40, 6)) as pilot:
            for i in range(20):
                log.write(f"line {i}")
            await pilot.pause()
            log.scroll_to(y=3, animate=False, immediate=True)
            parked = log.scroll_offset.y
            assert parked < log.max_scroll_y  # not at the bottom anymore
            for i in range(5):
                log.write(f"more {i}")  # must not yank the reader back
            await pilot.pause()
            assert log.scroll_offset.y == parked
            # back to the bottom: the anchor is restored, writing follows again
            log.scroll_to(y=log.max_scroll_y, animate=False, immediate=True)
            await pilot.pause()
            log.write("tail")
            await pilot.pause()
            assert log.scroll_offset.y == log.max_scroll_y

    asyncio.run(scenario())


# ---------------------------------------------------------------- wrapping


def test_long_lines_wrap_inside_the_view() -> None:
    """A line wider than the view is split into wrapped rows, not cropped."""

    async def scenario() -> None:
        log = Log(id="log")
        async with Host(log).run_test(size=(10, 6)) as pilot:
            log.write(Text("abcdefghij" * 3))
            await pilot.pause()
            # every wrapped row is exactly the view width
            widths = {log.render_line(y).cell_length for y in range(3)}
            assert widths == {10}
            # and the full text survives across the rows
            joined = "".join(
                seg.text for seg in log.render_line(0) if not seg.control
            )
            assert joined.startswith("abcdefghij")

    asyncio.run(scenario())


# ---------------------------------------------------------------- selection


def test_get_selection_extracts_the_dragged_text() -> None:
    """What the clipboard picks up is exactly the selected plain text."""

    async def scenario() -> None:
        log = Log(id="log")
        async with Host(log).run_test(size=(40, 10)) as pilot:
            log.write("hello")
            log.write("world")
            await pilot.pause()
            selection = Selection.from_offsets(Offset(1, 0), Offset(3, 1))
            text, newline = log.get_selection(selection)  # type: ignore[misc]
            assert text == "ello\nwor"
            assert newline == "\n"

    asyncio.run(scenario())


def test_selection_is_highlighted_in_the_rendered_strip() -> None:
    """The dragged span carries the selection style; the rest doesn't."""

    async def scenario() -> None:
        log = Log(id="log")
        async with Host(log).run_test(size=(40, 10)) as pilot:
            log.write("hello world")
            await pilot.pause()
            selection = Selection.from_offsets(Offset(0, 0), Offset(5, 0))
            # fake the screen's bookkeeping so the widget sees a selection
            log.screen.selections = {log: selection}
            await pilot.pause()
            strip = log.render_line(0)
            sel_bg = log.screen.get_component_rich_style("screen--selection").bgcolor
            lit = "".join(
                seg.text for seg in strip
                if not seg.control and seg.style and seg.style.bgcolor == sel_bg
            )
            plain = "".join(
                seg.text for seg in strip
                if not seg.control and (not seg.style or seg.style.bgcolor != sel_bg)
            )
            # the dragged span is lit, the rest of the line is not
            assert lit == "hello"
            assert plain.startswith(" world")

    asyncio.run(scenario())


def test_strips_carry_offsets_so_a_drag_can_find_text() -> None:
    """Offset tagging is what makes the compositor map pointer → (line, col)."""

    async def scenario() -> None:
        log = Log(id="log")
        async with Host(log).run_test(size=(40, 6)) as pilot:
            for i in range(20):
                log.write(f"line {i}")
            await pilot.pause()
            log.scroll_to(y=5, animate=False, immediate=True, force=True)
            strip = log.render_line(0)  # the first visible line = virtual line 5
            offsets = [
                seg.style.meta["offset"] for seg in strip
                if seg.style and seg.style.meta and "offset" in seg.style.meta
            ]
            assert offsets, "strips must be offset-tagged"
            assert offsets[0] == (0, 5)  # (x, y) in log coordinates

    asyncio.run(scenario())

def test_resize_rewraps_the_transcript() -> None:
    """A narrower terminal re-wraps existing lines and refreshes the size."""

    async def scenario() -> None:
        log = Log(id="log")
        async with Host(log).run_test(size=(40, 10)) as pilot:
            log.write(Text("x" * 30))
            await pilot.pause()
            assert [len(r.plain) for r in log._rows] == [30]  # one wide row
            await pilot.resize_terminal(20, 10)
            await pilot.pause()
            rows = [r.plain for r in log._rows]
            assert rows == ["x" * 20, "x" * 10], rows  # re-wrapped at 20
            assert log.virtual_size.height == 2  # the size followed the wrap

    asyncio.run(scenario())
