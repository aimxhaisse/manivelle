"""The Textual TUI: prompt history, the app shell (headless pilot tests),
and interrupt repair."""

from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path

from pydantic import BaseModel
from textual import events
from manivelle.selectable_log import Log

from manivelle import banner
from manivelle.agent import Agent
from manivelle.tui import MAX_PROMPT_ROWS, ManivelleApp, PromptArea, PromptHistory
from manivelle.tools import Tool, ToolContext
from manivelle.types import Delta, ToolCallDelta


# ------------------------------------------------------------- prompt history


def test_history_prev_and_next_cycle() -> None:
    h = PromptHistory()
    h.add("first")
    h.add("second")
    assert h.prev("draft") == "second"
    assert h.prev() == "first"
    assert h.prev() == "first"  # no-op at the oldest entry
    assert h.next() == "second"
    assert h.next() == "draft"  # back on the live draft: restored verbatim
    assert h.next() is None  # no-op on the draft


def test_history_ignores_empty_and_repeats() -> None:
    h = PromptHistory()
    h.add("")
    h.add("same")
    h.add("same")
    assert h.entries == ["same"]


# ------------------------------------------------------------- app shell tests


class FakeProvider:
    """Streams canned delta chunks, one list per request."""

    model = "fake"
    base_url = "http://x"

    def __init__(self, chunks: list[list[Delta]]) -> None:
        self.chunks = chunks
        self.i = 0

    async def stream(self, messages, tools):
        for delta in self.chunks[self.i]:
            yield delta
        self.i += 1


class HangArgs(BaseModel):
    pass


class Hang(Tool[HangArgs]):
    """A tool that never returns: the interrupt test's suspension point."""

    args_model = HangArgs
    description = "hangs forever"

    async def run(self, args: HangArgs, ctx: ToolContext) -> str:  # pragma: no cover
        await asyncio.Event().wait()
        return ""


def _agent(tmp: Path, chunks: list[list[Delta]], tools: list | None = None) -> Agent:
    return Agent(FakeProvider(chunks), cwd=tmp, tools=tools if tools is not None else [])


ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")


def _plain(app: ManivelleApp) -> str:
    """The transcript without styling."""
    return ANSI.sub("", "\n".join(app.repl.screen.lines))


def _motd_plain(app: ManivelleApp) -> str:
    """The MOTD widget's text without styling (what the app renders into it)."""
    return ANSI.sub("", app._motd())


def test_submit_streams_response_into_transcript() -> None:
    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _agent(Path(tmp), [[Delta(text="hello world\n")]])
            app = ManivelleApp(agent)
            async with app.run_test(size=(80, 24)) as pilot:
                app.query_one("#input", PromptArea).insert("hi")
                await pilot.press("enter")  # enter submits
                assert app._turn is not None
                await app._turn.wait()
                await pilot.pause()
                plain = _plain(app)
                assert "❯ hi" in plain
                assert "hello world" in plain
                assert app.query_one("#input", PromptArea).text == ""

    asyncio.run(scenario())


def test_history_up_down_in_the_app() -> None:
    """up recalls at the top edge of the buffer, down walks back to the draft."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _agent(Path(tmp), [[Delta(text="ok\n")]])
            app = ManivelleApp(agent)
            async with app.run_test(size=(80, 24)) as pilot:
                area = app.query_one("#input", PromptArea)
                area.insert("first")
                await pilot.press("enter")
                await app._turn.wait()
                await pilot.pause()
                assert area.text == ""
                await pilot.press("up")  # recall at the top edge
                assert area.text == "first"
                await pilot.press("down")  # back on the live draft
                assert area.text == ""

    asyncio.run(scenario())


def test_slash_command_runs_without_a_turn() -> None:
    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _agent(Path(tmp), [])
            app = ManivelleApp(agent)
            async with app.run_test(size=(80, 24)) as pilot:
                app.query_one("#input", PromptArea).insert("/help")
                await pilot.press("enter")
                await pilot.pause()
                assert app._turn is None  # commands never start a turn
                assert "/tools" in _plain(app)

    asyncio.run(scenario())


def test_ctrl_c_interrupts_and_repairs_session() -> None:
    """ctrl+c cancels the turn, and a dangling tool call gets its answer,
    so the session log stays valid."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _agent(
                Path(tmp),
                [[Delta(tool_call=ToolCallDelta(index=0, id="c1", name="hang", arguments="{}"))]],
                tools=[Hang()],
            )
            app = ManivelleApp(agent)
            async with app.run_test(size=(80, 24)) as pilot:
                app.query_one("#input", PromptArea).insert("go")
                await pilot.press("enter")
                await pilot.pause()  # let the turn reach the hanging tool
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert "(interrupted)" in _plain(app)
                last = agent.session.entries[-1].message
                assert last["role"] == "tool" and last["content"] == "Interrupted by user."

    asyncio.run(scenario())

# ------------------------------------------------------------------- the MOTD


def test_motd_shows_art_and_the_run_facts() -> None:
    """The startup block carries the wordmark, the tagline, and the session."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _agent(Path(tmp), [])
            app = ManivelleApp(agent, "plain")
            async with app.run_test(size=(120, 30)) as pilot:
                motd = _motd_plain(app)
                assert banner.BANNER_TAGLINE in motd
                assert agent.provider.model in motd
                assert agent.session.path.name in motd

    asyncio.run(scenario())


def test_motd_flavors_are_selectable_and_animated() -> None:
    """Each flavor renders its own art; the animated ones change over time."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for flavor in ("wave", "breathe", "typeout"):
                agent = _agent(Path(tmp), [])
                app = ManivelleApp(agent, flavor)
                async with app.run_test(size=(120, 30)) as pilot:
                    frames = set()
                    for frame in range(4):
                        app._frame = frame
                        frames.add(app._motd())
                    assert len(frames) > 1, flavor  # the MOTD is alive
                    assert app.banner_flavor == flavor

    asyncio.run(scenario())


def test_motd_hides_once_the_user_types() -> None:
    """The art yields the screen to the transcript as soon as a prompt lands."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _agent(Path(tmp), [[Delta(text="hi\n")]])
            app = ManivelleApp(agent, "crank")
            async with app.run_test(size=(120, 30)) as pilot:
                assert app.query_one("#motd").styles.display != "none"
                app.query_one("#input", PromptArea).insert("go")
                await pilot.press("enter")
                await app._turn.wait()
                await pilot.pause()
                assert app.query_one("#motd").styles.display == "none"
                assert "❯ go" in _plain(app)

    asyncio.run(scenario())


def test_motd_none_falls_back_to_a_one_line_header() -> None:
    """`none` still says who's talking, just without the art."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_agent(Path(tmp), []), "none")
            async with app.run_test(size=(120, 30)) as pilot:
                motd = _motd_plain(app)
                assert "manivelle" in motd
                assert banner.BANNER_TAGLINE in motd

    asyncio.run(scenario())


def test_unknown_banner_flavor_degrades_to_plain() -> None:
    """A typo in the flag/config must not break the session."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_agent(Path(tmp), []), "definitely-not-a-flavor")
            async with app.run_test(size=(120, 30)) as pilot:
                assert app._motd()  # still renders
                assert banner.BANNER_TAGLINE in _motd_plain(app)

    asyncio.run(scenario())


# ------------------------------------------------------- scroll & prompt box


def _wheel(log: Log, kind: str, times: int = 1) -> None:
    """Post mouse-wheel events (the way a real scroll arrives)."""
    event = events.MouseScrollUp if kind == "up" else events.MouseScrollDown
    delta = -1 if kind == "up" else 1
    for _ in range(times):
        log.post_message(event(log, 5, 5, 0, delta, 4, False, False, False))


def _long_agent(tmp: Path, batches: int = 4, lines: int = 12) -> Agent:
    """An agent whose every turn writes `lines` lines (a scrolling transcript).

    Each turn needs its own canned chunk: `FakeProvider` hands out one list
    per request, so a single chunk would exhaust after the first turn.
    """
    text = "\n".join(f"line {i}" for i in range(lines)) + "\n"
    return _agent(tmp, [[Delta(text=text)] for _ in range(batches)])


async def _send(app: ManivelleApp, pilot: object, text: str) -> None:
    app.query_one("#input", PromptArea).insert(text)
    await pilot.press("enter")  # type: ignore[union-attr]
    assert app._turn is not None
    await app._turn.wait()
    await pilot.pause()  # type: ignore[union-attr]


def test_the_log_has_no_scrollbar() -> None:
    """The tail is always visible, so the scrollbar (and its gutter) go away."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_agent(Path(tmp), []))
            async with app.run_test(size=(80, 24)) as pilot:
                log = app.query_one("#log", Log)
                assert not log.show_vertical_scrollbar
                assert log.scrollbar_size_vertical == 0  # no columns reserved
                assert log.region.width == 80  # the log gets them all

    asyncio.run(scenario())


def test_output_follows_the_tail() -> None:
    """New output keeps the view pinned to the bottom."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_long_agent(Path(tmp)))
            async with app.run_test(size=(80, 24)) as pilot:
                log = app.query_one("#log", Log)
                for turn in range(3):
                    await _send(app, pilot, f"q{turn}")
                    assert log.scroll_offset.y >= log.max_scroll_y, turn  # pinned

    asyncio.run(scenario())


def test_scrolling_up_parks_the_view() -> None:
    """Scrolling up stops the follow: new output must not yank you back."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_long_agent(Path(tmp)))
            async with app.run_test(size=(80, 24)) as pilot:
                log = app.query_one("#log", Log)
                for turn in range(3):  # enough output to overflow the log
                    await _send(app, pilot, f"q{turn}")
                assert log.max_scroll_y > 0  # the transcript really scrolls
                _wheel(log, "up", 4)
                await pilot.pause()
                parked = log.scroll_offset.y
                assert parked < log.max_scroll_y  # we're not at the bottom
                await _send(app, pilot, "q9")
                assert log.scroll_offset.y == parked  # ... and it stayed put

    asyncio.run(scenario())


def test_scrolling_back_down_resumes_the_follow() -> None:
    """Returning to the bottom hands control back to the transcript."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_long_agent(Path(tmp)))
            async with app.run_test(size=(80, 24)) as pilot:
                log = app.query_one("#log", Log)
                for turn in range(3):
                    await _send(app, pilot, f"q{turn}")
                _wheel(log, "up", 4)
                await pilot.pause()
                _wheel(log, "down", 50)
                await pilot.pause()
                assert log.scroll_offset.y >= log.max_scroll_y  # back at the tail
                await _send(app, pilot, "q1")
                assert log.scroll_offset.y >= log.max_scroll_y  # and following again

    asyncio.run(scenario())


def test_the_prompt_starts_at_one_row_and_grows() -> None:
    """One row to start; it grows with the content, up to five."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_agent(Path(tmp), []))
            async with app.run_test(size=(80, 24)) as pilot:
                area = app.query_one("#input", PromptArea)
                await pilot.pause()
                assert area.region.height == 3  # one row + border
                for rows, expected in ((2, 4), (3, 5), (5, 7)):
                    area.text = "\n".join(f"line {i}" for i in range(rows))
                    await pilot.pause()
                    assert area.region.height == expected, rows

    asyncio.run(scenario())


def test_the_prompt_grows_for_wrapped_lines_too() -> None:
    """A long line that soft-wraps grows the box: visual rows, not newlines."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_agent(Path(tmp), []))
            async with app.run_test(size=(40, 24)) as pilot:
                area = app.query_one("#input", PromptArea)
                await pilot.pause()
                assert area.region.height == 3  # one row + border
                # 100 chars at ~38 usable columns wrap to three visual rows,
                # with no explicit newline in sight
                area.text = "x" * 100
                await pilot.pause()
                assert area.wrapped_document.height == 3
                assert area.region.height == 5, "the box did not grow for the wrap"

    asyncio.run(scenario())


def test_the_prompt_refits_when_the_terminal_changes_width() -> None:
    """A narrower terminal re-wraps the text, and the box follows."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_agent(Path(tmp), []))
            async with app.run_test(size=(80, 24)) as pilot:
                area = app.query_one("#input", PromptArea)
                area.text = "y" * 50
                await pilot.pause()
                assert area.region.height == 3  # fits on one row at 80 cols
                await pilot.resize_terminal(40, 24)
                await pilot.pause()
                await pilot.pause()
                assert area.wrapped_document.height > 1  # it wrapped now
                assert area.region.height > 3, "the box did not refit after resize"

    asyncio.run(scenario())


def test_ctrl_a_and_ctrl_e_jump_to_the_ends_of_the_prompt() -> None:
    """ctrl+a/ctrl+e span the whole prompt; Home/End stay line-local."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_agent(Path(tmp), []))
            async with app.run_test(size=(80, 24)) as pilot:
                area = app.query_one("#input", PromptArea)
                area.text = "first line\nsecond line\nthird line"
                area.cursor_location = (1, 3)  # middle of the buffer
                await pilot.pause()

                await pilot.press("ctrl+a")
                assert area.cursor_location == (0, 0), "ctrl+a must reach the start"

                area.cursor_location = (1, 3)
                await pilot.press("ctrl+e")
                assert area.cursor_location == (2, len("third line")), "ctrl+e must reach the end"

                # Home/End keep their line-local meaning
                area.cursor_location = (1, 5)
                await pilot.press("home")
                assert area.cursor_location == (1, 0)
                await pilot.press("end")
                assert area.cursor_location == (1, len("second line"))

    asyncio.run(scenario())


def test_the_prompt_stops_growing_and_scrolls_instead() -> None:
    """Past the cap the box holds still; the text scrolls inside it."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_agent(Path(tmp), []))
            async with app.run_test(size=(80, 24)) as pilot:
                area = app.query_one("#input", PromptArea)
                capped = MAX_PROMPT_ROWS + 2  # + border rows
                area.text = "\n".join(f"line {i}" for i in range(MAX_PROMPT_ROWS + 4))
                await pilot.pause()
                assert area.region.height == capped  # it stopped growing
                assert area.virtual_size.height > MAX_PROMPT_ROWS  # ... with more inside
                # the caret stays visible: moving to the last line scrolls it in
                area.cursor_location = (MAX_PROMPT_ROWS + 3, 6)
                await pilot.pause()
                top, bottom = area._visible_line_indices
                assert top <= area.cursor_location[0] < bottom

    asyncio.run(scenario())


def test_the_motd_timer_stops_when_the_flavor_is_still() -> None:
    """A still flavor (plain/none) must not run an animation clock at all."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for flavor in ("plain", "none"):
                app = ManivelleApp(_agent(Path(tmp), []), flavor)
                async with app.run_test(size=(120, 30)) as pilot:
                    await pilot.pause()
                    assert app._motd_timer is None, flavor

    asyncio.run(scenario())


def test_the_motd_timer_runs_for_animated_flavors() -> None:
    """An animated flavor gets a clock, and `typeout` keeps it after settling."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for flavor in ("wave", "breathe", "typeout"):
                app = ManivelleApp(_agent(Path(tmp), []), flavor)
                async with app.run_test(size=(120, 30)) as pilot:
                    await pilot.pause()
                    assert app._motd_timer is not None, flavor

    asyncio.run(scenario())


def test_typeout_runs_once_then_keeps_shimmering() -> None:
    """The intro plays, then the word stays animated (as wave) — not frozen."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_agent(Path(tmp), []), "typeout")
            async with app.run_test(size=(120, 30)) as pilot:
                await pilot.pause()
                settle = banner.settle_frame(banner.wordmark(0))
                seen = set()
                for frame in range(settle + 1, settle + 7):
                    app._frame = frame
                    seen.add(app._motd())
                assert len(seen) > 1  # still moving after the intro
                # and the word is fully revealed by then
                motd = _motd_plain(app)
                assert banner.BANNER_TAGLINE in motd

    asyncio.run(scenario())


# ------------------------------------------------------------- select & copy


def test_drag_select_then_ctrl_c_copies() -> None:
    """A drag in the transcript selects; ctrl+c copies the selection."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = ManivelleApp(_long_agent(Path(tmp)))
            async with app.run_test(size=(80, 24)) as pilot:
                await _send(app, pilot, "q0")
                log = app.query_one(Log)
                region = log.region
                y = region.y + 2  # a transcript line (row 1 is the blank separator)
                def mouse(cls: type, x: int) -> events.Event:
                    return cls(log, x, y, 0, 0, 1, False, False, False)
                app.post_message(mouse(events.MouseDown, region.x + 1))
                await pilot.pause()
                app.post_message(mouse(events.MouseMove, region.x + 6))
                await pilot.pause()
                app.post_message(mouse(events.MouseUp, region.x + 6))
                await pilot.pause()
                selected = app.screen.get_selected_text()
                assert selected, "the drag should have selected some text"
                app._clipboard = ""  # reset, so the copy is observable
                await pilot.press("ctrl+c")
                assert app._clipboard == selected

    asyncio.run(scenario())
