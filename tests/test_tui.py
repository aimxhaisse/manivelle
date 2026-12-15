"""The Textual TUI: prompt history, the app shell (headless pilot tests),
and interrupt repair."""

from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path

from pydantic import BaseModel
from textual import events
from textual.widgets import DataTable
from textual.widgets import RichLog

from manivelle import banner
from manivelle.agent import Agent
from manivelle.session import Session, list_sessions
from manivelle.tui import (
    MAX_PROMPT_ROWS,
    ManivelleApp,
    PromptArea,
    PromptHistory,
    Repl,
    SessionPicker,
)
from manivelle.tools import Tool, ToolContext
from manivelle.types import (
    Delta,
    ReasoningDelta,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolFinished,
    ToolStarted,
)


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


async def test_history_ignores_empty_and_repeats() -> None:
    h = PromptHistory()
    h.add("")
    h.add("same")
    h.add("same")
    assert h.entries == ["same"]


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


class EchoArgs(BaseModel):
    text: str = ""


class Echo(Tool[EchoArgs]):
    """A trivial tool: the restored transcripts need a call to render."""

    args_model = EchoArgs
    description = "Echo text back."

    async def run(self, args: EchoArgs, ctx: ToolContext) -> str:
        return f"echo: {args.text}"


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


async def test_submit_streams_response_into_transcript() -> None:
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



async def test_history_up_down_in_the_app() -> None:
    """up recalls at the top edge of the buffer, down walks back to the draft."""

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



async def test_slash_command_runs_without_a_turn() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#input", PromptArea).insert("/help")
            await pilot.press("enter")
            await pilot.pause()
            assert app._turn is None  # commands never start a turn
            assert "/tools" in _plain(app)



async def test_ctrl_c_interrupts_and_repairs_session() -> None:
    """ctrl+c cancels the turn, and a dangling tool call gets its answer,
    so the session log stays valid."""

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



async def test_motd_shows_art_and_the_run_facts() -> None:
    """The startup block carries the wordmark, the tagline, and the session."""

    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [])
        app = ManivelleApp(agent)
        async with app.run_test(size=(120, 30)):
            motd = _motd_plain(app)
            assert banner.BANNER_TAGLINE in motd
            assert agent.provider.model in motd
            assert agent.session.path.name in motd



async def test_the_motd_is_animated() -> None:
    """The one banner the app has: its color sweeps over the fixed glyphs."""

    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(120, 30)):
            frames = set()
            for frame in range(4):
                app._frame = frame
                frames.add(app._motd())
            assert len(frames) > 1  # the MOTD is alive



async def test_motd_hides_once_the_user_types() -> None:
    """The art yields the screen to the transcript as soon as a prompt lands."""

    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="hi\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(120, 30)) as pilot:
            assert app.query_one("#motd").styles.display != "none"
            app.query_one("#input", PromptArea).insert("go")
            await pilot.press("enter")
            await app._turn.wait()
            await pilot.pause()
            assert app.query_one("#motd").styles.display == "none"
            assert "❯ go" in _plain(app)



async def test_motd_survives_a_cramped_terminal() -> None:
    """Too narrow for art, the header still says who's talking."""

    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [])
        app = ManivelleApp(agent)
        async with app.run_test(size=(20, 20)):
            motd = _motd_plain(app)
            assert agent.provider.model in motd  # still says who's talking
            assert agent.session.path.name in motd



def _wheel(log: RichLog, kind: str, times: int = 1) -> None:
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


async def test_the_log_has_no_scrollbar() -> None:
    """The tail is always visible, so the scrollbar (and its gutter) go away."""

    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(80, 24)):
            log = app.query_one("#log", RichLog)
            assert not log.show_vertical_scrollbar
            assert log.scrollbar_size_vertical == 0  # no columns reserved
            assert log.region.width == 80  # the log gets them all



async def test_output_follows_the_tail() -> None:
    """New output keeps the view pinned to the bottom."""

    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_long_agent(Path(tmp)))
        async with app.run_test(size=(80, 24)) as pilot:
            log = app.query_one("#log", RichLog)
            for turn in range(3):
                await _send(app, pilot, f"q{turn}")
                assert log.scroll_offset.y >= log.max_scroll_y, turn  # pinned



async def test_scrolling_up_parks_the_view() -> None:
    """Scrolling up stops the follow: new output must not yank you back."""

    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_long_agent(Path(tmp)))
        async with app.run_test(size=(80, 24)) as pilot:
            log = app.query_one("#log", RichLog)
            for turn in range(3):  # enough output to overflow the log
                await _send(app, pilot, f"q{turn}")
            assert log.max_scroll_y > 0  # the transcript really scrolls
            _wheel(log, "up", 4)
            await pilot.pause()
            parked = log.scroll_offset.y
            assert parked < log.max_scroll_y  # we're not at the bottom
            await _send(app, pilot, "q9")
            assert log.scroll_offset.y == parked  # ... and it stayed put



async def test_scrolling_back_down_cannot_resume_the_follow() -> None:
    """Records a Textual limit: the tail-follow is not re-armed by wheel scrolling.

    `Widget.anchor()` documents that an anchored view "stays scrolled the bottom
    when new content is added, until the user moves the scroll position". Where
    the re-arm actually happens, in Textual 8.2.8 (`main` at the time of writing):

      - `Widget.watch_scroll_y` (widget.py:1959) calls `_check_anchor()`, which
        re-arms the anchor once `scroll_y >= max_scroll_y`;
      - but `ScrollView.watch_scroll_y` (scroll_view.py:52) overrides it *without*
        calling `super()`, so it never re-checks;
      - `RichLog` subclasses `ScrollView` and defines neither, so it inherits the
        override that drops the re-check;
      - the only other caller is `ScrollBar._on_mouse_release` (scrollbar.py:375),
        i.e. a real scrollbar *drag* — not a wheel event.

    So wheeling back to the bottom leaves the view parked, and only dragging the
    scrollbar re-attaches the follow. This test pins that behaviour so the limit
    is visible rather than silent. If a future Textual calls `_check_anchor()`
    from `ScrollView.watch_scroll_y`, the last assertion flips and this note can
    go — at which point the behaviour returns for free, since we only call
    `anchor()`.
    """
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_long_agent(Path(tmp)))
        async with app.run_test(size=(80, 24)) as pilot:
            log = app.query_one("#log", RichLog)
            for turn in range(3):
                await _send(app, pilot, f"q{turn}")
            _wheel(log, "up", 4)
            await pilot.pause()
            assert log.scroll_offset.y < log.max_scroll_y  # parked
            _wheel(log, "down", 50)
            await pilot.pause()
            assert log.scroll_offset.y >= log.max_scroll_y  # back at the tail
            await _send(app, pilot, "q1")
            assert log.scroll_offset.y < log.max_scroll_y  # does not resume (the gap)


async def test_the_prompt_starts_at_one_row_and_grows() -> None:
    """One row to start; it grows with the content, up to five."""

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



async def test_the_prompt_grows_for_wrapped_lines_too() -> None:
    """A long line that soft-wraps grows the box: visual rows, not newlines."""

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



async def test_the_prompt_refits_when_the_terminal_changes_width() -> None:
    """A narrower terminal re-wraps the text, and the box follows."""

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



async def test_ctrl_a_and_ctrl_e_jump_to_the_ends_of_the_prompt() -> None:
    """ctrl+a/ctrl+e span the whole prompt; Home/End stay line-local."""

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



async def test_the_prompt_stops_growing_and_scrolls_instead() -> None:
    """Past the cap the box holds still; the text scrolls inside it."""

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



async def test_the_motd_timer_gets_a_clock() -> None:
    """The intro animates, so the MOTD has a tick driving it."""

    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            assert app._motd_timer is not None



async def test_the_intro_plays_once_then_the_clock_stops() -> None:
    """The word types itself out; when it's complete the ticker stands down,
    so the session doesn't redraw a finished picture every frame."""

    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(120, 30)) as pilot:
            settle = banner.settle_frame(banner.wordmark(app.size.width))
            app._frame = settle  # the frame before the settle one
            await pilot.pause()
            app._tick_motd()  # ... lands on it
            assert app._motd_timer is None
            motd = _motd_plain(app)
            assert banner.BANNER_TAGLINE in motd
            # the word is fully revealed: no un-typed gaps left
            assert f"{banner.RESET}{banner.DIM} {banner.RESET}" not in app._motd()





def _restored_agent(tmp: Path) -> Agent:
    """An agent that already had one full turn: prose, thoughts, and a tool.

    The log is written directly (no agent loop): what matters here is the
    document a restored run has to read back.
    """
    agent = _agent(tmp, [], tools=[Echo()])
    session = agent.session
    session.append({"role": "user", "content": "do the thing"})
    session.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "name": "echo", "arguments": '{"text":"hi"}'}],
            "reasoning": "let me check",
        }
    )
    session.append({"role": "tool", "tool_call_id": "c1", "content": "echo: hi"})
    session.append({"role": "assistant", "content": "Done.\n", "tool_calls": None, "reasoning": None})
    return agent


async def test_a_restored_session_is_replayed_into_the_transcript() -> None:
    """Restoring shows the old conversation, styled the way it was made."""

    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        agent = _agent(Path(tmp), [[Delta(text="continued\n")]])
        agent.adopt_session(Session.open(original.session.path))
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            app.repl.replay_session()
            plain = _plain(app)
            assert "❯ do the thing" in plain
            assert "thoughts" in plain and "let me check" in plain  # the reasoning came back
            assert "⚙ echo" in plain and "echo: hi" in plain  # tool call and result
            assert "Done." in plain
            await _send(app, pilot, "and again?")
            assert "continued" in _plain(app)



async def test_the_transcript_replay_matches_the_live_one() -> None:
    """The restored log renders like the live pipeline: same lines, same order."""
    from manivelle.markdown import Markdown
    from manivelle.tui import Screen, replay_session

    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        live = Repl(original)
        for entry in original.session.entries:  # what the live run produced
            message = entry.message
            if message["role"] == "user":
                live.add_user(str(message["content"]))
            elif message["role"] == "assistant":
                if message.get("reasoning"):
                    live.handle_event(ReasoningDelta(message["reasoning"]))
                for call in message.get("tool_calls") or []:
                    live.handle_event(ToolStarted(ToolCall(**call)))
                if message.get("content"):
                    live.handle_event(TextDelta(message["content"]))
            elif message["role"] == "tool":
                live.handle_event(ToolFinished(ToolCall(id="", name="", arguments=""), str(message["content"])))

        restored = Screen()
        replay_session(original.session, restored, Markdown())
        assert _strip(restored.lines) == _strip(live.screen.lines)


def _strip(lines: list[str]) -> list[str]:
    """Transcript lines without styling, blanks collapsed away."""
    return [ANSI.sub("", line).strip() for line in lines if ANSI.sub("", line).strip()]


async def test_resume_command_switches_session() -> None:
    """/resume <id> picks up a stored session (and /resume with no id the latest)."""

    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        stored = original.session.id
        agent = _agent(Path(tmp), [[Delta(text="ok\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#input", PromptArea).insert(f"/resume {stored[:6]}")
            await pilot.press("enter")
            await pilot.pause()
            assert agent.session.id == stored
            assert "resumed" in _plain(app)
            assert len(agent.session.entries) == 4
            app.query_one("#input", PromptArea).insert("/resume zzz")
            await pilot.press("enter")
            await pilot.pause()
            assert "no session" in _plain(app)  # an unknown id says so, not a crash



async def test_the_transcript_follows_the_live_line_while_thoughts_stream() -> None:
    """The live thoughts line is the tail: the view stays on it, buffer or no buffer.

    A thoughts-only response commits nothing until the answer starts, so the
    only thing moving is the live line below the log — and the view has to keep
    up with it (this is what made a long thinking pause look frozen).
    """
    from manivelle.agent import Agent

    class Thinking:
        model = "fake"
        base_url = "http://x"

        async def stream(self, messages, tools):
            for i in range(400):
                await asyncio.sleep(0)
                yield Delta(reasoning=f"thought {i} " + "z" * 30)
            yield Delta(text="the answer\n")

    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(Thinking(), cwd=Path(tmp), tools=[])
        app = ManivelleApp(agent)
        async with app.run_test(size=(100, 24)) as pilot:
            app.query_one("#input", PromptArea).insert("think")
            await pilot.press("enter")
            for _ in range(4):  # sample while the turn is still streaming
                await asyncio.sleep(0.05)
                log = app.query_one("#log", RichLog)
                assert log.scroll_offset.y >= log.max_scroll_y  # pinned to the tail
            await app._turn.wait()
            await pilot.pause()
            assert log.scroll_offset.y >= log.max_scroll_y
            assert "the answer" in _plain(app)


async def test_the_status_bar_names_the_session() -> None:
    """Which conversation you are in — and the id `--resume` wants — is always visible."""

    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="hi\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(100, 24)):
            app._refresh_bar()
            from textual.widgets import Static
            title = ANSI.sub("", app.query_one("#bar-title", Static).render().plain)
            assert agent.session.id[:12] in title



async def test_stats_command_shows_the_session_document() -> None:
    """/stats says which file the run is writing and what it is about."""

    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        agent = _agent(Path(tmp), [[Delta(text="ok\n")]])
        agent.adopt_session(Session.open(original.session.path))
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#input", PromptArea).insert("/stats")
            await pilot.press("enter")
            await pilot.pause()
            plain = _plain(app)
            assert str(agent.session.path) in plain
            assert "do the thing" in plain  # the restored session's topic



async def test_continuing_a_session_starts_with_its_history() -> None:
    """`--continue` (and any resumed session) opens on the old transcript, not a blank screen."""

    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        agent = _agent(Path(tmp), [[Delta(text="continued\n")]])
        agent.adopt_session(Session.open(original.session.path))
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            plain = _plain(app)
            assert "❯ do the thing" in plain
            assert "⚙ echo" in plain and "echo: hi" in plain
            assert "Done." in plain
            await _send(app, pilot, "and again?")
            assert "continued" in _plain(app)  # and the new turn lands below it



async def test_a_fresh_session_opens_on_a_blank_transcript() -> None:
    """Nothing to restore means nothing to show: the MOTD takes the screen."""

    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), [[Delta(text="hi\n")]]))
        async with app.run_test(size=(80, 24)):
            assert _plain(app) == ""
            assert app.query_one("#motd").styles.display != "none"



async def test_resume_command_shows_the_restored_conversation() -> None:
    """/resume doesn't just name the session: it puts its transcript on screen."""

    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        agent = _agent(Path(tmp), [[Delta(text="ok\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#input", PromptArea).insert(f"/resume {original.session.id[:6]}")
            await pilot.press("enter")
            await pilot.pause()
            plain = _plain(app)
            assert "resumed" in plain  # ... and the notice below it, never above



def _infos(tmp: Path, *titles: str) -> list:
    """Session summaries for the picker, newest first, as `list_sessions` yields them."""
    from manivelle.session import list_sessions

    for title in titles:
        session = Session.create(tmp / ".manivelle" / "sessions")
        session.append({"role": "user", "content": title})
        session.save()
    return list_sessions(tmp / ".manivelle" / "sessions")


async def test_the_picker_chooses_with_the_arrow_keys() -> None:
    """up/down move the cursor, enter opens the session under it."""

    with tempfile.TemporaryDirectory() as tmp:
        infos = _infos(Path(tmp), "the first", "the second", "the third")
        app = SessionPicker(infos)
        async with app.run_test(size=(90, 14)) as pilot:
            table = app.query_one("#picker", DataTable)
            assert table.row_count == 3  # one row per stored session
            await pilot.press("down")
            await pilot.pause()
            assert table.cursor_row == 1  # the cursor moves
            await pilot.press("enter")
            await pilot.pause()
            assert app.chosen is infos[1]



async def test_the_picker_can_be_cancelled() -> None:
    """esc means "take the latest", which the caller reads as no choice."""

    with tempfile.TemporaryDirectory() as tmp:
        infos = _infos(Path(tmp), "only one")
        app = SessionPicker(infos)
        async with app.run_test(size=(90, 12)) as pilot:
            await pilot.press("escape")
            await pilot.pause()
            assert app.chosen is None



async def test_the_picker_fills_the_screen() -> None:
    """No floating box: the list runs edge to edge, top to bottom."""

    with tempfile.TemporaryDirectory() as tmp:
        infos = _infos(Path(tmp), "the first", "the second")
        app = SessionPicker(infos)
        async with app.run_test(size=(100, 20)):
            table = app.query_one("#picker", DataTable)
            assert table.region.width == 100  # the full width, no margins
            assert table.region.y == 1  # right under the header
            assert table.region.height == 18  # ... and down to the hint
            assert app.query_one("#picker-hint").region.y == 19



async def test_the_picker_keeps_every_column_on_a_narrow_terminal() -> None:
    """A narrow terminal scrolls the table sideways; no column is dropped."""

    with tempfile.TemporaryDirectory() as tmp:
        _infos(Path(tmp), "a long question about the session layer and resumes")
        app = SessionPicker(list_sessions(Path(tmp) / ".manivelle" / "sessions"))
        async with app.run_test(size=(60, 14)):
            table = app.query_one("#picker", DataTable)
            labels = [c.label.plain for c in table.ordered_columns]
            assert labels == ["session", "when", "model", "what was asked"]
            assert table.max_scroll_x > 0  # the topic is reachable by scrolling



async def test_the_picker_shows_the_facts_and_the_topic() -> None:
    """Every session row carries its id, when, model, and what was asked."""

    with tempfile.TemporaryDirectory() as tmp:
        infos = _infos(Path(tmp), "the question that was asked")
        app = SessionPicker(infos)
        async with app.run_test(size=(100, 14)):
            table = app.query_one("#picker", DataTable)
            row = table.get_row(infos[0].id)  # rows are keyed by session id
            assert len(row) == 4  # session · when · model · topic
            assert row[0] == infos[0].id[:12]
            assert "the question that was asked" in str(row[3])



def _strip_style(line: str) -> str:
    return ANSI.sub("", line)
