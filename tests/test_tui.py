"""The Textual TUI: headless pilot tests of the app shell — streaming into
the transcript, the prompt box, history, interrupt repair, and the session
picker. The scenario is always the test; no wrappers."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from pydantic import BaseModel

from manivelle.agent import Agent
from manivelle.session import Session, list_sessions
from manivelle.tui import (
    MAX_PROMPT_ROWS,
    Assistant,
    Block,
    ManivelleApp,
    PromptArea,
    PromptHistory,
    SessionPicker,
    details_of,
)
from manivelle.tools import IntentArg, Tool, ToolContext
from manivelle.types import Delta, Intent, ToolCall, ToolCallDelta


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
    limit: int = 10  # a second argument, so a block has a row to fold
    intent: IntentArg


class Echo(Tool[EchoArgs]):
    """A trivial tool: the restored transcripts need a call to render."""

    args_model = EchoArgs
    description = "Echo text back."
    intent = Intent(what="echo", where="args.text")

    async def run(self, args: EchoArgs, ctx: ToolContext) -> str:
        return f"echo: {args.text}"


class HangArgs(BaseModel):
    pass


class Hang(Tool[HangArgs]):
    """A tool that never returns: the interrupt test's suspension point."""

    args_model = HangArgs
    description = "hangs forever"
    intent = Intent(what="hang")

    async def run(self, args: HangArgs, ctx: ToolContext) -> str:  # pragma: no cover
        await asyncio.Event().wait()
        return ""


def _agent(tmp: Path, chunks: list[list[Delta]], tools: list | None = None) -> Agent:
    return Agent(FakeProvider(chunks), cwd=tmp, tools=tools if tools is not None else [])


def _call_delta(text: str) -> Delta:
    """A streamed call to the `Echo` tool, account included (the shape the agent assembles)."""
    arguments = {"text": text, "intent": {"what": f"echo {text} back", "where": "args.text"}}
    return Delta(tool_call=ToolCallDelta(index=0, id="c1", name="echo", arguments=json.dumps(arguments)))


def _blocks(app: ManivelleApp, kind: str) -> list[Block]:
    return list(app.query(f".{kind}"))


def _block_text(root) -> str:
    """A mounted widget's text, leaf renderables included (what the reader sees)."""
    import io

    from rich.console import Console

    buf = io.StringIO()
    console = Console(file=buf, width=80, force_terminal=False, highlight=False)
    leaves = [w for w in root.walk_children() if not w.children] or [root]
    for widget in leaves:
        console.print(widget.render())
    return buf.getvalue()


async def _send(app: ManivelleApp, pilot, text: str) -> None:
    app.query_one("#prompt", PromptArea).insert(text)
    await pilot.press("enter")
    assert app._turn is not None
    await app._turn.wait()
    await pilot.pause()


async def test_submit_streams_response_into_transcript() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="hello world\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await _send(app, pilot, "hi")
            user, assistant = _blocks(app, "user"), _blocks(app, "assistant")
            assert len(user) == 1 and user[0].source == "hi"
            assert len(assistant) == 1 and assistant[0].text == "hello world\n"


async def test_streamed_output_keeps_every_line_its_own() -> None:
    """Markdown paragraphs would join soft-wrapped lines; a transcript must
    not. Chunks may split anywhere, even mid-word, and the lines still land
    one per row — code fences pass through untouched."""
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(80, 24)) as pilot:
            md = Assistant()
            await app.query_one("#transcript").mount(md)
            for chunk in ["Hello wor", "ld\nsecond line\n\n```\ncode('x')\n```\n\nfinal li"]:
                await md.feed(chunk)
            await md.close()
            assert md.text == "Hello world\nsecond line\n\n```\ncode('x')\n```\n\nfinal li"
            rendered = _block_text(md)
            assert "Hello world\nsecond line" in rendered  # the lines stayed lines
            assert "code('x')" in rendered  # the fence rendered too
            assert app.query_one("#prompt", PromptArea).text == ""


async def test_the_three_kinds_get_their_own_blocks() -> None:
    """Thinking, tool call, and output are separate blocks — the transcript
    differentiates them by widget, not by ANSI escapes inside one buffer."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(
            Path(tmp),
            [
                [
                    Delta(reasoning="let me check"),
                    Delta(text="on it\n"),
                    _call_delta("hey"),
                ],
                [Delta(text="done")],
            ],
            tools=[Echo()],
        )
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await _send(app, pilot, "go")
            thinking, tools, assistants = _blocks(app, "thinking"), _blocks(app, "tool"), _blocks(app, "assistant")
            assert "let me check" in thinking[0].source
            assert tools[0].call is not None and tools[0].call.name == "echo"
            assert "echo: hey" in tools[0].source  # the result landed in the same block
            assert len(assistants) == 2  # text before the call, text after: two blocks
            assert "done" in assistants[1].text


async def test_a_tool_block_shows_its_intent_and_hides_the_output() -> None:
    """The one line the tool declared for the call, with the output held back:
    the transcript reads as the shape of the work, not as a log."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[_call_delta("hey"), Delta(text="done")]], tools=[Echo()])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await _send(app, pilot, "go")
            tool = _blocks(app, "tool")[0]
            rendered = _block_text(tool)
            assert "echo hey back" in rendered  # the model's account, in place of the arguments
            assert "echo: hey" not in rendered  # ... and the output is not drawn
            assert "hidden" in rendered  # but the reader is told what is behind it


async def test_ctrl_t_shows_the_trace_for_the_whole_transcript() -> None:
    """The toggle is live, not just for what comes next: every block on screen
    flips, and flipping back hides the output again."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[_call_delta("hey"), Delta(text="done")]], tools=[Echo()])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await _send(app, pilot, "go")
            tool = _blocks(app, "tool")[0]
            assert "echo: hey" not in _block_text(tool)
            await pilot.press("ctrl+t")
            await pilot.pause()
            assert tool.trace and "echo: hey" in _block_text(tool)
            assert any("tool trace on" in block.source for block in _blocks(app, "notice"))
            await pilot.press("ctrl+t")
            await pilot.pause()
            assert not tool.trace and "echo: hey" not in _block_text(tool)


async def test_an_error_is_shown_whether_the_trace_is_on_or_not() -> None:
    """A failed call is the one output worth reading without asking for it."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[_call_delta("hey"), Delta(text="done")]], tools=[Echo()])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            tool = await app._add_tool_call(ToolCall(id="c9", name="echo", arguments='{"text": "x"}'))
            tool.set("Error: boom")
            assert "Error: boom" in _block_text(tool)


async def test_the_trace_toggle_survives_into_a_restored_transcript() -> None:
    """Replaying a session keeps whatever the reader last chose."""
    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        agent = _agent(Path(tmp), [[Delta(text="continued\n")]])
        agent.adopt_session(Session.open(original.session.path))
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            assert "echo: hi" not in _block_text(_blocks(app, "tool")[0])  # off by default
            await pilot.press("ctrl+t")
            await pilot.pause()
            tool = _blocks(app, "tool")[0]
            assert tool.trace and "echo: hi" in _block_text(tool)


async def test_history_up_down_in_the_app() -> None:
    """ctrl+p recalls at the top of history, ctrl+n walks back to the draft."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="ok\n")], [Delta(text="ok\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            area = app.query_one("#prompt", PromptArea)
            area.insert("first")
            await pilot.press("enter")
            await app._turn.wait()
            await pilot.pause()
            assert area.text == ""
            await pilot.press("ctrl+p")  # recall
            assert area.text == "first"
            await pilot.press("ctrl+n")  # back on the live draft
            assert area.text == ""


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


async def test_slash_command_runs_without_a_turn() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#prompt", PromptArea).insert("/help")
            await pilot.press("enter")
            await pilot.pause()
            assert app._turn is None  # commands never start a turn
            assert any("/tools" in block.source for block in _blocks(app, "notice"))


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
            app.query_one("#prompt", PromptArea).insert("go")
            await pilot.press("enter")
            await pilot.pause()  # let the turn reach the hanging tool
            await pilot.press("ctrl+c")
            await pilot.pause()
            assert any("(interrupted)" in block.source for block in _blocks(app, "notice"))
            last = agent.session.entries[-1].message
            assert last["role"] == "tool" and last["content"] == "Interrupted by user."


async def test_ctrl_j_inserts_a_newline_and_enter_sends() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="multi\nline\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            area = app.query_one("#prompt", PromptArea)
            area.insert("one")
            await pilot.press("ctrl+j")
            assert area.text == "one\n"
            area.insert("two")
            await _send(app, pilot, "")  # enter on the two-line prompt
            assert area.text == ""
            assert _blocks(app, "user")[0].source == "one\ntwo"


async def test_the_prompt_starts_at_one_row_and_grows() -> None:
    """One row to start; it grows with the content, up to five."""
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(80, 24)) as pilot:
            area = app.query_one("#prompt", PromptArea)
            await pilot.pause()
            assert area.region.height == 3  # one row + border
            for rows, expected in ((2, 4), (3, 5), (5, 7)):
                area.text = "\n".join(f"line {i}" for i in range(rows))
                await pilot.pause()
                assert area.region.height == expected, rows


async def test_the_prompt_stops_growing_and_scrolls_instead() -> None:
    """Past the cap the box holds still; the text scrolls inside it."""
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(80, 24)) as pilot:
            area = app.query_one("#prompt", PromptArea)
            area.text = "\n".join(f"line {i}" for i in range(MAX_PROMPT_ROWS + 4))
            await pilot.pause()
            assert area.region.height == MAX_PROMPT_ROWS + 2  # it stopped growing
            assert area.virtual_size.height > MAX_PROMPT_ROWS  # ... with more inside


async def test_the_transcript_follows_the_tail() -> None:
    """New output keeps the view pinned to the bottom."""
    with tempfile.TemporaryDirectory() as tmp:
        text = "\n".join(f"line {i}" for i in range(40)) + "\n"
        agent = _agent(Path(tmp), [[Delta(text=text)] for _ in range(6)])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            transcript = app.query_one("#transcript")
            for turn in range(3):
                await _send(app, pilot, f"q{turn}")
                assert transcript.scroll_offset.y >= transcript.max_scroll_y, turn


async def test_scrolling_up_parks_the_view_and_coming_back_resumes() -> None:
    """Reading back is never yanked to the tail; scrolling back down
    resumes the follow (this is what stock `anchor()` gets wrong)."""
    with tempfile.TemporaryDirectory() as tmp:
        text = "\n".join(f"line {i}" for i in range(40)) + "\n"
        agent = _agent(Path(tmp), [[Delta(text=text)] for _ in range(6)])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            transcript = app.query_one("#transcript")
            for turn in range(3):
                await _send(app, pilot, f"q{turn}")
            from textual import events

            for _ in range(3):
                transcript.post_message(events.MouseScrollUp(transcript, 5, 5, 0, -1, 4, False, False, False))
            await pilot.pause()
            parked = transcript.scroll_offset.y
            assert parked < transcript.max_scroll_y  # we're off the tail
            await _send(app, pilot, "q9")
            assert transcript.scroll_offset.y == parked  # new output did not yank
            for _ in range(200):
                transcript.post_message(events.MouseScrollDown(transcript, 5, 5, 0, 1, 4, False, False, False))
            await pilot.pause()
            await pilot.pause()
            assert transcript.scroll_offset.y >= transcript.max_scroll_y  # back at the bottom
            await _send(app, pilot, "q10")
            assert transcript.scroll_offset.y >= transcript.max_scroll_y  # follow resumed


async def test_the_first_message_starts_at_the_top() -> None:
    """Regression for Textualize/textual#6652: an anchored view shorter than
    its viewport pushes the first message to the bottom of the screen."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="short reply\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await _send(app, pilot, "hi")
            user = _blocks(app, "user")[0]
            assert user.region.y <= 1  # at the top of the transcript, not the bottom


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
    """Restoring shows the old conversation, as blocks of every kind."""
    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        agent = _agent(Path(tmp), [[Delta(text="continued\n")]])
        agent.adopt_session(Session.open(original.session.path))
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            assert _blocks(app, "user")[0].source == "do the thing"
            assert "let me check" in _blocks(app, "thinking")[0].source
            tool = _blocks(app, "tool")[0]
            assert tool.call is not None and tool.call.name == "echo"
            assert "echo: hi" in tool.source
            assert "Done." in _blocks(app, "assistant")[0].text
            await _send(app, pilot, "and again?")
            assert "continued" in _blocks(app, "assistant")[-1].text


async def test_resume_command_switches_session_and_replays() -> None:
    """/resume <id> picks up a stored session and puts its transcript on screen."""
    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        stored = original.session.id
        agent = _agent(Path(tmp), [[Delta(text="ok\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#prompt", PromptArea).insert(f"/resume {stored[:6]}")
            await pilot.press("enter")  # /resume is a command, not a turn
            await pilot.pause()
            assert agent.session.id == stored
            assert any("resumed" in block.source for block in _blocks(app, "notice"))
            assert _blocks(app, "user")[0].source == "do the thing"  # the old conversation
            app.query_one("#prompt", PromptArea).insert("/resume zzz")
            await pilot.press("enter")
            await pilot.pause()
            assert any("no session" in block.source for block in _blocks(app, "error"))


async def test_the_header_names_the_session_and_the_stats() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="hi\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(100, 24)) as pilot:
            await pilot.pause()
            header = app.query_one("#header").render()
            assert agent.session.id[:8] in header.plain
            assert agent.provider.model in header.plain
            await _send(app, pilot, "hi")
            assert "1 turn" in app.query_one("#header").render().plain


def _infos(tmp: Path, *titles: str) -> list:
    """Session summaries for the picker, newest first, as `list_sessions` yields them."""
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
            table = app.query_one("#picker")
            assert table.row_count == 3
            await pilot.press("down")
            await pilot.pause()
            assert table.cursor_row == 1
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

async def test_a_tool_block_folds_its_arguments_and_enter_opens_them() -> None:
    """The head is the account and never repeats itself; the argument the head
    did not show stays a row of its own, and enter opens the folded ones."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(
            Path(tmp),
            [
                [
                    Delta(
                        tool_call=ToolCallDelta(
                            index=0,
                            id="c1",
                            name="echo",
                            arguments=json.dumps(
                                {
                                    "text": "hey",
                                    "limit": 3,
                                    "intent": {"what": "echo it back", "where": "args.text"},
                                }
                            ),
                        )
                    ),
                    Delta(text="done"),
                ],
                [Delta(text="again")],
            ],
            tools=[Echo()],
        )
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await _send(app, pilot, "go")
            tool = _blocks(app, "tool")[0]
            assert details_of(tool.call, agent.tools) == ["limit=3"]  # the head's argument is not a row twice
            assert "limit=3" in _block_text(tool)  # ... and that one row is on screen, without a marker
            app._turn = None  # the turn above is this test's; entering below must not start another
            await pilot.press("enter")  # nothing typed: enter opens the block, it does not send
            await pilot.pause()
            assert not tool.arguments_folded  # ... which is what happened
            assert app._turn is None  # and the empty prompt sent nothing
