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
from manivelle.motd import BLOCKS, SPAN, TAIL, WIDTH, wave
from manivelle.session import Session, list_sessions
from manivelle.tools import IntentArg, Tool, ToolContext
from manivelle.tui import (
    MAX_DETAIL_ROWS,
    MAX_PROMPT_ROWS,
    Assistant,
    Block,
    ManivelleApp,
    PromptArea,
    PromptHistory,
    SessionPicker,
)
from manivelle.types import Delta, Intent, RetryScheduled, ToolCall, ToolCallDelta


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


async def _focus_on(pilot, block: Block) -> None:
    """Tab into the transcript, then walk the focus onto `block` — the nearest
    way from wherever `tab` lands, which is the block nearest the bottom.
    Already in the transcript? Just walk; tabbing again would leave it."""
    blocks = list(pilot.app.query(".block"))
    if not pilot.app.focused.has_class("block"):
        await pilot.press("tab")
        await pilot.pause()
    step = "up" if blocks.index(block) <= blocks.index(pilot.app.focused) else "down"
    for _ in range(50):
        if pilot.app.focused is block:
            return
        await pilot.press(step)
        await pilot.pause()
    raise AssertionError("the focus never reached the block")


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
        async with app.run_test(size=(80, 24)):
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


async def test_output_takes_exactly_the_rows_it_writes() -> None:
    """A block is as tall as its text: no blank row after the answer. Textual
    ends every markdown block with one, which reads as a stray line — the gap
    *between* paragraphs is prose and stays."""
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(80, 24)) as pilot:
            async def height_of(text: str) -> int:
                md = Assistant()
                await app.query_one("#transcript").mount(md)
                await md.feed(text)
                await md.close()
                await pilot.pause()
                return md.region.height

            assert await height_of("one\n") == 1  # a line is a row
            assert await height_of("one\ntwo\n") == 2  # ... two lines, two rows
            assert await height_of("```\ncode\n```\n") == 3  # a fence too
            assert await height_of("a\n\nb\n") == 3  # two paragraphs keep their gap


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


async def test_tab_walks_the_transcript_and_enter_opens_a_block() -> None:
    """The transcript is a buffer: tab lands the focus in it, the arrows move
    from block to block, and enter on a tool block opens it — the output it
    holds back, and the arguments folded past the first few."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(
            Path(tmp),
            [[_call_delta("hey"), Delta(text="done")], [Delta(text="again")]],
            tools=[Echo()],
        )
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await _send(app, pilot, "go")
            tool = _blocks(app, "tool")[0]
            app._turn = None  # the turn is done: enter below must not start another
            assert "echo: hey" not in _block_text(tool)
            await _focus_on(pilot, tool)  # tab into the transcript, then down to the block
            await pilot.press("enter")  # folded → partial: the output is out
            await pilot.pause()
            assert "echo: hey" in _block_text(tool)
            assert app._turn is None  # ... and the focus took the enter, not the prompt
            await pilot.press("enter")  # ... and back in: one line of output is one step
            await pilot.pause()
            assert "echo: hey" not in _block_text(tool)  # folded again
            await pilot.press("up")
            await pilot.pause()
            assert app.focused is not tool  # the arrows went back up, not into the prompt


async def test_an_opened_block_gets_the_room_it_asks_for() -> None:
    """Opening a block is a height change, not just a repaint: the box grows to
    the output it now shows (and shrinks back), or the new lines are cut off."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[_call_delta("hey"), Delta(text="done")]], tools=[Echo()])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            tool = await app._add_tool_call(ToolCall(id="c1", name="echo", arguments='{"text": "x"}'))
            tool.set("\n".join(f"line {i}" for i in range(20)))
            await pilot.pause()
            folded = tool.region.height
            await _focus_on(pilot, tool)
            await pilot.press("enter")
            await pilot.pause()
            assert tool.open
            assert tool.region.height > folded  # ... the block grew on screen
            assert tool.has_class("open")  # ... and it is marked as open
            for _ in range(2):  # the rest of the walk, back to folded
                await pilot.press("enter")
                await pilot.pause()
            assert tool.region.height == folded  # ... and folded back
            assert not tool.has_class("open")  # ... marker and all


async def test_an_error_is_shown_whether_the_block_is_open_or_not() -> None:
    """A failed call is the one output worth reading without asking for it."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[_call_delta("hey"), Delta(text="done")]], tools=[Echo()])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)):
            tool = await app._add_tool_call(ToolCall(id="c9", name="echo", arguments='{"text": "x"}'))
            tool.set("Error: boom")
            assert "Error: boom" in _block_text(tool)


async def test_retry_notice_closes_partial_output_and_explains_the_backoff() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(80, 24)):
            await app._stream_assistant("partial")
            await app._on_event(RetryScheduled(attempt=1, max_attempts=3, delay=2, message="busy"))
            assert _blocks(app, "assistant")[0].text == "partial"
            notices = _blocks(app, "notice")
            assert len(notices) == 1
            assert "retry 1/3 in 2s: busy" in notices[0].source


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


async def test_the_arrow_keys_recall_history() -> None:
    """Up at the prompt walks history, down walks back to the draft."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="ok\n")], [Delta(text="ok\n")], [Delta(text="ok\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            area = app.query_one("#prompt", PromptArea)
            for prompt in ("first", "second"):
                area.insert(prompt)
                await pilot.press("enter")
                await app._turn.wait()
                await pilot.pause()
            await pilot.press("up")
            assert area.text == "second"
            await pilot.press("up")
            assert area.text == "first"
            await pilot.press("up")  # the oldest: no-op, not a blank
            assert area.text == "first"
            await pilot.press("down")
            assert area.text == "second"
            await pilot.press("down")
            assert area.text == ""  # back on the live draft


async def test_the_arrows_move_the_cursor_until_the_prompt_runs_out_of_rows() -> None:
    """Inside a multiline prompt up/down is the editor's job; at its first row up
    recalls history instead (there is nowhere else for it to go)."""
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(80, 24)) as pilot:
            area = app.query_one("#prompt", PromptArea)
            app.history.seed(["one"])  # history without a turn: the keys are what is under test
            area.text = "two\nthree"  # a multiline prompt, cursor at the end of it
            area.cursor_location = (1, 5)
            await pilot.pause()
            await pilot.press("up")  # still inside: the cursor moves, no recall
            await pilot.pause()
            assert area.text == "two\nthree" and area.cursor_location == (0, 3)
            await pilot.press("home", "up")  # the first row, at its start: history, not the cursor
            await pilot.pause()
            assert area.text == "one"


async def test_a_restored_session_recalls_its_prompts() -> None:
    """History is the session's, not the process's: arrowing back on a resumed
    run reaches what that conversation was asked."""
    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        agent = _agent(Path(tmp), [[Delta(text="continued\n")]])
        agent.adopt_session(Session.open(original.session.path))
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            area = app.query_one("#prompt", PromptArea)
            await pilot.press("up")
            assert area.text == "do the thing"


def test_history_prev_and_next_cycle() -> None:
    h = PromptHistory()
    h.add("first")
    h.add("second")
    assert h.next("live") == "live"  # nothing recalled yet: the box stands as it was
    assert h.prev("draft") == "second"
    assert h.prev() == "first"
    assert h.prev() == "first"  # no-op at the oldest entry
    assert h.next() == "second"
    assert h.next() == "draft"  # back on the live draft: restored verbatim
    assert h.next("draft") == "draft"  # and a further down changes nothing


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


async def test_a_command_answers_in_one_block() -> None:
    """/help is five lines of one answer, not five panels: the transcript gets
    one notice per command however long it runs to."""
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), []))
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#prompt", PromptArea).insert("/help")
            await pilot.press("enter")
            for _ in range(4):
                await pilot.pause()
            answers = list(_blocks(app, "notice"))
            assert len(answers) == 1
            assert answers[0].source.splitlines()[0] == "/help    show this help"
            assert "/exit" in answers[0].source  # ... all of it, in that one block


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
            motd = app.query_one(".motd")  # an empty session opens with the logo
            await _send(app, pilot, "hi")
            user = _blocks(app, "user")[0]
            assert motd.region.y <= 1  # the greeting is at the top, not the bottom
            assert user.region.y == motd.region.bottom + 1  # ... and the first message is the block under it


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


async def test_enter_walks_a_tool_block_through_its_three_shapes() -> None:
    """A long output has three shapes and enter walks them: folded, then as much
    as the viewport holds (the rest still behind a marker), then all of it — and
    the next enter folds it away again."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[_call_delta("hey"), Delta(text="done")]], tools=[Echo()])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            tool = await app._add_tool_call(ToolCall(id="c1", name="echo", arguments='{"text": "x"}'))
            tool.set("\n".join(f"line {i}" for i in range(200)))
            await pilot.pause()
            await _focus_on(pilot, tool)
            await pilot.press("enter")  # folded → partial
            await pilot.pause()
            await pilot.pause()
            partial = _block_text(tool)
            assert "line 199" not in partial  # the tail is still held back
            assert "182 more lines" in partial  # ... and the marker says how many
            assert tool.shown == "partial"
            await pilot.press("enter")  # partial → open
            await pilot.pause()
            assert tool.shown == "open"
            assert "line 199" in _block_text(tool)  # the whole trace, marker gone
            await pilot.press("enter")  # open → folded
            await pilot.pause()
            assert tool.shown == "folded"
            assert "hidden" in _block_text(tool)


async def test_expanding_a_block_does_not_move_the_view() -> None:
    """The reader is reading *here*: widening a block grows the content, and the
    transcript must not take that as new output and scroll to the tail."""
    with tempfile.TemporaryDirectory() as tmp:
        filler = "\n".join(f"filler {i}" for i in range(30))
        agent = _agent(
            Path(tmp),
            [[Delta(text=filler), Delta(tool_call=ToolCallDelta(index=0, id="c0", name="bash", arguments="{}"))]],
            tools=[],
        )
        app = ManivelleApp(agent)
        async with app.run_test(size=(70, 24)) as pilot:
            await _send(app, pilot, "go")
            transcript = app.query_one("#transcript")
            tool = _blocks(app, "tool")[0]
            tool.set("\n".join(f"output {i}" for i in range(40)))
            await pilot.pause()
            transcript.scroll_end(animate=False)  # parked on the tail, follow armed
            await pilot.pause()
            await _focus_on(pilot, tool)
            parked = transcript.scroll_offset.y
            head = tool.region.y
            assert transcript.max_scroll_y > 0  # ... with somewhere to be dragged to
            await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
            assert transcript.scroll_offset.y == parked  # the view stayed put
            assert tool.region.y == head  # ... and the block did not slide off
            assert not transcript._follow  # ... which is why the follow was let go


async def test_the_arrows_stop_at_the_ends_and_tab_moves_between_areas() -> None:
    """tab is the door between the prompt and the transcript, not a way to walk
    the blocks; the arrows walk them and stop at either end, so the transcript
    reads as a document and not a loop."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="hi\n")], [Delta(text="ho\n")]])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await _send(app, pilot, "one")
            await _send(app, pilot, "two")
            prompt = app.query_one("#prompt")
            blocks = list(app.query(".block"))
            for key in ("tab", "shift+tab"):
                await pilot.press(key)
                await pilot.pause()
                assert app.focused.has_class("block")  # either key opens the transcript
                assert app.focused is blocks[-1]  # ... nearest the bottom, where the eye is
                await pilot.press(key)
                await pilot.pause()
                assert app.focused is prompt  # ... and either key closes it again
            await pilot.press("tab")
            await pilot.pause()
            for _ in range(len(blocks)):
                await pilot.press("up")
                await pilot.pause()
            assert app.focused is blocks[0]  # clamped at the top, not around to the bottom
            await pilot.press("tab")
            await pilot.pause()
            assert app.focused is prompt  # tab is the way out from anywhere in the buffer
            await pilot.press("tab")
            await pilot.pause()
            for _ in range(len(blocks) + 2):
                await pilot.press("down")
                await pilot.pause()
            assert app.focused is blocks[-1]  # ... and at the bottom, not round to the top


async def test_enter_only_changes_a_block_that_holds_something_back() -> None:
    """A block with nothing behind it does not light up: `enter` on a user
    message, a thought, or a call with no output leaves the border as it was,
    and a short output has one step, not two."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(Path(tmp), [[Delta(text="prose"), _call_delta("hey"), Delta(text="done")]], tools=[Echo()])
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await _send(app, pilot, "go")
            user, tool = _blocks(app, "user")[0], _blocks(app, "tool")[0]
            await _focus_on(pilot, user)
            await pilot.press("enter")
            await pilot.pause()
            assert not user.has_class("open")  # nothing to show, so nothing lit
            assert user.shown == "folded"
            await _focus_on(pilot, tool)
            await pilot.press("enter")
            await pilot.pause()
            assert tool.has_class("open")  # one line held back: one step, and it counts
            await pilot.press("enter")
            await pilot.pause()
            assert not tool.has_class("open")  # ... and back, not a step that changes nothing


async def test_a_tool_block_folds_more_than_it_shows_until_opened() -> None:
    """A call with more arguments than the block shows keeps the rest behind a
    marker; opening the block (focus on it, enter) shows every row."""
    arguments = json.dumps({f"key{i}": i for i in range(MAX_DETAIL_ROWS + 2)})
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), [], tools=[]))
        async with app.run_test(size=(80, 24)) as pilot:
            tool = await app._add_tool_call(ToolCall(id="c1", name="unknown", arguments=arguments))
            await pilot.pause()
            folded = _block_text(tool)
            assert f"key{MAX_DETAIL_ROWS}=" not in folded  # the rest is held back
            assert "enter to show them" in folded  # ... and the marker says how
            await _focus_on(pilot, tool)
            await pilot.press("enter")
            await pilot.pause()
            opened = _block_text(tool)
            assert f"key{MAX_DETAIL_ROWS}=" in opened  # opened: every row is there
            assert "enter to show them" not in opened


async def test_an_empty_session_opens_with_the_motd() -> None:
    """The MOTD is the first block of an empty session: the animated logo over
    what this is, in the buffer like any other block."""
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), [[Delta(text="hi\n")]]))
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            motd = app.query_one(".motd")
            assert motd is list(app.query(".block"))[0]  # the first block in the transcript
            drawn = _block_text(motd)
            assert all(row in drawn for row in BLOCKS)  # the logo, every row of the art
            assert "/help" in drawn  # ... and where to start from


async def test_the_motd_animates_until_the_talk_starts() -> None:
    """The comet runs while the session is empty and stops on the first message:
    a logo still waving under an answer would be noise, not a greeting."""
    with tempfile.TemporaryDirectory() as tmp:
        app = ManivelleApp(_agent(Path(tmp), [[Delta(text="hi\n")]]))
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            motd = app.query_one(".motd")
            assert list(motd._timers)  # the wave is running
            stood = motd._step
            await pilot.pause(0.5)
            assert motd._step > stood  # ... and the frames keep coming
            await _send(app, pilot, "hi")
            settled = motd._step
            assert not list(motd._timers)  # settled: the wave stopped
            await pilot.pause(0.5)
            assert motd._step == settled  # the logo stands where it was


async def test_a_restored_session_opens_with_its_own_history() -> None:
    """A session with a log shows the conversation, not the logo: the MOTD is
    for an empty session, and a stored one has its own opening."""
    with tempfile.TemporaryDirectory() as tmp:
        original = _restored_agent(Path(tmp))
        agent = _agent(Path(tmp), [])
        agent.adopt_session(Session.open(original.session.path))
        app = ManivelleApp(agent)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            assert not list(app.query(".motd"))  # no logo
            assert _blocks(app, "user")[0].source == "do the thing"  # the conversation instead


def test_the_light_walks_the_name_and_back() -> None:
    """The frames: every one is the whole name with a band of light on it, up to
    `TAIL` columns wide, its bright head one column further along each step — and
    wrapping, so the greeting breathes rather than blinks."""
    drawn = [wave(step) for step in range(SPAN)]
    assert all(frame.art == BLOCKS for frame in drawn)  # the name is always there to read
    assert all(len(row) == WIDTH for row in BLOCKS)  # ... and every row as wide as the walk
    lit = [tuple(i for i, style in enumerate(frame.styles) if style) for frame in drawn]
    assert all(0 <= column < WIDTH for cells in lit for column in cells)  # only columns of the name light up
    assert all(len(cells) <= TAIL for cells in lit)  # ... and never more of them than the band
    assert all(cells == tuple(range(cells[0], cells[0] + len(cells))) for cells in lit if cells)  # the band is contiguous
    heads = [cells[0] for cells in lit if cells]  # the head, column by column: brightest, walking right
    assert heads == list(range(WIDTH)) + [0] * (SPAN - WIDTH - 1)  # across the name, then wrapped back to its start
    assert () in lit  # ... and one step where the band is entirely off the name, so the light goes out between crossings
    assert len({frame.styles for frame in drawn}) > 1  # it moves: an animation, not a still
    assert drawn[0] == wave(0)  # a frame is a function of its step, not of the walk
