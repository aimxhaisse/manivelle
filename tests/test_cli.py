"""The line-mode REPL and print mode: what a restored session looks like when
there is no transcript widget, and how a run picks up its session."""

from __future__ import annotations

import asyncio
import io
import json
import re
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import pytest

from manivelle import cli
from manivelle.agent import Agent
from manivelle.session import Session
from manivelle.tools import IntentArg, Tool
from manivelle.types import Delta, Intent, ToolCall, ToolCallDelta
from pydantic import BaseModel


class FakeProvider:
    model = "fake-model"
    base_url = "http://localhost:1/v1"

    def __init__(self, chunks: list[list[Delta]]) -> None:
        self.chunks = chunks
        self.i = 0
        self.requests: list[list[dict[str, Any]]] = []

    async def stream(self, messages, tools):
        self.requests.append(messages)
        for delta in self.chunks[self.i]:
            yield delta
        self.i += 1


def _stored_session(directory: Path) -> Session:
    """A session with one finished turn, as it would be on disk."""
    session = Session.create(directory / ".manivelle" / "sessions")
    session.append({"role": "user", "content": "the old question"})
    session.append({"role": "assistant", "content": "the old answer\n", "tool_calls": None, "reasoning": None})
    session.stats = {"turns": 1, "prompt_tokens": 42}
    return session


def _agent(directory: Path, chunks: list[list[Delta]] | None = None) -> Agent:
    provider = FakeProvider(chunks or [])
    return Agent(provider, cwd=directory, tools=[], session=Session.create(directory / ".manivelle" / "sessions"))


class EchoArgs(BaseModel):
    text: str = ""
    intent: IntentArg


class Echo(Tool[EchoArgs]):
    """A tool whose calls say what they are for, so a call has a line to show."""

    args_model = EchoArgs
    description = "Echo text back."
    intent = Intent(what="echo", where="args.text")

    async def run(self, args: EchoArgs, ctx: Any) -> str:
        return f"the output: {args.text}"


def _tool_call_delta() -> Delta:
    """A streamed call to `Echo`, as it arrives from the provider."""
    arguments = {"text": "hi", "intent": {"what": "echo hi back", "where": "args.text"}}
    return Delta(tool_call=ToolCallDelta(index=0, id="c1", name="echo", arguments=json.dumps(arguments)))


def _plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def test_print_mode_echoes_a_restored_session(capsys: pytest.CaptureFixture[str]) -> None:
    """One-shot mode prints the answer; the restored history is for the REPL."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        session = _stored_session(directory)
        agent = Agent(FakeProvider([[Delta(text="the new answer\n")]]), cwd=directory, session=session, tools=[])
        asyncio.run(cli.run_prompt(agent, "a new question"))
        printed = _plain(capsys.readouterr().out)
        assert "the new answer" in printed
        assert "the old question" not in printed  # print mode is a pipe: no preamble


def test_the_line_repl_starts_with_the_restored_history(capsys: pytest.CaptureFixture[str]) -> None:
    """A resumed session shows what it already holds before the first prompt."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        agent = _agent(directory)
        agent.adopt_session(_stored_session(directory))
        stdin = io.StringIO("/exit\n")
        with redirect_stdout(io.StringIO()) as captured, _stdin(stdin):
            asyncio.run(cli.line_repl(agent))
        printed = _plain(captured.getvalue())
        assert "❯ the old question" in printed
        assert "the old answer" in printed


def test_resume_in_the_line_repl_shows_the_conversation(capsys: pytest.CaptureFixture[str]) -> None:
    """/resume picks up a stored session and replays it into the line output."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        stored = _stored_session(directory)
        agent = _agent(directory)  # looks in <cwd>/.manivelle/sessions, like the CLI
        stdin = io.StringIO(f"/resume {stored.id[:6]}\n/exit\n")
        with redirect_stdout(io.StringIO()) as captured, _stdin(stdin):
            asyncio.run(cli.line_repl(agent))
        printed = _plain(captured.getvalue())
        assert "❯ the old question" in printed
        assert "the old answer" in printed
        assert "resumed" in printed
        assert agent.session.id == stored.id  # and the agent is really in that session


def test_an_unknown_resume_id_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        agent = _agent(directory)
        with (
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as errors,
            _stdin(io.StringIO("/resume nope\n/exit\n")),
        ):
            asyncio.run(cli.line_repl(agent))
        assert "no session matching" in _plain(errors.getvalue())  # notices go to stderr


def test_the_line_repl_shows_tool_output_only_with_the_trace(capsys: pytest.CaptureFixture[str]) -> None:
    """/trace is the line REPL's own copy of the toggle: one line per call
    until it is on, the output too once it is."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        agent = Agent(
            FakeProvider([[Delta(text="done\n"), _tool_call_delta()], [Delta(text="done\n")]] * 2),
            cwd=directory,
            tools=[Echo()],
            session=Session.create(directory / ".manivelle" / "sessions"),
        )
        stdin = io.StringIO("/trace on\nfirst\n/trace off\nsecond\n/exit\n")
        with redirect_stdout(io.StringIO()) as captured, _stdin(stdin):
            asyncio.run(cli.line_repl(agent))
        printed = _plain(captured.getvalue())
        assert "tool trace on" in printed and "tool trace off" in printed
        calls = printed.count("⚙ echo · echo hi back hi")  # the account each call gets, either way
        outputs = printed.count("the output: hi")  # ... but the output only with the trace on
        assert calls == 2 and outputs == 1


def test_print_event_shows_the_account_then_the_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    """The head is what the model said the call was for; the arguments are the
    rows under it, and the account is not among them."""
    from manivelle.types import ToolStarted

    call = ToolCall(id="c1", name="echo", arguments=json.dumps({"text": "hi", "intent": {"what": "say it"}}))
    with redirect_stdout(io.StringIO()) as captured:
        cli.print_event(ToolStarted(call))
    lines = _plain(captured.getvalue()).splitlines()
    assert lines == ["⚙ echo · say it", "text=hi"]


def test_print_event_holds_the_output_back_unless_asked(capsys: pytest.CaptureFixture[str]) -> None:
    """The helper, on its own: same rule as the REPL."""
    from manivelle.types import ToolFinished

    event = ToolFinished(call=ToolCall(id="c1", name="bash", arguments="{}"), result="the output")
    with redirect_stdout(io.StringIO()) as captured:
        cli.print_event(event)
    assert captured.getvalue() == ""
    with redirect_stdout(io.StringIO()) as captured:
        cli.print_event(event, show_trace=True)
    assert "the output" in captured.getvalue()
    with redirect_stdout(io.StringIO()) as captured:
        cli.print_event(ToolFinished(call=event.call, result="Error: boom"))
    assert "Error: boom" in captured.getvalue()  # errors are never hidden


class _stdin:
    """Swap sys.stdin for the duration of the block."""

    def __init__(self, stream: io.StringIO) -> None:
        self.stream = stream

    def __enter__(self) -> None:
        import sys

        self.saved = sys.stdin
        sys.stdin = self.stream

    def __exit__(self, *exc: object) -> None:
        import sys

        sys.stdin = self.saved

def _args(*argv: str) -> Any:
    return cli.build_parser().parse_args(list(argv))


def test_resume_without_an_id_asks_the_picker(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--resume` with no id offers a choice; the picked session is the one resumed."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _stored_session(directory)  # another stored session, so there is a choice
        wanted = _stored_session(directory)
        monkeypatch.setattr(cli, "sessions_dir", lambda: directory / ".manivelle" / "sessions")
        offered: list[list] = []

        def fake_choose(infos: list) -> Any:
            offered.append(infos)
            return wanted  # whichever one the reader picked

        monkeypatch.setattr(cli, "choose_session", fake_choose)
        args = _args("--resume", "")
        agent = Agent(FakeProvider([]), cwd=directory, tools=[])
        chosen = cli.pick_for(args, cli.sessions_dir())
        assert len(offered) == 1 and len(offered[0]) == 2  # every stored session offered
        assert chosen is wanted  # the choice goes back untouched
        agent.resume(chosen.id)
        assert agent.session.id == wanted.id


def test_an_id_is_never_asked_about(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _stored_session(directory)
        monkeypatch.setattr(cli, "sessions_dir", lambda: directory / ".manivelle" / "sessions")
        monkeypatch.setattr(cli, "choose_session", lambda infos: pytest.fail("should not ask"))
        assert cli.pick_for(_args("--resume", "abc123"), cli.sessions_dir()) is None


def test_no_resume_flag_needs_no_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(cli, "choose_session", lambda infos: pytest.fail("should not ask"))
        assert cli.pick_for(_args(), Path(tmp) / "sessions") is None
