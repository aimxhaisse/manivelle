"""The line-mode REPL and print mode: what a restored session looks like when
there is no transcript widget, and how a run picks up its session."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import re
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from manivelle import cli
from manivelle.agent import Agent
from manivelle.session import Session
from manivelle.tools import IntentArg, Tool
from manivelle.types import Delta, Intent, ToolCall, ToolCallDelta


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
        agent = _agent(directory, [[Delta(text="sure\n")]])  # looks in <cwd>/.manivelle/sessions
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


def test_the_line_repl_recalls_the_sessions_prompts(capsys: pytest.CaptureFixture[str]) -> None:
    """Line mode's up/down is readline's, seeded from the session: arrowing back
    on a restored run reaches what that conversation was asked."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        stored = _stored_session(directory)
        agent = _agent(directory, [[Delta(text="sure\n")]])  # looks in <cwd>/.manivelle/sessions
        stdin = io.StringIO(f"/resume {stored.id[:6]}\nnew question\n/exit\n")
        with redirect_stdout(io.StringIO()), _stdin(stdin), _readline_history() as history:
            asyncio.run(cli.line_repl(agent))
        assert history.entries == ["the old question", "new question"]  # the log, then what was asked


@contextlib.contextmanager
def _readline_history() -> Any:
    """Readline's own recall buffer, faked: the real one is process-wide, and
    arrowing through it is the terminal's business, not the test's."""
    import readline

    class FakeHistory:
        def __init__(self) -> None:
            self.entries: list[str] = []

        def add_history(self, line: str) -> None:
            self.entries.append(line)

        def clear_history(self) -> None:
            self.entries = []

    fake = FakeHistory()
    originals = {name: getattr(readline, name) for name in ("add_history", "clear_history")}
    for name in originals:
        setattr(readline, name, getattr(fake, name))
    try:
        yield fake
    finally:
        for name, original in originals.items():
            setattr(readline, name, original)


def test_the_line_repl_shows_the_call_and_not_its_output(capsys: pytest.CaptureFixture[str]) -> None:
    """Line mode has no transcript to open a block in: a call is its account,
    and the output stays in the session log."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        agent = Agent(
            FakeProvider([[Delta(text="done\n"), _tool_call_delta()], [Delta(text="done\n")]] * 2),
            cwd=directory,
            tools=[Echo()],
            session=Session.create(directory / ".manivelle" / "sessions"),
        )
        stdin = io.StringIO("first\nsecond\n/exit\n")
        with redirect_stdout(io.StringIO()) as captured, _stdin(stdin):
            asyncio.run(cli.line_repl(agent))
        printed = _plain(captured.getvalue())
        assert printed.count("⚙ echo · echo hi back hi") == 2  # the account each call gets
        assert "the output: hi" not in printed  # ... and no output
        assert any("the output: hi" in str(e.message) for e in agent.session.entries)  # the log keeps it


def test_print_event_shows_the_account_then_the_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    """The head is what the model said the call was for; the arguments are the
    rows under it, and the account is not among them."""
    from manivelle.types import ToolStarted

    call = ToolCall(id="c1", name="echo", arguments=json.dumps({"text": "hi", "intent": {"what": "say it"}}))
    with redirect_stdout(io.StringIO()) as captured:
        cli.print_event(ToolStarted(call))
    lines = _plain(captured.getvalue()).splitlines()
    assert lines == ["⚙ echo · say it", "text=hi"]


def test_print_event_holds_the_output_back_unless_it_failed(capsys: pytest.CaptureFixture[str]) -> None:
    """The helper, on its own: an output stays out of the way, an error is worth
    reading at once."""
    from manivelle.types import ToolFinished

    event = ToolFinished(call=ToolCall(id="c1", name="bash", arguments="{}"), result="the output")
    with redirect_stdout(io.StringIO()) as captured:
        cli.print_event(event)
    assert captured.getvalue() == ""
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


def test_retry_settings_follow_cli_environment_config_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    args = _args("--max-retries", "7")
    monkeypatch.setenv("MANIVELLE_RETRY", "false")
    monkeypatch.setenv("MANIVELLE_MAX_RETRIES", "4")
    monkeypatch.setenv("MANIVELLE_RETRY_BASE_DELAY", "3")
    policy = cli.resolve_retry(
        args,
        {"retry": {"enabled": True, "max_retries": 2, "base_delay": 1, "max_delay": 9}},
    )
    assert not policy.enabled
    assert policy.max_retries == 7  # CLI beats the environment
    assert policy.base_delay == 3  # environment beats the config file
    assert policy.max_delay == 9  # config file is the fallback


def test_retry_event_is_formatted_for_plain_modes(capsys: pytest.CaptureFixture[str]) -> None:
    from manivelle.types import RetryScheduled

    cli.print_event(RetryScheduled(attempt=1, max_attempts=3, delay=2, message="busy"))
    assert "retry 1/3 in 2s: busy" in _plain(capsys.readouterr().err)


def test_no_resume_flag_needs_no_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(cli, "choose_session", lambda infos: pytest.fail("should not ask"))
        assert cli.pick_for(_args(), Path(tmp) / "sessions") is None
