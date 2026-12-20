"""The built-in tools: what bash does when it times out, what edit does to a
file it cannot decode, and what every tool says a call of it is for."""

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
from pathlib import Path

import pytest
from pydantic import BaseModel

from manivelle.display import details_of, format_call
from manivelle.tools import (
    Bash,
    BashArgs,
    Edit,
    EditArgs,
    IntentArg,
    Read,
    ReadArgs,
    Tool,
    ToolContext,
)
from manivelle.types import Intent, ToolCall


class _SilentProvider:
    """A provider that never streams; the tests above only need an Agent."""

    model = "fake"
    base_url = "http://x"

    async def stream(self, messages, tools):
        return
        yield None  # pragma: no cover


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_a_timed_out_command_takes_its_children_with_it(tmp_path: Path) -> None:
    """Killing the shell alone would leave a backgrounded child running forever."""

    async def run() -> str:
        # The shell prints its own pid's children, so the test checks that exact pid.
        command = f"sleep 30 & echo $! > {tmp_path}/child.pid; echo started"
        return await Bash().run(BashArgs(command=command, timeout=1), ToolContext(tmp_path))

    assert "timed out" in asyncio.run(run())
    child = int((tmp_path / "child.pid").read_text().strip())
    for _ in range(50):  # give the kernel a moment to reap it
        if not _alive(child):
            return
        import time

        time.sleep(0.1)
    subprocess.run(["kill", "-9", str(child)], capture_output=True)
    pytest.fail(f"the backgrounded child {child} outlived its timed-out command")


def test_a_normal_command_still_reports_its_output(tmp_path: Path) -> None:
    async def run() -> str:
        return await Bash().run(BashArgs(command="echo hi", timeout=5), ToolContext(tmp_path))

    assert asyncio.run(run()).strip() == "hi"


def test_edit_refuses_a_file_that_is_not_text(tmp_path: Path) -> None:
    """Decoding with errors='replace' would rewrite every bad byte as U+FFFD."""
    target = tmp_path / "blob.bin"
    original = b"\xff\xfe\x00abc"
    target.write_bytes(original)

    async def run() -> str:
        return await Edit().run(EditArgs(path="blob.bin", old_text="abc", new_text="ABC"), ToolContext(tmp_path))

    assert "not UTF-8" in asyncio.run(run())
    assert target.read_bytes() == original  # untouched, not mangled


def test_edit_still_edits_utf8(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("café ☕\n", encoding="utf-8")

    async def run() -> str:
        return await Edit().run(EditArgs(path="note.txt", old_text="café", new_text="tea"), ToolContext(tmp_path))

    assert asyncio.run(run())
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "tea ☕\n"


def test_edit_still_requires_a_unique_span(tmp_path: Path) -> None:
    (tmp_path / "dup.txt").write_text("aa\naa\n", encoding="utf-8")

    async def run() -> str:
        return await Edit().run(EditArgs(path="dup.txt", old_text="aa", new_text="bb"), ToolContext(tmp_path))

    assert "appears 2 times" in asyncio.run(run())


def test_read_numbers_its_lines(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")

    async def run() -> str:
        return await Read().run(ReadArgs(path="f.txt"), ToolContext(tmp_path))

    output = asyncio.run(run())
    assert "1 | one" in output and "3 | three" in output


def test_every_builtin_asks_for_the_accounts_of_its_calls() -> None:
    """The transcript shows the model's account of a call instead of the trace,
    so each built-in asks for one — and declares what to show when it is skipped."""
    from manivelle.tools import DEFAULT_TOOLS

    for tool in DEFAULT_TOOLS:
        assert tool.intent_field in tool.args_model.model_fields, tool.name  # asked for
        assert tool.intent.what and tool.intent.field, tool.name  # and a fallback for it

    asked = {tool.name: tool.intent.field for tool in DEFAULT_TOOLS}
    assert asked == {"bash": "command", "read": "path", "write": "path", "edit": "path"}


def test_the_intent_carries_the_argument_it_names() -> None:
    """`where` names an argument; the account's words are the model's, the value
    is read out of the call."""
    call = ToolCall(
        id="c1",
        name="read",
        arguments='{"path": "src/x.py", "intent": {"what": "check the imports", "where": "args.path"}}',
    )
    intent = Read().intent_of(call)
    assert intent.what == "check the imports" and intent.field == "path"
    assert intent.value == "src/x.py"  # ... the value comes from the call, not the account


def test_a_call_without_an_account_shows_the_tools_own_line() -> None:
    """A model that skips the field still gets a line: the tool's declaration."""
    intent = Read().intent_of(ToolCall(id="c1", name="read", arguments='{"path": "src/x.py"}'))
    assert intent.what == "read a file" and intent.value == ""  # nothing named: nothing read


def test_a_missing_field_is_no_error() -> None:
    """A call with junk arguments must still render — as a broken line, not a crash."""
    intent = Bash().intent_of(ToolCall(id="c1", name="bash", arguments="not json"))
    assert intent.what == "run a shell command" and intent.value == ""


def test_an_account_written_as_a_plain_string_is_the_what() -> None:
    """Models sometimes skip the object shape and write the words themselves;
    those words are the account, not a crash."""
    intent = Bash().intent_of(
        ToolCall(id="c1", name="bash", arguments='{"command": "git status", "intent": "check the tree"}')
    )
    assert intent.what == "check the tree" and intent.value == ""  # no field named, nothing read


def test_an_account_of_an_unreadable_shape_falls_to_the_tools_line() -> None:
    """A list or a number says nothing: the tool's declaration stands for it."""
    for junk in ('{"intent": ["check"]}', '{"intent": 7}'):
        assert Bash().intent_of(ToolCall(id="c1", name="bash", arguments=junk)).what == "run a shell command"


def test_a_multiline_command_stays_one_line() -> None:
    call = ToolCall(
        id="c1",
        name="bash",
        arguments='{"command": "echo a\\necho b", "intent": {"what": "check it", "where": "args.command"}}',
    )
    assert "\n" not in Bash().intent_of(call).value


class BareArgs(BaseModel):
    thing: str = "x"


class Bare(Tool[BareArgs]):
    """A tool that says nothing about itself: what registration refuses."""

    args_model = BareArgs

    async def run(self, args: BareArgs, ctx: ToolContext) -> str:  # pragma: no cover
        return ""


def test_a_tool_that_cannot_say_what_it_does_is_refused() -> None:
    """Every tool has to be able to show what a call of it is for — asked of the
    model or declared by the tool — and `register_tool` is where that is kept."""
    from manivelle import ToolError
    from manivelle.agent import Agent

    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(_SilentProvider(), cwd=Path(tmp), tools=[])
        with pytest.raises(ToolError, match="Bare cannot say what a call of it is for"):
            agent.register_tool(Bare())
        assert "bare" not in agent.tools  # and it did not get in anyway


def test_a_tool_that_asks_for_the_account_is_enough() -> None:
    """The account field alone qualifies a tool: the model writes the line."""

    class AskingArgs(BaseModel):
        thing: str = "x"
        intent: IntentArg

    class Asking(Tool[AskingArgs]):
        args_model = AskingArgs

        async def run(self, args: AskingArgs, ctx: ToolContext) -> str:  # pragma: no cover
            return ""

    from manivelle.agent import Agent

    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(_SilentProvider(), cwd=Path(tmp), tools=[])
        agent.register_tool(Asking())
        assert "asking" in agent.tools


def test_a_blank_fallback_is_not_a_declaration() -> None:
    """`what="   "` says nothing; the check is of the words, not of the field."""
    from manivelle import ToolError

    class Blank(Bare):
        intent = Intent(what="   ")

    from manivelle.agent import Agent

    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(_SilentProvider(), cwd=Path(tmp), tools=[])
        with pytest.raises(ToolError):
            agent.register_tool(Blank())


def test_a_call_no_tool_can_explain_gets_no_head() -> None:
    """Registration is the gate, but a call the agent has no tool for (an
    unknown name, a stored log) still renders: its name, its arguments, and the
    account the model wrote if it wrote one."""
    call = ToolCall(id="c1", name="nope", arguments='{"thing": "y"}')
    assert Bare().intent_of(call) == Intent()  # nothing declared, nothing invented
    assert format_call(call) == ""  # ... so the block is the arguments, not a fake account
    assert details_of(call, {}) == ["thing=y"]

    with_account = ToolCall(id="c2", name="nope", arguments='{"intent": {"what": "try it"}}')
    assert format_call(with_account) == "· try it"
