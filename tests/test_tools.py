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

from manivelle.tools import Bash, BashArgs, Edit, EditArgs, Read, ReadArgs, Tool, ToolContext
from manivelle.tui import format_call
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
    marker = "manivelle-orphan-probe"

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


def test_every_builtin_says_what_a_call_is_for() -> None:
    """The transcript shows the intent instead of the trace, so each built-in
    has to declare the point of its calls and the argument they are about."""
    from manivelle.tools import DEFAULT_TOOLS

    declared = {tool.name: (tool.intent.what, tool.intent.field) for tool in DEFAULT_TOOLS}
    assert declared["bash"] == ("run a shell command", "command")
    assert declared["read"] == ("read a file", "path")
    assert declared["write"] == ("write a file", "path")
    assert declared["edit"] == ("edit a file", "path")


def test_the_intent_carries_the_argument_it_names() -> None:
    """`where` names an argument, `intent_of` reads that argument out of the call."""
    call = ToolCall(id="c1", name="read", arguments='{"path": "src/x.py", "limit": 50}')
    intent = Read().intent_of(call)
    assert intent.what == "read a file" and intent.field == "path"
    assert intent.value == "src/x.py"  # the value comes from the call, not the declaration


def test_a_missing_field_is_no_error() -> None:
    """A call with junk arguments must still render — as a broken line, not a crash."""
    intent = Bash().intent_of(ToolCall(id="c1", name="bash", arguments="not json"))
    assert intent.what == "run a shell command" and intent.value == ""


def test_a_multiline_command_stays_one_line() -> None:
    call = ToolCall(id="c1", name="bash", arguments='{"command": "echo a\\necho b"}')
    assert "\n" not in Bash().intent_of(call).value


class BareArgs(BaseModel):
    thing: str = "x"


class Bare(Tool[BareArgs]):
    """A tool that says nothing about itself: what registration refuses."""

    args_model = BareArgs

    async def run(self, args: BareArgs, ctx: ToolContext) -> str:  # pragma: no cover
        return ""


def test_a_tool_with_no_intent_cannot_be_registered() -> None:
    """The intent is mandatory, and `register_tool` is where that is kept:
    a tool with nothing to say would show a trace it cannot explain."""
    from manivelle import ToolError
    from manivelle.agent import Agent

    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(_SilentProvider(), cwd=Path(tmp), tools=[])
        with pytest.raises(ToolError, match="Bare declares no intent"):
            agent.register_tool(Bare())
        assert "bare" not in agent.tools  # and it did not get in anyway


def test_a_blank_intent_counts_as_none() -> None:
    """`what="   "` is not a declaration; the check is of the words, not the field."""
    from manivelle import ToolError

    class Blank(Bare):
        intent = Intent(what="   ")

    from manivelle.agent import Agent

    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(_SilentProvider(), cwd=Path(tmp), tools=[])
        with pytest.raises(ToolError):
            agent.register_tool(Blank())


def test_an_undeclared_intent_still_reads_as_something() -> None:
    """Registration is the gate, but a call the agent has no tool for (an
    unknown name, a stored log) still renders: its arguments, as before."""
    call = ToolCall(id="c1", name="nope", arguments='{"thing": "y"}')
    assert Bare().intent_of(call) == Intent()  # nothing declared, nothing invented
    assert format_call(call) == "· thing=y"
