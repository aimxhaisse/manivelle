"""Tool-call/result formatting, event ordering, and the transcript Screen.

Covers the ⚙ tool header and its dim result gutter, `Screen`'s blank
handling, and the ordering/spacing rules: a half-streamed line lands
above the following tool block, and consecutive turns never accumulate a
double gap.
"""

from __future__ import annotations

import json
import re

from manivelle.markdown import Markdown
from manivelle.tui import Screen, format_tool_call, format_tool_result, render_event
from manivelle.types import TextDelta, ToolCall, ToolFinished, ToolStarted, TurnDone


ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")


def strip(line: str) -> str:
    """A transcript line without its styling."""
    return ANSI.sub("", line)


def _call(name: str, arguments: str) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=arguments)


def test_tool_call_shows_command_not_repr() -> None:
    lines = format_tool_call(_call("bash", '{"command": "ls -la"}'))
    assert len(lines) == 1
    assert "bash" in lines[0] and "ls -la" in lines[0]
    assert "'" not in lines[0]  # no python repr quotes


def test_tool_call_truncates_long_arguments() -> None:
    """An absurd value is cut to a preview, wherever it ends up."""
    call = _call("write", '{"path": "a.txt", "content": "' + "x" * 500 + '"}')
    block = "\n".join(format_tool_call(call))
    assert "…" in block
    assert "x" * 200 not in block  # the payload is not dumped into the transcript


def test_a_multiline_value_is_one_line() -> None:
    """Newlines in an argument become spaces: the header never spans rows by itself."""
    call = _call("edit", '{"path": "a.txt", "old_text": "one\\ntwo", "new_text": "three"}')
    lines = format_tool_call(call)
    assert "one two" in lines[1]  # its own row, under the gutter
    assert "\n" not in lines[0]


def test_a_long_command_is_kept_in_full() -> None:
    """A long command stays one row; the log wraps it at the real width."""
    command = "git commit -am " + "'refactor the session layer so every conversation is resumable'"
    lines = format_tool_call(_call("bash", json.dumps({"command": command})))
    assert len(lines) == 1
    assert command.split()[0] in lines[0]  # the tool leads
    assert command in strip(lines[0])  # and the whole command survives


def test_a_short_command_stays_on_one_line() -> None:
    lines = format_tool_call(_call("bash", '{"command": "ls -la"}'))
    assert len(lines) == 1 and "ls -la" in lines[0]


def test_wide_characters_survive_the_header() -> None:
    """CJK arguments reach the log intact (Rich does the width math there)."""
    command = "echo " + "你好世界 " * 5
    lines = format_tool_call(_call("bash", json.dumps({"command": command})))
    assert "你好世界" in strip(lines[0])


def test_tool_result_bounded_preview() -> None:
    result = "\n".join(f"line{i}" for i in range(20))
    lines = format_tool_result(result)
    assert len(lines) == 7  # 6 preview lines + the "… more" marker
    assert "14 more lines" in lines[-1]


def test_tool_result_error_is_red() -> None:
    lines = format_tool_result("Error: boom")
    assert "\033[38;5;203m" in lines[0]  # ERR color


def test_tool_result_keeps_one_row_per_source_line() -> None:
    """Output is not re-wrapped here: one source line stays one transcript line."""
    lines = format_tool_result("x" * 500)
    assert len(lines) == 1


def test_screen_blank_before_is_idempotent() -> None:
    screen = Screen()
    screen.add("a")
    screen.blank_before()
    screen.blank_before()
    screen.add("b")
    assert screen.lines == ["a", "", "b"]


def test_prose_then_tool_keeps_order() -> None:
    """A half-streamed line must land ABOVE the tool block, not below it."""
    screen, md = Screen(), Markdown()
    render_event(screen, md, TextDelta("Let me check"))  # no trailing newline
    render_event(screen, md, ToolStarted(_call("bash", '{"command": "ls"}')))
    assert screen.lines[0] == "Let me check"
    assert screen.lines[1] == ""  # exactly one blank line between prose and block
    assert "bash" in screen.lines[2]


def test_reply_after_tool_result_gets_one_blank_line() -> None:
    screen, md = Screen(), Markdown()
    render_event(screen, md, ToolFinished(_call("bash", "{}"), "ok"))
    render_event(screen, md, TextDelta("All green.\n"))
    assert len(screen.lines) == 3
    assert "ok" in screen.lines[0]
    assert screen.lines[1] == ""  # exactly one blank line
    assert screen.lines[2] == "All green."


def test_consecutive_tool_blocks_separated_by_one_blank() -> None:
    screen, md = Screen(), Markdown()
    render_event(screen, md, ToolStarted(_call("bash", '{"command": "ls"}')))
    render_event(screen, md, ToolFinished(_call("bash", "{}"), "out"))
    render_event(screen, md, ToolStarted(_call("read", '{"path": "x"}')))
    assert screen.lines[2] == ""  # result's trailing blank; no double gap
    assert "read" in screen.lines[3]


def test_turn_done_adds_exactly_one_separator() -> None:
    screen = Screen()
    screen.extend(["a", "", ""])
    render_event(screen, Markdown(), TurnDone())
    assert screen.lines == ["a", ""]


def test_no_stale_gap_between_turns() -> None:
    """A turn ending on tool output must not gap the NEXT turn's first prose."""
    screen, md = Screen(), Markdown()
    render_event(screen, md, ToolFinished(_call("bash", "{}"), "out"))
    render_event(screen, md, TurnDone())  # trailing blanks normalized
    assert len(screen.lines) == 2 and screen.lines[1] == ""  # one separator, not two
    render_event(screen, md, TextDelta("Hi.\n"))
    assert screen.lines[-1] == "Hi."
