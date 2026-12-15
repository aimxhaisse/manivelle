"""Tool-call/result formatting, event ordering, and the transcript Screen.

Covers the ⚙ tool header and its dim result gutter, `Screen`'s blank
handling, and the ordering/spacing rules: a half-streamed line lands
above the following tool block, and consecutive turns never accumulate a
double gap.
"""

from __future__ import annotations

from manivelle.markdown import Markdown
from manivelle.tui import Screen, format_tool_call, format_tool_result, render_event
from manivelle.types import TextDelta, ToolCall, ToolFinished, ToolStarted, TurnDone


def _call(name: str, arguments: str) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=arguments)


def test_tool_call_shows_command_not_repr() -> None:
    lines = format_tool_call(_call("bash", '{"command": "ls -la"}'))
    assert len(lines) == 1
    assert "bash" in lines[0] and "ls -la" in lines[0]
    assert "'" not in lines[0]  # no python repr quotes


def test_tool_call_truncates_long_arguments() -> None:
    call = _call("write", '{"path": "a.txt", "content": "' + "x" * 500 + '"}')
    line = format_tool_call(call)[0]
    assert "…" in line


def test_tool_call_multiline_command_first_line() -> None:
    call = _call("bash", '{"command": "echo one\\necho two"}')
    assert "echo one" in format_tool_call(call)[0]


def test_tool_result_bounded_preview() -> None:
    result = "\n".join(f"line{i}" for i in range(20))
    lines = format_tool_result(result, 80)
    assert len(lines) == 7  # 6 preview lines + the "… more" marker
    assert "14 more lines" in lines[-1]


def test_tool_result_error_is_red() -> None:
    lines = format_tool_result("Error: boom", 80)
    assert "\033[38;5;203m" in lines[0]  # ERR color


def test_tool_result_long_lines_truncated_not_wrapped() -> None:
    lines = format_tool_result("x" * 500, 80)
    assert len(lines) == 1 and len(lines[0]) < 200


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
    render_event(screen, md, TextDelta("Let me check"), 80)  # no trailing newline
    render_event(screen, md, ToolStarted(_call("bash", '{"command": "ls"}')), 80)
    assert screen.lines[0] == "Let me check"
    assert screen.lines[1] == ""  # exactly one blank line between prose and block
    assert "bash" in screen.lines[2]


def test_reply_after_tool_result_gets_one_blank_line() -> None:
    screen, md = Screen(), Markdown()
    render_event(screen, md, ToolFinished(_call("bash", "{}"), "ok"), 80)
    render_event(screen, md, TextDelta("All green.\n"), 80)
    assert len(screen.lines) == 3
    assert "ok" in screen.lines[0]
    assert screen.lines[1] == ""  # exactly one blank line
    assert screen.lines[2] == "All green."


def test_consecutive_tool_blocks_separated_by_one_blank() -> None:
    screen, md = Screen(), Markdown()
    render_event(screen, md, ToolStarted(_call("bash", '{"command": "ls"}')), 80)
    render_event(screen, md, ToolFinished(_call("bash", "{}"), "out"), 80)
    render_event(screen, md, ToolStarted(_call("read", '{"path": "x"}')), 80)
    assert screen.lines[2] == ""  # result's trailing blank; no double gap
    assert "read" in screen.lines[3]


def test_turn_done_adds_exactly_one_separator() -> None:
    screen = Screen()
    screen.extend(["a", "", ""])
    render_event(screen, Markdown(), TurnDone(), 80)
    assert screen.lines == ["a", ""]


def test_no_stale_gap_between_turns() -> None:
    """A turn ending on tool output must not gap the NEXT turn's first prose."""
    screen, md = Screen(), Markdown()
    render_event(screen, md, ToolFinished(_call("bash", "{}"), "out"), 80)
    render_event(screen, md, TurnDone(), 80)  # trailing blanks normalized
    assert len(screen.lines) == 2 and screen.lines[1] == ""  # one separator, not two
    render_event(screen, md, TextDelta("Hi.\n"), 80)
    assert screen.lines[-1] == "Hi."
