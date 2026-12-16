"""The display helpers shared by the TUI and line mode: the tool-call
summary, the bounded result preview, and the stats line."""

from __future__ import annotations

from manivelle.agent import Agent
from manivelle.session import Session
from manivelle.tui import format_call, is_error_result, result_lines, stats_text
from manivelle.types import ToolCall


class SilentProvider:
    """A provider that never streams (the helpers never call it)."""

    model = "fake"
    base_url = "http://x"

    async def stream(self, messages, tools):
        return
        yield None  # pragma: no cover


def _call(name: str, arguments: str) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=arguments)


def test_tool_call_shows_command_not_repr() -> None:
    summary = format_call(_call("bash", '{"command": "ls -la"}'))
    assert "ls -la" in summary
    assert "'" not in summary  # no python repr quotes


def test_tool_call_truncates_long_arguments() -> None:
    call = _call("write", '{"path": "a.txt", "content": "' + "x" * 500 + '"}')
    summary = format_call(call)
    assert "…" in summary
    assert "x" * 200 not in summary  # the payload is not dumped into the transcript


def test_a_multiline_value_is_one_line() -> None:
    call = _call("edit", '{"path": "a.txt", "old_text": "one\\ntwo", "new_text": "three"}')
    summary = format_call(call)
    assert "\n" not in summary
    assert "one two" in summary


def test_non_command_tools_list_their_arguments() -> None:
    summary = format_call(_call("read", '{"path": "src/x.py"}'))
    assert "path=src/x.py" in summary


def test_tool_result_bounded_preview() -> None:
    result = "\n".join(f"line{i}" for i in range(60))
    lines = result_lines(result)
    assert len(lines) == 51  # 50 preview lines + the "… more" marker
    assert "10 more lines" in lines[-1]


def test_tool_result_keeps_one_row_per_source_line() -> None:
    assert len(result_lines("x" * 500)) == 1


def test_error_results_are_recognized() -> None:
    assert is_error_result("Error: boom")
    assert is_error_result("Exit code 1")
    assert not is_error_result("all green")


def test_stats_line_carries_the_run(tmp_path) -> None:
    agent = Agent(SilentProvider(), cwd=tmp_path, tools=[], session=Session.create(tmp_path / "s"))
    agent.stats.prompt_tokens = 1500
    agent.stats.completion_tokens = 250
    agent.stats.context_tokens = 100_000
    agent.stats.turns = 3
    agent.stats.tool_calls = 2
    line = stats_text(agent)
    assert "1.5k" in line and "250" in line and "25%" in line
    assert "3 turns" in line and "2 tools" in line