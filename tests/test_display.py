"""The display helpers shared by the TUI and line mode: the one line a tool
call gets, the bounded result preview, and the stats line."""

from __future__ import annotations

from manivelle.agent import Agent
from manivelle.session import Session
from manivelle.tui import format_call, is_error_result, result_lines, stats_text, trace_notice
from manivelle.types import Intent, ToolCall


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

def test_a_call_with_an_intent_shows_the_intent() -> None:
    """The tool's own line for the call, not the JSON it was called with."""
    call = _call("read", '{"path": "src/x.py", "limit": 50}')
    call.intent = Intent(what="read a file", where="args.path", value="src/x.py")
    assert format_call(call) == "· read a file src/x.py"


def test_a_call_without_an_intent_still_shows_something() -> None:
    """A stored log from before intents, or a tool the agent does not have:
    the arguments stand in, so the block is never blank."""
    assert format_call(_call("read", '{"path": "src/x.py"}')) == "· path=src/x.py"


def test_an_intent_without_a_value_is_still_a_line() -> None:
    """Some points need no argument (a command, a search): what alone reads fine."""
    call = _call("search", '{"pattern": "TODO"}')
    call.intent = Intent(what="search the tree")
    assert format_call(call) == "· search the tree"


def test_the_trace_toggle_says_which_way_it_went() -> None:
    assert trace_notice(True) == "tool trace on: output shown"
    assert trace_notice(False) == "tool trace off: intents only"
