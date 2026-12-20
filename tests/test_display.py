"""`manivelle.display`: the one line a tool call gets, the bounded result
preview, and the stats line — the text both plain modes print and the TUI mounts."""

from __future__ import annotations

from manivelle.agent import Agent
from manivelle.display import (
    METER_FULL,
    METER_STOPS,
    METER_WIDTH,
    _meter_colour,
    ctx_meter,
    details_of,
    format_call,
    is_error_result,
    result_lines,
    stats_text,
)
from manivelle.session import Session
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


def test_the_arguments_are_their_own_line_not_the_heads() -> None:
    """The head is the account; the arguments are read off it, one per row,
    without the python repr or the payload spilling onto it."""
    call = _call("bash", '{"command": "ls -la", "intent": {"what": "list the tree", "where": "args.command"}}')
    assert format_call(call) == "· list the tree ls -la"
    assert details_of(call, {}) == ["command=ls -la"]  # ... and not the account again

    long = _call("write", '{"path": "a.txt", "content": "' + "x" * 500 + '", "intent": {"what": "write it"}}')
    content = details_of(long, {})[-1]  # the payload: one row, cut, never spilled
    assert "…" in content and "x" * 200 not in content

    multiline = _call("edit", '{"path": "a.txt", "old_text": "one\\ntwo", "intent": {"what": "fix it"}}')
    assert details_of(multiline, {}) == ["path=a.txt", "old_text=one two"]


def test_tool_result_bounded_preview() -> None:
    result = "\n".join(f"line{i}" for i in range(60))
    lines = result_lines(result)
    assert len(lines) == 51  # 50 preview lines + the "… more" marker
    assert "10 more lines" in lines[-1]


def test_the_preview_bound_is_the_callers() -> None:
    """A block that opens asks for the lot; the default is the folded preview."""
    result = "\n".join(f"line{i}" for i in range(60))
    assert len(result_lines(result, 60)) == 60  # ... and nothing is cut
    assert len(result_lines(result, 10)) == 11  # the marker still counts the rest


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

def test_a_call_with_an_account_shows_that_account() -> None:
    """The model's own words for the call, not the JSON it was called with."""
    call = _call("read", '{"path": "src/x.py", "limit": 50}')
    call.intent = Intent(what="read a file", where="args.path", value="src/x.py")
    assert format_call(call) == "· read a file src/x.py"


def test_an_account_in_the_arguments_is_read_without_a_tool() -> None:
    """The account travels in the call, so a call the run has no tool for —
    an unknown name, a replayed log — still shows the line the model wrote."""
    call = _call("nope", '{"path": "src/x.py", "intent": {"what": "peek at it", "where": "args.path"}}')
    assert format_call(call) == "· peek at it src/x.py"
    assert details_of(call, {})[0] == "path=src/x.py"


def test_a_call_with_no_account_gets_no_head() -> None:
    """Nothing written, nothing invented: the block says its tool's name, and
    the arguments are their own line — not a head dressed up as an account."""
    assert format_call(_call("read", '{"path": "src/x.py"}')) == ""
    assert details_of(_call("read", '{"path": "src/x.py"}'), {}) == ["path=src/x.py"]


def test_an_intent_without_a_value_is_still_a_line() -> None:
    """Some points need no argument (a command, a search): what alone reads fine."""
    call = _call("search", '{"pattern": "TODO"}')
    call.intent = Intent(what="search the tree")
    assert format_call(call) == "· search the tree"


def test_an_account_written_as_a_plain_string_still_renders() -> None:
    """The model skipping the object shape is a misspelling, not a crash:
    the words stand for the account."""
    call = _call("nope", '{"path": "src/x.py", "intent": "peek at it"}')
    assert format_call(call) == "· peek at it"


def test_the_context_meter_fills_green_to_red(tmp_path) -> None:
    """The header's bar: `METER_WIDTH` cells filled to the window's share, the
    percentage behind it — each cell coloured where it sits on the ramp, so the
    empty ones are green and a full bar ends red."""
    agent = Agent(SilentProvider(), cwd=tmp_path, tools=[], session=Session.create(tmp_path / "s"))
    agent.context_window = 400_000

    def meter(used: int) -> str:
        agent.stats.context_tokens = used
        return ctx_meter(agent).plain

    assert meter(0) == "ctx ░░░░░░░░░░ 0%"
    assert meter(200_000) == "ctx █████░░░░░ 50%"
    assert meter(400_000) == f"ctx {METER_FULL * METER_WIDTH} 100%"
    # the bar itself runs down the ramp: green at the start, red at the end
    assert _meter_colour(0.0) == METER_STOPS[0][1]
    assert _meter_colour(1.0) == METER_STOPS[-1][1]


def test_a_windowless_run_has_no_meter_to_fill(tmp_path) -> None:
    agent = Agent(SilentProvider(), cwd=tmp_path, tools=[], session=Session.create(tmp_path / "s"))
    agent.context_window = 0
    assert ctx_meter(agent).plain == "ctx off"
    assert "ctx off" in stats_text(agent, plain=True)
