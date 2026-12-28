"""End-to-end test of the agent loop with a fake provider (no network)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from manivelle import (
    DEFAULT_SYSTEM,
    Agent,
    Delta,
    Error,
    RetryPolicy,
    RetryScheduled,
    Session,
    TextDelta,
    ToolBlocked,
    ToolCall,
    ToolFinished,
    ToolStarted,
    TurnDone,
)
from manivelle.tools import IntentArg, Tool, ToolContext
from manivelle.types import Compacted, Intent, Usage


class EchoArgs(BaseModel):
    text: str = Field(description="Text to echo.")
    intent: IntentArg


class Echo(Tool[EchoArgs]):
    args_model = EchoArgs
    description = "Echo text back."

    async def run(self, args: EchoArgs, ctx: ToolContext) -> str:
        return f"echo: {args.text}"


class QuietArgs(BaseModel):
    """An argument model with no account field: only the fallback is possible."""

    text: str = ""


class SilentEcho(Tool[QuietArgs]):
    args_model = QuietArgs
    intent = Intent(what="echo", where="args.text")

    async def run(self, args: QuietArgs, ctx: ToolContext) -> str:
        return f"echo: {args.text}"


class FakeProvider:
    """Yields a scripted sequence of deltas, one list per model request."""

    def __init__(self, script: list[Any]) -> None:
        self.script = script
        self.requests: list[list[dict[str, Any]]] = []

    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        self.requests.append(messages)
        response = self.script.pop(0)
        if isinstance(response, Exception):
            raise response
        for delta in response:
            if isinstance(delta, Exception):
                raise delta
            yield delta


def make_agent(tmp: Path, provider: FakeProvider, tools: list[Tool[Any]] | None = None, **kwargs: Any) -> Agent:
    """An agent whose session log lives directly in `tmp` (no `.manivelle/...`)."""
    session = Session.create(tmp)
    return Agent(provider, cwd=tmp, session=session, tools=[Echo()] if tools is None else tools, **kwargs)


def collect(agent: Agent, text: str) -> list[Any]:
    async def run() -> list[Any]:
        return [event async for event in agent.chat(text)]

    return asyncio.run(run())


def test_text_only_turn(tmp_path: Path) -> None:
    provider = FakeProvider([[Delta(text="hello "), Delta(text="world")]])
    agent = make_agent(tmp_path, provider)
    events = collect(agent, "hi")
    assert [e for e in events if isinstance(e, TextDelta)] == [TextDelta("hello "), TextDelta("world")]
    assert isinstance(events[-1], TurnDone)
    roles = [m["role"] for m in agent.session.messages()]
    assert roles == ["user", "assistant"]


def test_tool_call_round_trip(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            [
                Delta(text="let me echo"),
                _tc(0, "c1", "echo", '{"te'),
                _tc(0, None, None, 'xt": "hey", "intent": {"what": "echo it back", "where": "args.text"}}'),
            ],
            [Delta(text="done")],
        ]
    )
    agent = make_agent(tmp_path, provider)
    events = collect(agent, "go")
    assert isinstance(events[1], ToolStarted) and events[1].call.name == "echo"
    finished = next(e for e in events if isinstance(e, ToolFinished))
    assert finished.result == "echo: hey"  # streamed arguments reassembled + validated
    messages = agent.session.messages()
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[2]["tool_call_id"] == "c1"
    # Second request carried the tool result back to the model.
    assert provider.requests[1][-1]["role"] == "tool"


def _tc(index: int, id: str | None, name: str | None, arguments: str | None) -> Delta:
    from manivelle.types import ToolCallDelta

    return Delta(tool_call=ToolCallDelta(index=index, id=id, name=name, arguments=arguments))


def _echo_call(name: str = "echo", text: str = "hey", account: dict[str, str] | None = None, index: int = 0) -> Delta:
    """A call to `Echo` as the model writes it, account included (or as given)."""
    arguments = json.dumps(
        {"text": text, "intent": account or {"what": f"echo {text} back", "where": "args.text"}}
    )
    return _tc(index, "c2" if index else "c1", name, arguments)


def test_a_call_travels_with_the_account_it_came_with(tmp_path: Path) -> None:
    """The model says what the call is for; the tool reads the argument that
    account names into `value`, so the transcript shows the model's own words."""
    provider = FakeProvider([[_echo_call(), Delta(text="ok")], [Delta(text="done")]])
    agent = make_agent(tmp_path, provider)
    events = collect(agent, "go")
    started = next(e for e in events if isinstance(e, ToolStarted))
    assert started.call.intent == Intent(what="echo hey back", where="args.text", value="hey")


def test_a_call_without_an_account_falls_back_to_the_tool(tmp_path: Path) -> None:
    """Not every model fills the field in; the tool's own declaration is there."""
    provider = FakeProvider([[_tc(0, "c1", "silent_echo", '{"text": "hey"}'), Delta(text="ok")], [Delta(text="done")]])
    agent = make_agent(tmp_path, provider, tools=[SilentEcho()])
    collect(agent, "go")
    logged = agent.session.entries[1].message["tool_calls"][0]
    assert logged["intent"] == {"what": "echo", "where": "args.text", "value": ""}


def test_the_intent_is_logged_and_never_sent_back(tmp_path: Path) -> None:
    """It is for the reader, not the model: the log keeps it, the request drops it."""
    provider = FakeProvider([[_echo_call(), Delta(text="ok")], [Delta(text="done")]])
    agent = make_agent(tmp_path, provider)
    collect(agent, "go")
    logged = agent.session.entries[1].message["tool_calls"][0]
    assert logged["intent"] == {"what": "echo hey back", "where": "args.text", "value": "hey"}
    sent = provider.requests[-1][2]["tool_calls"][0]  # the next request: the call as it was sent
    assert json.loads(sent["arguments"]) == {"text": "hey", "intent": {"what": "echo hey back", "where": "args.text"}}
    assert "intent" not in sent  # ... and the account we filled in is not part of it


def test_an_unknown_tool_call_keeps_no_intent(tmp_path: Path) -> None:
    """No tool by that name means nothing to ask; the arguments stand for it."""
    # one stream, two indices: a call the agent has no tool for, next to a real one
    provider = FakeProvider(
        [
            [
                _tc(0, "c1", "nope", '{"a": 1}'),
                _echo_call(text="hi", account={"what": "say hi"}, index=1),
            ],
            [Delta(text="ok")],
            [],
        ]
    )
    agent = make_agent(tmp_path, provider)
    collect(agent, "go")
    calls = {call["name"]: call for call in agent.session.entries[1].message["tool_calls"]}
    assert calls["nope"].get("intent") is None and calls["echo"].get("intent")


def test_unknown_tool_returns_error_message(tmp_path: Path) -> None:
    provider = FakeProvider([[_tc(0, "c1", "nope", "{}")], [Delta(text="ok")]])
    agent = make_agent(tmp_path, provider)
    events = collect(agent, "go")
    finished = next(e for e in events if isinstance(e, ToolFinished))
    assert finished.result.startswith("Error: unknown tool")


def test_plugin_hooks_block_and_observe(tmp_path: Path) -> None:
    provider = FakeProvider([[_tc(0, "c1", "echo", '{"text": "x"}')], [Delta(text="ok")]])
    agent = make_agent(tmp_path, provider)

    async def blocker(call: ToolCall) -> str | None:
        raise ToolBlocked("nope")

    seen: list[tuple[str, str]] = []

    async def observer(call: ToolCall, result: str) -> None:
        seen.append((call.name, result))

    agent.on("tool_call", blocker)
    agent.on("tool_result", observer)
    events = collect(agent, "go")
    finished = next(e for e in events if isinstance(e, ToolFinished))
    assert finished.result == "Blocked by policy: nope"
    assert seen == []  # blocked calls skip tool_result hooks


def test_usage_stats(tmp_path: Path) -> None:
    provider = FakeProvider([[Delta(text="hi", usage=Usage(prompt_tokens=100, completion_tokens=20))]])
    agent = make_agent(tmp_path, provider)
    collect(agent, "x")
    assert agent.stats.prompt_tokens == 100
    assert agent.stats.completion_tokens == 20
    assert agent.stats.context_tokens == 100
    assert agent.stats.turns == 1


def test_auto_compact(tmp_path: Path) -> None:
    # Turn 1: a tool exchange. Turn 2: context is "full", so compaction kicks in
    # before the next request (summary call, then the real answer).
    provider = FakeProvider(
        [
            [_tc(0, "c1", "echo", '{"text": "a"}')],
            [Delta(text="ok")],
            [Delta(text="Summary: user demoed echo.")],
            [Delta(text="continued")],
        ]
    )
    agent = make_agent(tmp_path, provider, context_window=10_000, compact_at=0.5, compact_keep=2)
    collect(agent, "go")
    agent.stats.context_tokens = 9_000  # pretend the context grew past the threshold (5_000)
    events = collect(agent, "again")
    assert any(isinstance(e, Compacted) for e in events)
    assert any(e.message.get("role") == "summary" for e in agent.session.entries)
    # The next model request starts from the summary, not the raw history.
    last_request = provider.requests[-1]
    assert "Summary: user demoed echo." in last_request[1]["content"]
    assert len(last_request) < 6  # compacted: summary + kept messages, not full history


def test_an_empty_summary_does_not_replace_history(tmp_path: Path) -> None:
    """A summary the model returned blank must not wipe the conversation."""
    # The blank response is the compaction call; the turn after it still answers.
    provider = FakeProvider([[Delta(text="go")], [Delta(text="   \n ")], [Delta(text="ok")]])
    agent = make_agent(tmp_path, provider, context_window=10_000, compact_at=0.5, compact_keep=2)
    agent.stats.context_tokens = 9_000
    events = collect(agent, "again")
    assert not any(e.message.get("role") == "summary" for e in agent.session.entries)
    assert not any(isinstance(e, Compacted) for e in events)
    assert any(e.message.get("role") == "user" for e in agent.session.entries)  # history kept


def test_a_second_summary_builds_on_the_first(tmp_path: Path) -> None:
    """The newest summary is prior context, not conversation to summarize again."""
    provider = FakeProvider(
        [
            [Delta(text="ok")],
            [Delta(text="first gist")],  # first compaction
            [Delta(text="ok")],
            [Delta(text="ok")],
            [Delta(text="second gist")],  # second compaction
            [Delta(text="ok")],
        ]
    )
    agent = make_agent(tmp_path, provider, context_window=10_000, compact_at=0.5, compact_keep=1)
    collect(agent, "one")
    agent.stats.context_tokens = 9_000
    collect(agent, "two")
    agent.stats.context_tokens = 9_000
    collect(agent, "three")
    compactions = [request for request in provider.requests if request[1]["content"].startswith("[Already summarized]")]
    assert compactions, "expected a compaction that carries the previous summary"
    carried = compactions[-1][1]["content"]
    assert carried.count("first gist") == 1  # labelled once, not repeated as conversation too


def test_session_persistence_round_trip(tmp_path: Path) -> None:
    provider = FakeProvider([[Delta(text="hi")]])
    agent = make_agent(tmp_path, provider)
    collect(agent, "hello")
    reloaded = Session.open(agent.session.path)
    assert [m["content"] for m in reloaded.messages()] == ["hello", "hi"]


def test_stats_reset_clears_the_counters(tmp_path: Path) -> None:
    provider = FakeProvider([[Delta(text="hi", usage=Usage(prompt_tokens=10, completion_tokens=2))]])
    agent = make_agent(tmp_path, provider)
    collect(agent, "x")
    agent.stats.reset()
    assert agent.stats.prompt_tokens == 0
    assert agent.stats.completion_tokens == 0 and agent.stats.turns == 0


def test_cached_tokens_are_not_double_counted(tmp_path: Path) -> None:
    # Endpoint reports the FULL input (cache included) and repeats the cached
    # part: it must not be added a second time.
    provider = FakeProvider([[Delta(text="hi", usage=Usage(prompt_tokens=100, completion_tokens=5, cached_prompt_tokens=80))]])
    agent = make_agent(tmp_path, provider)
    collect(agent, "x")
    assert agent.stats.prompt_tokens == 100
    assert agent.stats.cached_tokens == 80


def test_separately_reported_cache_tokens_are_added(tmp_path: Path) -> None:
    # Endpoint reports only the NON-cached remainder plus the cache separately:
    # both halves belong to the input total.
    provider = FakeProvider([[Delta(text="hi", usage=Usage(prompt_tokens=20, completion_tokens=5, reported_cache_tokens=80))]])
    agent = make_agent(tmp_path, provider)
    collect(agent, "x")
    assert agent.stats.prompt_tokens == 100
    assert agent.stats.cached_tokens == 80


def test_no_cache_reporting_leaves_totals_untouched(tmp_path: Path) -> None:
    provider = FakeProvider([[Delta(text="hi", usage=Usage(prompt_tokens=100, completion_tokens=5))]])
    agent = make_agent(tmp_path, provider)
    collect(agent, "x")
    assert (agent.stats.prompt_tokens, agent.stats.cached_tokens) == (100, 0)


def test_every_request_counts_its_full_prompt(tmp_path: Path) -> None:
    # The context is re-sent every request, so the input total grows with the
    # number of requests — that is what "tokens sent to the model" means.
    provider = FakeProvider(
        [
            [Delta(text="a", usage=Usage(prompt_tokens=10, completion_tokens=1))],
            [Delta(text="b", usage=Usage(prompt_tokens=25, completion_tokens=1))],
        ]
    )
    agent = make_agent(tmp_path, provider)
    collect(agent, "x")
    collect(agent, "y")
    assert agent.stats.prompt_tokens == 35
    assert agent.stats.context_tokens == 25  # most recent request only


def test_provider_error_becomes_error_event(tmp_path: Path) -> None:
    # The agent must not let provider failures escape the loop: they surface
    # as an Error event and end the turn cleanly.
    from manivelle import Error
    from manivelle.provider import ProviderError

    async def failing_stream(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        raise ProviderError("HTTP 500: boom")
        yield Delta()  # pragma: no cover

    provider = FakeProvider([])
    provider.stream = failing_stream  # type: ignore[method-assign]
    agent = make_agent(tmp_path, provider)
    events = collect(agent, "x")
    assert isinstance(events[-1], Error)
    assert "HTTP 500" in events[-1].message


def test_session_ignores_legacy_parent_fields(tmp_path: Path) -> None:
    # Older session files carry id/parent per entry; the log is linear now,
    # but they must still load (parent is simply ignored).
    provider = FakeProvider([[Delta(text="hi")]])
    agent = make_agent(tmp_path, provider)
    collect(agent, "hello")
    lines = agent.session.path.read_text().splitlines()
    path = agent.session.path
    path.write_text("\n".join(line.replace('"id": "', '"parent": "p", "id": "') for line in lines) + "\n")
    reloaded = Session.open(path)
    assert [m["content"] for m in reloaded.messages()] == ["hello", "hi"]


def test_new_session_starts_a_fresh_log(tmp_path: Path) -> None:
    from manivelle.display import run_command

    provider = FakeProvider([[Delta(text="hi")], [Delta(text="hi")]])
    agent = make_agent(tmp_path, provider)
    collect(agent, "hello")
    old_path = agent.session.path

    async def noop(line: str) -> None: ...

    asyncio.run(run_command(agent, noop, "/new"))
    assert agent.session.path != old_path
    assert agent.session.entries == []
    assert agent.stats.turns == 0
    collect(agent, "again")
    assert [m["content"] for m in agent.session.messages()] == ["again", "hi"]


def test_async_plugin_setup_is_awaited(tmp_path: Path) -> None:
    import asyncio

    from manivelle import setup_plugin

    plugin = tmp_path / "async_plugin.py"
    plugin.write_text(
        "from manivelle import Agent, Intent, Tool, ToolContext\n"
        "from manivelle.tools import IntentArg\n"
        "from pydantic import BaseModel\n"
        "class A(BaseModel):\n"
        "    intent: IntentArg\n"
        "class Late(Tool[A]):\n"
        "    args_model = A\n"
        "    description = 'late'\n"
        "    intent = Intent(what='say late')\n"
        "    async def run(self, args: A, ctx: ToolContext) -> str:\n"
        "        return 'ok'\n"
        "async def setup(agent: Agent) -> None:\n"
        "    agent.register_tool(Late())\n"
    )
    provider = FakeProvider([[_tc(0, "c1", "late", '{"intent": {"what": "late"}}')], [Delta(text="ok")], []])
    agent = make_agent(tmp_path, provider)

    async def go() -> None:
        await setup_plugin(agent, plugin)

    asyncio.run(go())
    assert "late" in agent.tools
    events = collect(agent, "go")
    finished = next(e for e in events if isinstance(e, ToolFinished))
    assert finished.result == "ok"


def test_sync_loader_rejects_async_setup(tmp_path: Path) -> None:
    from manivelle import Agent, load_plugin

    plugin = tmp_path / "async_plugin.py"
    plugin.write_text("async def setup(agent): ...\n")
    agent = Agent(FakeProvider([]), cwd=tmp_path, tools=[])
    try:
        load_plugin(agent, plugin)
    except ImportError as exc:
        assert "setup_plugin" in str(exc)  # points at the async way
    else:
        raise AssertionError("expected ImportError for async setup via sync loader")


def test_a_plugin_tool_without_an_intent_is_refused(tmp_path: Path) -> None:
    """The rule reaches plugins: they register through `Agent.register_tool`,
    so a tool that says nothing about itself fails there, by name."""
    from manivelle import ToolError, load_plugin

    plugin = tmp_path / "silent_plugin.py"
    plugin.write_text(
        "from manivelle import Agent, Tool, ToolContext\n"
        "from pydantic import BaseModel\n"
        "class A(BaseModel):\n"
        "    pass\n"
        "class Silent(Tool[A]):\n"
        "    args_model = A\n"
        "    description = 'says nothing'\n"
        "    async def run(self, args: A, ctx: ToolContext) -> str:\n"
        "        return 'ok'\n"
        "def setup(agent: Agent) -> None:\n"
        "    agent.register_tool(Silent())\n"
    )
    agent = make_agent(tmp_path, FakeProvider([]))
    with pytest.raises(ToolError, match="cannot say what a call of it is for"):
        load_plugin(agent, plugin)
    assert "silent" not in agent.tools


def test_the_session_document_carries_the_run(tmp_path: Path) -> None:
    """Everything needed to restore the run is in the file: model identity and
    accounting included, not just the log."""
    provider = FakeProvider([[Delta(text="hi", usage=Usage(prompt_tokens=50, completion_tokens=7))]])
    agent = make_agent(tmp_path, provider)
    provider.model, provider.base_url = "some-model", "http://localhost:1/v1"
    agent.adopt_session(agent.session)
    collect(agent, "hello")

    document = json.loads(agent.session.path.read_text())
    assert document["model"] == "some-model"
    assert document["cwd"] == str(tmp_path)
    assert document["stats"]["prompt_tokens"] == 50
    assert document["stats"]["turns"] == 1


def test_restoring_a_session_resumes_its_history_and_accounting(tmp_path: Path) -> None:
    """A second run picks up the stored log *and* what its requests cost."""
    first = FakeProvider([[Delta(text="hi", usage=Usage(prompt_tokens=50, completion_tokens=7))]])
    agent = make_agent(tmp_path, first)
    collect(agent, "hello")
    path, spent = agent.session.path, agent.stats.prompt_tokens

    second = FakeProvider([[Delta(text="continued")]])
    restored = Agent(second, cwd=tmp_path, session=Session.open(path), tools=[Echo()])
    assert restored.stats.prompt_tokens == spent  # the earlier request is still counted
    events = collect(restored, "and again?")
    assert isinstance(events[-1], TurnDone)
    # The model sees the whole old conversation, then the new message.
    assert [m["role"] for m in second.requests[0]] == ["system", "user", "assistant", "user"]
    assert second.requests[0][2]["content"] == "hi"


def test_resume_switches_to_a_stored_session(tmp_path: Path) -> None:
    """`resume` finds a stored session by id and takes over its history."""
    from manivelle.session import SessionError

    provider = FakeProvider([[Delta(text="a", usage=Usage(prompt_tokens=10, completion_tokens=1))]])
    stored = Agent(provider, cwd=tmp_path, tools=[Echo()])
    collect(stored, "the stored one")

    second = Agent(FakeProvider([[Delta(text="b")]]), cwd=tmp_path, tools=[Echo()])
    second.resume(stored.session.id[:6])
    assert second.session.id == stored.session.id
    assert second.stats.prompt_tokens == 10  # its accounting came along
    assert len(second.session.entries) == 2
    with pytest.raises(SessionError):
        second.resume("nope")


def test_new_session_keeps_the_old_document_intact(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            [Delta(text="a", usage=Usage(prompt_tokens=10, completion_tokens=1))],
            [Delta(text="b", usage=Usage(prompt_tokens=20, completion_tokens=2))],
        ]
    )
    agent = make_agent(tmp_path, provider)
    collect(agent, "first")
    old_path = agent.session.path
    agent.new_session()
    collect(agent, "second")

    document = json.loads(old_path.read_text())
    assert document["stats"]["prompt_tokens"] == 10  # the old run's final numbers
    assert len(document["entries"]) == 2  # the old log is untouched
    assert len(agent.session.entries) == 2  # the new one is separate


def test_a_repaired_log_survives_an_interrupt(tmp_path: Path) -> None:
    """An interrupted turn must not leave a dangling tool call in the document."""
    provider = FakeProvider([[_tc(0, "c1", "echo", '{"text": "x"}')], [Delta(text="ok")]])
    agent = make_agent(tmp_path, provider)
    agent.session.append({"role": "user", "content": "go"})
    agent.session.append({"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "name": "echo", "arguments": "{}"}]})
    agent.session.repair()
    assert agent.session.entries[-1].message["tool_call_id"] == "c1"


def test_the_working_directory_context_files_join_the_system_prompt(tmp_path: Path) -> None:
    """`AGENT.md` and `AGENTS.md` in the working directory are read at startup
    and appended to the system prompt under their own headings. Without either,
    the prompt is the default. `PI.md` is not a context file any more.

    `sandbox=False` keeps the sandbox's own section out of the way, so what is
    being checked here is the context files and not both at once.
    """
    provider = FakeProvider([[Delta(text="ok")]])
    assert make_agent(tmp_path, provider, sandbox=False).system == DEFAULT_SYSTEM
    (tmp_path / "AGENTS.md").write_text("follow project conventions")
    assert make_agent(tmp_path, provider, sandbox=False).system == (
        f"{DEFAULT_SYSTEM}\n\n# AGENTS.md\n\nfollow project conventions"
    )
    (tmp_path / "AGENT.md").write_text("always use tabs")
    assert make_agent(tmp_path, provider, sandbox=False).system == (
        f"{DEFAULT_SYSTEM}\n\n# AGENT.md\n\nalways use tabs"
        "\n\n# AGENTS.md\n\nfollow project conventions"
    )
    (tmp_path / "PI.md").write_text("this should be ignored")
    assert "this should be ignored" not in make_agent(tmp_path, provider, sandbox=False).system


def test_the_sandbox_tells_the_model_where_it_may_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A model that keeps writing to a read-only path needs to know why, so the
    mount view goes into the system prompt — and stays out of it when off."""
    monkeypatch.setenv("MANIVELLE_SANDBOXED", "1")
    provider = FakeProvider([[Delta(text="ok")]])
    assert "# Sandbox" in make_agent(tmp_path, provider).system
    assert str(tmp_path) in make_agent(tmp_path, provider).system
    assert "# Sandbox" not in make_agent(tmp_path, provider, sandbox=False).system


def test_a_transient_stream_failure_is_retried_without_logging_the_partial_answer(tmp_path: Path) -> None:
    from manivelle.provider import ProviderError

    provider = FakeProvider(
        [
            [Delta(text="partial"), ProviderError("HTTP 503: busy", status=503)],
            [Delta(text="done")],
        ]
    )
    agent = make_agent(tmp_path, provider, retry=RetryPolicy(max_retries=1, base_delay=0, max_delay=0))
    events = collect(agent, "go")

    assert len(provider.requests) == 2
    scheduled = [event for event in events if isinstance(event, RetryScheduled)]
    assert len(scheduled) == 1 and scheduled[0].attempt == 1
    assert [event.text for event in events if isinstance(event, TextDelta)] == ["partial", "done"]
    assistant = [message for message in agent.session.messages() if message["role"] == "assistant"]
    assert [message["content"] for message in assistant] == ["done"]


def test_a_non_retryable_http_error_is_not_retried(tmp_path: Path) -> None:
    from manivelle.provider import ProviderError

    provider = FakeProvider([ProviderError("HTTP 401: unauthorized", status=401), [Delta(text="unused")]])
    agent = make_agent(tmp_path, provider)
    events = collect(agent, "go")

    assert len(provider.requests) == 1
    assert isinstance(events[-1], Error)
    assert not any(isinstance(event, RetryScheduled) for event in events)


def test_retry_budget_is_bounded_and_the_final_error_is_emitted(tmp_path: Path) -> None:
    from manivelle.provider import ProviderError

    provider = FakeProvider([ProviderError("HTTP 503: busy", status=503) for _ in range(3)])
    agent = make_agent(tmp_path, provider, retry=RetryPolicy(max_retries=2, base_delay=0, max_delay=0))
    events = collect(agent, "go")

    assert len(provider.requests) == 3
    assert len([event for event in events if isinstance(event, RetryScheduled)]) == 2
    assert isinstance(events[-1], Error)


def test_an_empty_response_is_retried(tmp_path: Path) -> None:
    provider = FakeProvider([[], [Delta(text="done")]])
    agent = make_agent(tmp_path, provider, retry=RetryPolicy(max_retries=1, base_delay=0, max_delay=0))
    events = collect(agent, "go")

    assert len(provider.requests) == 2
    scheduled = next(event for event in events if isinstance(event, RetryScheduled))
    assert "empty response" in scheduled.message
    assert isinstance(events[-1], TurnDone)
    assert agent.session.messages()[-1]["content"] == "done"


def test_an_empty_response_is_an_error_after_the_retry_budget(tmp_path: Path) -> None:
    provider = FakeProvider([[], []])
    agent = make_agent(tmp_path, provider, retry=RetryPolicy(max_retries=1, base_delay=0, max_delay=0))
    events = collect(agent, "go")

    assert len(provider.requests) == 2
    assert isinstance(events[-1], Error)
    assert "empty response" in events[-1].message
    assert [message["role"] for message in agent.session.messages()] == ["user"]


def test_a_retry_after_a_tool_result_does_not_rerun_the_tool(tmp_path: Path) -> None:
    from manivelle.provider import ProviderError

    provider = FakeProvider(
        [
            [_echo_call()],
            ProviderError("HTTP 503: busy", status=503),
            [Delta(text="done")],
        ]
    )
    agent = make_agent(tmp_path, provider, retry=RetryPolicy(max_retries=1, base_delay=0, max_delay=0))
    events = collect(agent, "go")

    assert len(provider.requests) == 3
    assert len([event for event in events if isinstance(event, ToolFinished)]) == 1
    assert [message["role"] for message in agent.session.messages()] == ["user", "assistant", "tool", "assistant"]


def test_compaction_retries_and_discards_partial_summary_output(tmp_path: Path) -> None:
    from manivelle.provider import ProviderError

    provider = FakeProvider(
        [
            [Delta(text="first")],
            [Delta(text="partial"), ProviderError("HTTP 503: busy", status=503)],
            [Delta(text="summary")],
            [Delta(text="continued")],
        ]
    )
    agent = make_agent(
        tmp_path,
        provider,
        context_window=10_000,
        compact_at=0.5,
        compact_keep=2,
        retry=RetryPolicy(max_retries=1, base_delay=0, max_delay=0),
    )
    collect(agent, "one")
    agent.stats.context_tokens = 9_000
    events = collect(agent, "again")

    assert any(isinstance(event, RetryScheduled) for event in events)
    compacted = next(event for event in events if isinstance(event, Compacted))
    assert compacted.summary == "summary"
    assert agent.session.summary() == "summary"
