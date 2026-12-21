"""Session documents: the JSON format, restoring an old one, and the helpers
that browse what is stored on disk."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from manivelle.session import (
    SCHEMA_VERSION,
    Session,
    SessionError,
    find_session,
    latest_session,
    list_sessions,
)


def make(tmp: Path, *messages: dict) -> Session:
    session = Session.create(tmp, model="m", base_url="http://x")
    for message in messages:
        session.append(message)
    return session


def test_new_session_is_a_json_document(tmp_path: Path) -> None:
    session = make(tmp_path, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"})
    document = json.loads(session.path.read_text())
    assert session.path.suffix == ".json"
    assert document["version"] == SCHEMA_VERSION
    assert document["id"] == session.id
    assert document["created"]
    assert [e["message"]["content"] for e in document["entries"]] == ["hi", "hello"]
    assert all(entry["ts"] for entry in document["entries"])  # every record is stamped


def test_a_session_restores_completely(tmp_path: Path) -> None:
    session = make(tmp_path, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"})
    session.stats = {"turns": 2, "prompt_tokens": 42}
    session.save()

    restored = Session.open(session.path)
    assert restored.id == session.id
    assert (restored.model, restored.base_url) == ("m", "http://x")
    assert [e.message["content"] for e in restored.entries] == ["hi", "hello"]
    assert restored.messages() == session.messages()
    assert restored.stats["prompt_tokens"] == 42
    assert restored.title() == "hi"


def test_saving_leaves_no_temporary_files(tmp_path: Path) -> None:
    session = make(tmp_path, {"role": "user", "content": "hi"})
    session.save()
    session.save()
    assert [p.name for p in tmp_path.iterdir()] == [session.path.name]


def test_a_legacy_log_upgrades_on_write(tmp_path: Path) -> None:
    """Older sessions are `.jsonl` logs; reading one yields entries, and the
    first write replaces it with a JSON document (the log is gone afterwards)."""
    legacy = tmp_path / "20250101-000000-abc123.jsonl"
    legacy.write_text('{"id": "1", "message": {"role": "user", "content": "old"}}\n')
    session = Session.open(legacy)
    assert [m["content"] for m in session.messages()] == ["old"]
    assert session.id == "abc123"  # taken from the file name
    assert session.created  # the file's mtime stands in for the creation time

    session.append({"role": "assistant", "content": "upgraded"})
    assert session.path == legacy.with_suffix(".json")
    assert not legacy.exists()
    document = json.loads(session.path.read_text())
    assert [e["message"]["content"] for e in document["entries"]] == ["old", "upgraded"]
    assert Session.open(session.path).messages() == session.messages()


def test_a_torn_last_line_is_skipped(tmp_path: Path) -> None:
    """A crash mid-write leaves a half line: the entries before it survive."""
    path = tmp_path / "old.jsonl"
    path.write_text('{"id": "1", "message": {"role": "user", "content": "one"}}\n{"id": "2", "mess')
    session = Session.open(path)
    assert [m["content"] for m in session.messages()] == ["one"]


def test_an_unreadable_document_is_an_error(tmp_path: Path) -> None:
    """Not silently starting empty: that would overwrite the log on append."""
    path = tmp_path / "broken.json"
    path.write_text("{ this is not a session")
    with pytest.raises(SessionError):
        Session.open(path)


def test_reasoning_stays_out_of_the_model_context(tmp_path: Path) -> None:
    session = make(
        tmp_path,
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "reasoning": "secret plan"},
    )
    assert session.messages()[1] == {"role": "assistant", "content": "hello"}
    assert session.entries[1].message["reasoning"] == "secret plan"  # still stored


def test_a_summary_entry_replaces_the_older_history(tmp_path: Path) -> None:
    session = make(
        tmp_path,
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "summary", "content": "the gist"},
        {"role": "user", "content": "three"},
    )
    roles = [m["role"] for m in session.messages()]
    assert roles == ["user", "user"]
    assert "the gist" in session.messages()[0]["content"]


def test_a_summary_never_splits_a_tool_group(tmp_path: Path) -> None:
    """A cut inside a tool-call group would send the model a malformed request."""
    session = make(
        tmp_path,
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "name": "bash", "arguments": "{}"}, {"id": "c2", "name": "bash", "arguments": "{}"}]},
        {"role": "summary", "content": "the gist"},  # compaction landed mid-group
        {"role": "tool", "tool_call_id": "c1", "content": "first"},
        {"role": "assistant", "content": "two"},
    )
    roles = [m["role"] for m in session.messages()]
    assert roles == ["user", "assistant"]  # the half-finished group went with the summarized part
    assert "tool" not in roles  # no result whose call was summarized away


def test_a_summary_keeps_an_intact_tool_group(tmp_path: Path) -> None:
    session = make(
        tmp_path,
        {"role": "user", "content": "one"},
        {"role": "summary", "content": "the gist"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "name": "bash", "arguments": "{}"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "out"},
        {"role": "assistant", "content": "two"},
    )
    messages = session.messages()
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[1]["tool_calls"][0]["id"] == "c1"  # the call and its result stay together


def test_summary_reports_the_newest_one(tmp_path: Path) -> None:
    session = make(
        tmp_path,
        {"role": "summary", "content": "the first gist"},
        {"role": "assistant", "content": "more"},
        {"role": "summary", "content": "the second gist"},
    )
    assert session.summary() == "the second gist"
    assert make(tmp_path, {"role": "user", "content": "hi"}).summary() == ""


def test_repair_answers_dangling_tool_calls(tmp_path: Path) -> None:
    session = Session.create(tmp_path)
    session.append({"role": "user", "content": "go"})
    session.append({"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "name": "bash", "arguments": "{}"}]})
    assert session.repair() is True
    last = session.entries[-1].message
    assert (last["role"], last["tool_call_id"]) == ("tool", "c1")
    assert session.repair() is False  # nothing left dangling


def test_listing_sessions_is_most_recent_first(tmp_path: Path) -> None:
    first = make(tmp_path, {"role": "user", "content": "the first thing"})
    second = make(tmp_path, {"role": "user", "content": "the second thing"})
    first.stats = {"turns": 1, "prompt_tokens": 10}
    first.save()
    second.stats = {"turns": 4, "prompt_tokens": 9_000}
    second.save()

    infos = list_sessions(tmp_path)
    assert [i.id for i in infos] == [second.id, first.id]
    newest = infos[0]
    assert (newest.entries, newest.turns, newest.prompt_tokens) == (1, 4, 9_000)
    assert newest.title == "the second thing"
    assert latest_session(tmp_path).id == second.id


def test_listing_finds_legacy_logs_too(tmp_path: Path) -> None:
    legacy = tmp_path / "20250101-000000-abc123.jsonl"
    legacy.write_text('{"id": "1", "message": {"role": "user", "content": "old"}}\n')
    assert [i.id for i in list_sessions(tmp_path)] == ["abc123"]


def test_listing_skips_unreadable_files(tmp_path: Path) -> None:
    make(tmp_path, {"role": "user", "content": "fine"})
    (tmp_path / "broken.json").write_text("nope")
    assert [i.entries for i in list_sessions(tmp_path)] == [1]


def test_finding_a_session_by_id_prefix(tmp_path: Path) -> None:
    session = make(tmp_path, {"role": "user", "content": "hi"})
    assert find_session(tmp_path, session.id[:6]).id == session.id
    assert find_session(tmp_path, session.path).id == session.id
    assert find_session(tmp_path, "zzz") is None


def test_prompts_are_the_conversation_asked() -> None:
    """The log is the history: what a session was asked, in order, empties left out."""
    with tempfile.TemporaryDirectory() as tmp:
        session = Session.create(Path(tmp))
        session.append({"role": "user", "content": "  first  "})
        session.append({"role": "assistant", "content": "done"})
        session.append({"role": "user", "content": ""})
        session.append({"role": "user", "content": "second"})
        session.append({"role": "summary", "content": "earlier…"})
        assert session.prompts() == ["first", "second"]
        assert Session.open(session.path).prompts() == ["first", "second"]  # ... and back from disk
