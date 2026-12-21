"""Sessions: one JSON document per conversation, holding everything needed
to restore it.

A session file carries the metadata (id, creation time, model, working
directory), the token accounting of the run, and the log of entries — the
messages of the conversation in order. The log stays append-only from the
agent's point of view, but the file is rewritten as a whole on every write, so
a session is always one complete document: a crash can never leave a half
entry behind.

Contents: `Session` (`create` for a new timestamped document, `open` to
restore one — older `.jsonl` logs are read and upgraded — `append`, `repair`,
and `messages()` for the model-compatible view, where a `summary` entry
written by compaction replaces everything older than it), `Entry`,
`SessionInfo`/`list_sessions`/`find_session` for browsing what is on disk, and
`SessionError`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .types import new_id

SCHEMA_VERSION = 2
SUFFIX = ".json"  # session documents; older sessions live on as ".jsonl" logs
INTERRUPTED = "Interrupted by user."
PREVIEW_CHARS = 80


class SessionError(RuntimeError):
    """The file is not a session we can read (a corrupt document, not a log)."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(slots=True)
class Entry:
    """One record of the log: a message plus when it was written."""

    id: str
    message: dict[str, Any]
    ts: str = ""


def _is_log_line(line: str) -> bool:
    """Whether one line is a log record (an entry) rather than a document header.

    Both start with `{`, so the shape decides: a record carries its message, a
    document starts with its own metadata (version, id, created, ...).
    """
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict) and "message" in parsed


def _entries(records: Any) -> list[Entry]:
    """The readable records of a document or a log; malformed ones are skipped."""
    entries = []
    for record in records or []:
        if not isinstance(record, dict) or not isinstance(record.get("message"), dict):
            continue
        entries.append(
            Entry(id=str(record.get("id") or new_id()), message=record["message"], ts=str(record.get("ts") or ""))
        )
    return entries


@dataclass(slots=True)
class Session:
    """A conversation: metadata, accounting, and the entry log."""

    path: Path
    id: str = field(default_factory=new_id)
    created: str = field(default_factory=_now)
    cwd: str = ""
    model: str = ""
    base_url: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    entries: list[Entry] = field(default_factory=list, repr=False)
    _legacy_path: Path | None = field(default=None, repr=False)  # a .jsonl we opened and will upgrade

    @classmethod
    def create(cls, directory: Path, **meta: Any) -> Session:
        """Start a new, timestamped session document in `directory` (not written yet)."""
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        return cls(path=directory / f"{stamp}-{new_id()}{SUFFIX}", **meta)

    @classmethod
    def open(cls, path: Path) -> Session:
        """Restore a session document.

        Anything that is not there yet is fine (a fresh log), but a file that
        exists and cannot be read raises `SessionError` rather than silently
        starting empty — that would overwrite the conversation on the next
        append. Legacy `.jsonl` logs load as entries only and are upgraded to
        the JSON document on the first write.
        """
        data, entries = _load(path)
        is_log = not str(data.get("id") or "") and path.suffix == ".jsonl" and not path.with_suffix(SUFFIX).exists()
        session = cls(
            path=path.with_suffix(SUFFIX) if is_log else path,
            # No id in the data (a log): the file name's suffix stands in for it.
            id=str(data.get("id") or path.stem.rsplit("-", 1)[-1]),
            created=str(data.get("created") or _from_mtime(path)),
            cwd=str(data.get("cwd") or ""),
            model=str(data.get("model") or ""),
            base_url=str(data.get("base_url") or ""),
            stats=dict(data.get("stats") or {}),
            entries=entries,
            # A log gets replaced by its document on the first write.
            _legacy_path=path if is_log else None,
        )
        return session

    def append(self, message: dict[str, Any]) -> Entry:
        """Add one message to the log and persist the whole document."""
        entry = Entry(id=new_id(), message=message, ts=_now())
        self.entries.append(entry)
        self.save()
        return entry

    def save(self) -> None:
        """Write the document atomically (temp file, then rename).

        The rename makes a session all-or-nothing: readers always see either
        the previous document or the new one, never a truncated tail. Upgrading
        a legacy log is folded in here, so the old file only goes away once the
        replacement is safely on disk.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.parent / f".{self.path.name}.{os.getpid()}.tmp"
        temp.write_text(json.dumps(self.to_dict(), ensure_ascii=False))
        os.replace(temp, self.path)
        if (legacy := self._legacy_path) is not None:
            legacy.unlink(missing_ok=True)
            self._legacy_path = None

    def repair(self) -> bool:
        """Answer tool calls an interrupted turn left dangling.

        An assistant message with `tool_calls` must be followed by a result for
        every call, or the next request is malformed. Returns True when the log
        was extended.
        """
        last = self.entries[-1].message if self.entries else None
        if not (last and last.get("role") == "assistant" and last.get("tool_calls")):
            return False
        for call in last["tool_calls"]:
            self.append({"role": "tool", "tool_call_id": call["id"], "content": INTERRUPTED})
        return True

    def messages(self) -> list[dict[str, Any]]:
        """Model-compatible messages.

        A `summary` entry (inserted by compaction) replaces everything older
        than it: the context becomes [summary, ...messages after it]. Results
        whose call fell on the far side of that cut are dropped with it, since
        the provider would reject them — see `_safe_cut`. Transcript-only fields
        (reasoning) never go back to the model.
        """
        messages = [provider_message(entry.message) for entry in self.entries]
        last_summary = max((i for i, m in enumerate(messages) if m.get("role") == "summary"), default=-1)
        if last_summary == -1:
            return messages
        summary = messages[last_summary]
        kept = messages[last_summary + 1 :]
        return [
            {"role": "user", "content": f"[Summary of the earlier conversation]\n{summary['content']}"},
            *kept[_safe_cut(kept, 0) :],
        ]

    def to_dict(self) -> dict[str, Any]:
        """The full document: everything needed to restore this session."""
        return {
            "version": SCHEMA_VERSION,
            "id": self.id,
            "created": self.created,
            "cwd": self.cwd,
            "model": self.model,
            "base_url": self.base_url,
            "stats": self.stats,
            "entries": [{"id": e.id, "ts": e.ts, "message": e.message} for e in self.entries],
        }

    def summary(self) -> str:
        """The newest `summary` entry's text, or "" when there is none.

        Compaction carries this forward so the next summary builds on the last
        one instead of re-summarizing it as though it were fresh conversation.
        """
        for entry in reversed(self.entries):
            message = entry.message
            if message.get("role") == "summary" and message.get("content"):
                return str(message["content"])
        return ""

    def last_user_message(self) -> str:
        """The most recent user message (what a restored session was about)."""
        for entry in reversed(self.entries):
            message = entry.message
            if message.get("role") == "user" and message.get("content"):
                return str(message["content"])
        return ""

    def prompts(self) -> list[str]:
        """What was asked of this session, in order, most recent last.

        Read from the log rather than kept beside it, so it needs no second
        store and survives any restore — a resumed session recalls its own
        prompts, and the same list is what the line REPL's history is seeded
        from. Empty prompts are dropped, and a repeat of the one before it
        kept: asked twice on purpose, it should be recalled twice.
        """
        return [
            text
            for message in (entry.message for entry in self.entries)
            if message.get("role") == "user" and (text := str(message.get("content") or "").strip())
        ]

    def title(self, width: int = PREVIEW_CHARS) -> str:
        """A one-line description for lists: the last thing the user asked."""
        return one_line(self.last_user_message(), width) or "(empty)"

    def __str__(self) -> str:
        return f"Session({self.path.name}, {len(self.entries)} entries)"


def one_line(text: str, width: int = PREVIEW_CHARS) -> str:
    """`text` folded onto one line, cut to `width` display columns (an ellipsis if cut)."""
    flat = " ".join(text.split())
    return flat[: width - 1] + "…" if len(flat) > width else flat


def provider_message(message: dict[str, Any]) -> dict[str, Any]:
    """A stored message as the provider should see it: no transcript-only fields.

    `reasoning` and each call's `intent` are for the reader — a restored
    transcript still shows them, the model gets neither (the `intent` we add to
    a logged call; the account the model itself wrote is part of `arguments`).
    """
    stripped = {key: value for key, value in message.items() if key != "reasoning"}
    if calls := stripped.get("tool_calls"):
        stripped["tool_calls"] = [{k: v for k, v in call.items() if k != "intent"} for call in calls]
    return stripped


def _safe_cut(messages: list[dict[str, Any]], start: int) -> int:
    """`start`, moved past anything the cut would leave malformed.

    A provider only accepts a `tool` result that answers a call the model made
    just before it, and an assistant `tool_calls` only when every listed call has
    its result. Compaction picks its boundary by message count and cannot see
    that, so a boundary landing on an unanswered result — its call was summarized
    away — moves past that result. Anything else is already valid.
    """
    index = start
    while index < len(messages) and _orphan_result(messages, index):
        index += 1
    return index


def _orphan_result(messages: list[dict[str, Any]], index: int) -> bool:
    """Whether `index` is a tool result whose call is not among the kept messages.

    `messages` here is the window the model would be sent, so a call the summary
    swallowed is simply absent — which is exactly the case that would be rejected.
    """
    message = messages[index]
    if message.get("role") != "tool":
        return False
    return not any(
        call.get("id") == message.get("tool_call_id")
        for earlier in messages[:index]
        for call in earlier.get("tool_calls") or []
    )


def _from_mtime(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    except OSError:
        return _now()


def _load(path: Path) -> tuple[dict[str, Any], list[Entry]]:
    """Read a session file: a JSON document, or a legacy `.jsonl` log.

    The format is decided by the content, not the name: one JSON value per line
    is a log, a single document is a session (a renamed log still reads).
    """
    if not path.exists():
        return {}, []
    text = path.read_text(errors="replace")
    first = next((line for line in text.splitlines() if line.strip()), "")
    if first.lstrip().startswith("{") and not _is_log_line(first):
        try:
            document = json.loads(text)
        except json.JSONDecodeError:
            document = None
        if isinstance(document, dict):
            return {k: v for k, v in document.items() if k != "entries"}, _entries(document.get("entries"))
    # A log, one entry per line: a torn last line (a crash mid-write) is
    # skipped, everything before it survives.
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    entries = _entries(records)
    if not entries:
        raise SessionError(f"{path}: not a readable session (no entries)")
    return {}, entries


@dataclass(slots=True)
class SessionInfo:
    """What a stored session looks like from the outside, for `--list`/`--resume`."""

    path: Path
    id: str = ""
    created: str = ""
    model: str = ""
    cwd: str = ""
    entries: int = 0
    turns: int = 0
    prompt_tokens: int = 0
    title: str = ""

    def when(self) -> str:
        """Creation time, truncated to minute precision for display."""
        return self.created[:16].replace("T", " ") if self.created else "unknown"


def list_sessions(directory: Path, limit: int = 50) -> list[SessionInfo]:
    """Stored sessions, most recent first. Unreadable files are skipped."""
    if not directory.is_dir():
        return []
    paths = [p for p in directory.glob("*" + SUFFIX) if not p.name.startswith(".")]
    paths += [p for p in directory.glob("*.jsonl") if not p.name.startswith(".")]
    paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    infos = []
    for path in paths[:limit]:
        try:
            session = Session.open(path)
        except (SessionError, OSError, KeyError):
            continue
        stats = session.stats
        infos.append(
            SessionInfo(
                path=path,
                id=session.id,
                created=session.created,
                model=session.model,
                cwd=session.cwd,
                entries=len(session.entries),
                turns=int(stats.get("turns") or 0),
                prompt_tokens=int(stats.get("prompt_tokens") or 0),
                title=session.title(),
            )
        )
    return infos


def find_session(directory: Path, needle: str) -> Session | None:
    """A session by id prefix (or by path); None when nothing matches."""
    as_path = Path(needle).expanduser()
    if as_path.exists():
        return Session.open(as_path)
    for info in list_sessions(directory):
        if info.id.startswith(needle) or info.path.stem.endswith(needle):
            return Session.open(info.path)
    return None


def latest_session(directory: Path) -> Session | None:
    """The most recently written session, if any."""
    infos = list_sessions(directory, limit=1)
    return Session.open(infos[0].path) if infos else None
