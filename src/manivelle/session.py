"""Sessions: conversation history persisted as JSONL.

Each entry is an append-only message record. Entries carry an id (for
referencing them); the history itself is a single linear log — the messages
for the next model request are the entries in order.

Contents: `Entry` (an id plus its message dict) and `Session` — `create` for
a new timestamped log, `open` to resume one, `append` to write, and
`messages()` to read back the model-compatible view, where a `summary` entry
written by compaction replaces everything older than it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .types import new_id


@dataclass(slots=True)
class Entry:
    id: str
    message: dict[str, Any]


@dataclass(slots=True)
class Session:
    """An append-only JSONL log of message entries."""

    path: Path
    entries: list[Entry] = field(default_factory=list)

    @classmethod
    def create(cls, directory: Path) -> Session:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        path = directory / f"{stamp}-{new_id()}.jsonl"
        return cls(path=path)

    @classmethod
    def open(cls, path: Path) -> Session:
        session = cls(path=path)
        if path.exists():
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                session.entries.append(Entry(id=data["id"], message=data["message"]))
        return session

    def append(self, message: dict[str, Any]) -> Entry:
        entry = Entry(id=new_id(), message=message)
        self.entries.append(entry)
        with self.path.open("a") as fh:
            fh.write(json.dumps({"id": entry.id, "message": message}) + "\n")
        return entry

    def messages(self) -> list[dict[str, Any]]:
        """Model-compatible messages.

        A `summary` entry (inserted by compaction) replaces everything older
        than it: the context becomes [summary, ...messages after it].
        """
        messages = [entry.message for entry in self.entries]
        last_summary = max((i for i, m in enumerate(messages) if m.get("role") == "summary"), default=-1)
        if last_summary == -1:
            return messages
        summary = messages[last_summary]
        return [
            {"role": "user", "content": f"[Summary of the earlier conversation]\n{summary['content']}"},
            *messages[last_summary + 1 :],
        ]
