"""Sessions: conversation history persisted as JSONL, like pi.

Each entry has an id and a parent id, forming a tree. The context for the
next model request is the chain from the newest entry back to the root.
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
    parent: str | None
    message: dict[str, Any]


@dataclass(slots=True)
class Session:
    """An append-only JSONL log of message entries."""

    path: Path
    entries: list[Entry] = field(default_factory=list)
    _ids: set[str] = field(default_factory=set, repr=False)

    # -- construction -------------------------------------------------------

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
                entry = Entry(id=data["id"], parent=data.get("parent"), message=data["message"])
                session.entries.append(entry)
                session._ids.add(entry.id)
        return session

    # -- writes ---------------------------------------------------------------

    def append(self, message: dict[str, Any]) -> Entry:
        parent = self.entries[-1].id if self.entries else None
        entry = Entry(id=new_id(), parent=parent, message=message)
        self.entries.append(entry)
        self._ids.add(entry.id)
        with self.path.open("a") as fh:
            fh.write(json.dumps({"id": entry.id, "parent": entry.parent, "message": message}) + "\n")
        return entry

    # -- reads ----------------------------------------------------------------

    def chain(self) -> list[Entry]:
        """Entries from the active branch (newest first, then reversed)."""
        by_id = {e.id: e for e in self.entries}
        chain: list[Entry] = []
        current = self.entries[-1] if self.entries else None
        while current is not None:
            chain.append(current)
            current = by_id.get(current.parent) if current.parent else None
        chain.reverse()
        return chain

    def messages(self) -> list[dict[str, Any]]:
        """Model-compatible messages for the active branch.

        A `summary` entry (inserted by compaction) replaces everything older
        than it: the context becomes [summary, ...messages after it].
        """
        messages = [entry.message for entry in self.chain()]
        last_summary = max((i for i, m in enumerate(messages) if m.get("role") == "summary"), default=-1)
        if last_summary == -1:
            return messages
        summary = messages[last_summary]
        return [
            {"role": "user", "content": f"[Summary of the earlier conversation]\n{summary['content']}"},
            *messages[last_summary + 1 :],
        ]