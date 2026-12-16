"""The built-in tools: what bash does when it times out, and what edit does to
a file it cannot decode."""

from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path

import pytest

from manivelle.tools import Bash, BashArgs, Edit, EditArgs, Read, ReadArgs, ToolContext


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_a_timed_out_command_takes_its_children_with_it(tmp_path: Path) -> None:
    """Killing the shell alone would leave a backgrounded child running forever."""
    marker = "manivelle-orphan-probe"

    async def run() -> str:
        # The shell prints its own pid's children, so the test checks that exact pid.
        command = f"sleep 30 & echo $! > {tmp_path}/child.pid; echo started"
        return await Bash().run(BashArgs(command=command, timeout=1), ToolContext(tmp_path))

    assert "timed out" in asyncio.run(run())
    child = int((tmp_path / "child.pid").read_text().strip())
    for _ in range(50):  # give the kernel a moment to reap it
        if not _alive(child):
            return
        import time

        time.sleep(0.1)
    subprocess.run(["kill", "-9", str(child)], capture_output=True)
    pytest.fail(f"the backgrounded child {child} outlived its timed-out command")


def test_a_normal_command_still_reports_its_output(tmp_path: Path) -> None:
    async def run() -> str:
        return await Bash().run(BashArgs(command="echo hi", timeout=5), ToolContext(tmp_path))

    assert asyncio.run(run()).strip() == "hi"


def test_edit_refuses_a_file_that_is_not_text(tmp_path: Path) -> None:
    """Decoding with errors='replace' would rewrite every bad byte as U+FFFD."""
    target = tmp_path / "blob.bin"
    original = b"\xff\xfe\x00abc"
    target.write_bytes(original)

    async def run() -> str:
        return await Edit().run(EditArgs(path="blob.bin", old_text="abc", new_text="ABC"), ToolContext(tmp_path))

    assert "not UTF-8" in asyncio.run(run())
    assert target.read_bytes() == original  # untouched, not mangled


def test_edit_still_edits_utf8(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("café ☕\n", encoding="utf-8")

    async def run() -> str:
        return await Edit().run(EditArgs(path="note.txt", old_text="café", new_text="tea"), ToolContext(tmp_path))

    assert asyncio.run(run())
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "tea ☕\n"


def test_edit_still_requires_a_unique_span(tmp_path: Path) -> None:
    (tmp_path / "dup.txt").write_text("aa\naa\n", encoding="utf-8")

    async def run() -> str:
        return await Edit().run(EditArgs(path="dup.txt", old_text="aa", new_text="bb"), ToolContext(tmp_path))

    assert "appears 2 times" in asyncio.run(run())


def test_read_numbers_its_lines(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")

    async def run() -> str:
        return await Read().run(ReadArgs(path="f.txt"), ToolContext(tmp_path))

    output = asyncio.run(run())
    assert "1 | one" in output and "3 | three" in output