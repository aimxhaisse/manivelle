"""Bash inherits the startup sandbox; it does not create a new one per command."""

from __future__ import annotations

import asyncio
import shlex
import uuid
from pathlib import Path

import pytest

from manivelle.sandbox import HIDDEN_ENV, SANDBOXED_ENV, Sandbox
from manivelle.tools import Bash, BashArgs, ToolContext


def test_commands_are_not_wrapped_in_a_nested_sandbox(tmp_path: Path) -> None:
    argv = Sandbox(tmp_path, writable=tmp_path).argv("ls")
    assert argv == ["/bin/sh", "-c", "ls"]


def test_the_outer_sandbox_marker_controls_the_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox = Sandbox(tmp_path, writable=tmp_path)
    monkeypatch.delenv(SANDBOXED_ENV, raising=False)
    assert not sandbox.enabled
    assert sandbox.note() == ""
    monkeypatch.setenv(SANDBOXED_ENV, "1")
    assert sandbox.enabled
    assert "/tmp persists" in sandbox.note()


def bash(command: str, ctx: ToolContext, timeout: int = 20) -> str:
    return asyncio.run(Bash().run(BashArgs(command=command, timeout=timeout), ctx))


def test_tmp_files_survive_between_bash_calls(tmp_path: Path) -> None:
    """A file outside the project must not disappear with a command's namespace."""
    probe = Path("/tmp") / f"manivelle-sandbox-{uuid.uuid4().hex}"
    quoted = shlex.quote(str(probe))
    ctx = ToolContext(tmp_path, Sandbox(tmp_path, writable=tmp_path))
    try:
        assert "writable" in bash(f"printf persisted > {quoted} && echo writable", ctx)
        assert bash(f"cat {quoted}", ctx).strip() == "persisted"
        assert probe.read_text() == "persisted"
    finally:
        probe.unlink(missing_ok=True)


def test_api_keys_are_scrubbed_from_direct_bash_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in HIDDEN_ENV:
        monkeypatch.setenv(name, "secret")
    ctx = ToolContext(tmp_path, Sandbox(tmp_path, writable=tmp_path))
    output = bash('printf "%s|%s" "$MANIVELLE_API_KEY" "$OPENAI_API_KEY"', ctx)
    assert output == "|"
