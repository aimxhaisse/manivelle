"""The bubblewrap policy and what it actually does to a command.

Two halves: `Sandbox.argv`, which is pure and needs no kernel, and a live check
that the view is what the policy claims — skipped where bubblewrap or an
unprivileged user namespace is unavailable, since the harness has to work there
too.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from manivelle.sandbox import BWRAP, CACHEDIRS, HIDDEN_ENV, Sandbox
from manivelle.tools import Bash, BashArgs, ToolContext


def test_a_sandboxed_command_gets_the_allowlist_and_a_writable_project(tmp_path: Path) -> None:
    argv = Sandbox(tmp_path, writable=tmp_path).argv("ls")
    assert argv[0] == BWRAP
    assert argv[argv.index("--bind") : argv.index("--bind") + 3] == ["--bind", str(tmp_path), str(tmp_path)]
    assert argv[-3:] == ["/bin/sh", "-c", "ls"]  # the command is the shell's, as always


def test_the_network_is_never_cut_off(tmp_path: Path) -> None:
    """The sandbox is a filesystem control, not a network one.

    Closing it would break `git`, `pip`, and anything the model runs to check its
    work, and the harness needs it regardless.
    """
    assert "--unshare-net" not in Sandbox(tmp_path, writable=tmp_path).argv("true")


def test_a_command_gets_the_allowlist_and_never_the_whole_root(tmp_path: Path) -> None:
    """The command inherits the harness's view, and may not exceed it.

    Re-binding `/` here would re-expose everything the outer sandbox hid — and
    would not even mount, since the merged-usr symlinks are missing from this
    root. The allowlist is the whole of what a command gets.
    """
    argv = Sandbox(tmp_path, writable=tmp_path).argv("true")
    assert ["--ro-bind", "/", "/"] not in [argv[i : i + 3] for i in range(len(argv) - 2)]
    assert "/usr" in argv  # ... but the toolchain is there
    assert str(Path.home() / ".ssh") not in argv  # and no part of the user's home is named


def test_the_api_key_does_not_travel_into_the_sandbox(tmp_path: Path) -> None:
    """The key is the harness's; a command the model wrote has no business carrying it out."""
    argv = Sandbox(tmp_path, writable=tmp_path).argv("true")
    scrubbed = {argv[i + 1] for i, flag in enumerate(argv[:-1]) if flag == "--unsetenv"}
    assert scrubbed == set(HIDDEN_ENV)


def test_without_a_sandbox_the_command_is_just_the_shell(tmp_path: Path) -> None:
    assert Sandbox(tmp_path).argv("echo hi") == ["/bin/sh", "-c", "echo hi"]


def test_an_unavailable_bwrap_leaves_the_command_unsandboxed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No bubblewrap on the machine: the agent still works, it just is not isolated."""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    sandbox = Sandbox(tmp_path, writable=tmp_path)
    assert not sandbox.enabled
    assert sandbox.argv("ls") == ["/bin/sh", "-c", "ls"]


def bash(command: str, ctx: ToolContext, timeout: int = 20) -> str:
    return asyncio.run(Bash().run(BashArgs(command=command, timeout=timeout), ctx))


needs_bwrap = pytest.mark.skipif(shutil.which(BWRAP) is None, reason="bubblewrap is not installed")


@needs_bwrap
def test_a_sandboxed_command_writes_only_inside_the_project() -> None:
    """The claim the policy makes, checked against the kernel rather than asserted.

    A real directory rather than pytest's `tmp_path`, which lives under `/tmp` —
    the one place the sandbox mounts its own tmpfs.
    """
    workspace = Path(subprocess.run(["mktemp", "-d", "-p", str(Path.home())], capture_output=True, text=True).stdout.strip())
    try:
        (workspace / "note.txt").write_text("before\n")
        ctx = ToolContext(workspace, Sandbox(workspace, writable=workspace))
        assert bash("echo after > note.txt && cat note.txt", ctx).strip() == "after"
        assert (workspace / "note.txt").read_text() == "after\n"
        # The user's home is not mounted, so the secrets in it are not merely
        # unreadable — they are not there. `~` holds only the cache tmpfs we add.
        listing = bash("ls -A ~", ctx)
        assert ".ssh" not in listing and ".npmrc" not in listing, listing
        assert "No such file or directory" in bash("cat ~/.npmrc", ctx)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


@needs_bwrap
def test_a_sandboxed_command_reaches_the_network() -> None:
    workspace = Path(subprocess.run(["mktemp", "-d", "-p", str(Path.home())], capture_output=True, text=True).stdout.strip())
    try:
        ctx = ToolContext(workspace, Sandbox(workspace, writable=workspace))
        assert "111" in bash("python3 -c \"import socket;s=socket.socket();s.settimeout(2);print(s.connect_ex(('127.0.0.1',80)))\"", ctx)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


@needs_bwrap
def test_the_cache_directories_are_writable_so_the_tools_run(tmp_path: Path) -> None:
    """A read-only `~/.cache` makes uv and pip fail outright, so they are tmpfs."""
    ctx = ToolContext(tmp_path, Sandbox(tmp_path, writable=tmp_path))
    for name in CACHEDIRS:
        assert "writable" in bash(f"touch {Path.home() / name / 'probe'} && echo writable", ctx)


@needs_bwrap
def test_a_timed_out_sandboxed_command_is_killed() -> None:
    """The timeout teardown still works through bwrap: the group leader is the process we spawned."""
    workspace = Path(subprocess.run(["mktemp", "-d"], capture_output=True, text=True).stdout.strip())
    try:
        ctx = ToolContext(workspace, Sandbox(workspace, writable=workspace))
        assert "timed out after 1s" in bash("sleep 30", ctx, timeout=1)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


@needs_bwrap
def test_a_command_with_the_network_can_still_resolve_names(tmp_path: Path) -> None:
    """`curl` and `git` need names as well as addresses."""
    ctx = ToolContext(tmp_path, Sandbox(tmp_path, writable=tmp_path))
    assert "localhost" in bash("getent hosts localhost", ctx)  # resolved, by either family
