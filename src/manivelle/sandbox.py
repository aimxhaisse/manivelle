"""The sandbox `bash` commands run in: bubblewrap, and the mount policy for it.

A coding agent's shell tool is the one place where the model's words turn into
something that can delete a file outside the project. This module is the answer
to that, kept to the part that is ours: which mounts a command gets. The
subprocess, the timeout, and the teardown stay in `tools.Bash`; nothing here
spawns anything, so the policy is testable without a kernel.

The view is an allowlist: the interpreter and toolchain, the code this install
is made of, the project (writable), and the resolver's files. `$HOME` is not
mounted, so a secret nobody thought to hide is absent rather than merely
unreadable — a deny-list fails by omission, and the omissions are silent.

The network is available to the harness and to its commands alike. The
filesystem is what the sandbox is for; closing the network off would break
`git`, `pip`, and anything the model runs to check its work.

Two things under `$HOME` still appear: `CACHEDIRS` as tmpfs, because `uv` and
`pip` refuse to run at all against a read-only cache, and the manivelle config,
because that is where the run's settings live.

Bubblewrap is a Linux-only unprivileged-namespace tool. Off Linux, or without
`bwrap` on `PATH`, `Sandbox.enabled` is False and the command runs as before —
the harness works everywhere, the isolation is a bonus where the OS allows it.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

BWRAP = "bwrap"
SHELL = ("/bin/sh", "-c")  # bwrap 0.13 has no `--sh`; the shell is an argument like any other
# The API key belongs to the harness, not to a command the model wrote: a `curl`
# inside the sandbox has no business carrying it out.
HIDDEN_ENV = ("MANIVELLE_API_KEY", "OPENAI_API_KEY")
# Tool caches that break the tool outright when they cannot be written.
CACHEDIRS = (".cache", ".local/share")
# The filesystem a command gets: the interpreter, the toolchain, and nothing of
# the user's. An allowlist rather than a read-only root, so that a secret nobody
# thought to hide is absent rather than merely unreadable — a deny-list fails by
# omission, and the omissions are silent.
# `/bin`, `/lib`, `/lib64` are symlinks into `usr` on a merged-usr distro; without
# them bwrap cannot exec the command at all, which is the first thing that fails.
SYSTEM = (
    "--ro-bind", "/usr", "/usr",
    "--symlink", "usr/bin", "/bin",
    "--symlink", "usr/lib", "/lib",
    "--symlink", "usr/lib64", "/lib64",
    "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",  # the dynamic linker's index
)
# The resolver's configuration, mounted per file when it exists (see `resolver`).
#
# Without these the harness cannot reach a hostname at all — "Temporary failure
# in name resolution" — because an allowlist root has no `/etc` to read them
# from. `/etc/hosts` matters more than it looks: omit it and a name that is only
# in hosts resolves to whatever DNS says instead, which is a wrong answer rather
# than a failure. `resolv.conf` is often a symlink (systemd-resolved), and bwrap
# binds the contents it points at, so the target need not be in the allowlist.
RESOLVER = ("/etc/resolv.conf", "/etc/nsswitch.conf", "/etc/hosts")


def resolver() -> list[str]:
    """The `bwrap` arguments mounting the resolver, for whichever files exist here."""
    return [part for path in RESOLVER if Path(path).exists() for part in ("--ro-bind-try", path, path)]
# The harness's own config: the one file under $HOME the run needs, and the only
# reason any part of $HOME is mounted at all.
CONFIG = ".config/manivelle/config.toml"


@dataclass(slots=True)
class Sandbox:
    """The mount policy for one run: what a command may write, and whether it may talk.

    `writable` is the directory the command may change — the project, normally —
    and `None` means "no sandbox": the shell runs as it always did. `cwd` is where
    the command starts, which has to be said out loud, since bwrap does not carry
    our working directory across the mount change.
    """

    cwd: Path
    writable: Path | None = None

    @property
    def enabled(self) -> bool:
        """Can a command be put in a sandbox on this machine?

        Three things have to hold: a writable directory was asked for, this is
        Linux, and bubblewrap is installed. The kernel refusing a user namespace
        is the one failure this cannot check from here; `Bash` reports it when
        bwrap itself fails.
        """
        return self.writable is not None and sys.platform.startswith("linux") and shutil.which(BWRAP) is not None

    def argv(self, command: str) -> list[str]:
        """The whole `bwrap` invocation for `command`, ready for `create_subprocess_exec`.

        bwrap propagates the command's exit status, so a caller reading the return
        code still reads the command's own.
        """
        if not self.enabled:
            return [*SHELL, command]
        assert self.writable is not None  # `enabled` just said so
        writable = str(self.writable)
        # This runs *inside* the harness's allowlist (bootstrap.py), which is the
        # view a command should not exceed: the same interpreter and toolchain,
        # the project, nothing else. Re-binding `/` here would re-expose the whole
        # filesystem the outer sandbox just hid, and would not even mount — the
        # merged-usr symlinks it needs do not exist in this root.
        argv = [
            BWRAP,
            *SYSTEM,
            # The tmpfs goes down before the project bind, not after: a project that
            # lives under /tmp (a scratch clone, a CI workspace) would be shadowed
            # by the very mount meant to keep scratch out of the way.
            "--tmpfs", "/tmp",  # scratch space, thrown away when the command exits
            "--bind", writable, writable,  # the project, over whatever was under it
            "--dev", "/dev",
            "--proc", "/proc",
            "--die-with-parent",  # the sandbox dies with the harness, not orphaned
        ]
        for name in CACHEDIRS:  # caches: rewritten during the command, discarded after
            argv += ["--tmpfs", str(Path.home() / name)]
        argv += resolver()  # `curl` and `git` need names too
        argv += [part for name in HIDDEN_ENV for part in ("--unsetenv", name)]
        return [*argv, "--chdir", str(self.cwd), *SHELL, command]

    def note(self) -> str:
        """What the model has to be told about the view, or nothing when there is none.

        The point is to stop it hunting for a file it wrote: `bash` runs against a
        read-only root with the project writable, so a path outside the project
        will fail, and the failure is worth not being mysterious about.
        """
        if not self.enabled:
            return ""
        assert self.writable is not None  # `enabled` just said so
        return (
            f"# Sandbox\n\nShell commands run under bubblewrap: everything outside {self.writable} is "
            f"read-only, /tmp and the tool caches are fresh each time, and writes outside the project "
            f"fail. The network is available."
        )
