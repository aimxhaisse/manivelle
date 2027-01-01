"""Shared bubblewrap constants and the description of the outer sandbox.

`Bootstrap` creates one allowlisted mount view when manivelle starts. Shell
commands inherit that view directly; they do not get a fresh bubblewrap
namespace (and therefore a fresh `/tmp`) for every invocation. This module keeps
the mount constants used by the bootstrap and the small `Sandbox` value object
used for the model-facing note and subprocess compatibility.

The view contains the interpreter and toolchain, the code this install is made
of, the project (writable), a persistent `/tmp`, and the system configuration.
The system binaries, libraries, and `/etc` are read-only. `$HOME` is not mounted
as a whole. The network remains available to the harness and its commands. API
keys stay in the harness environment and are removed from the Bash subprocess
environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BWRAP = "bwrap"
SANDBOXED_ENV = "MANIVELLE_SANDBOXED"
SHELL = ("/bin/sh", "-c")  # the shell is an argument like any other
# The API key belongs to the harness, not to a command the model wrote: a `curl`
# inside the sandbox has no business carrying it out.
HIDDEN_ENV = ("MANIVELLE_API_KEY", "OPENAI_API_KEY")
# Tool caches that break the tool outright when they cannot be written.
CACHEDIRS = (".cache", ".local/share")
# The filesystem a command gets: the interpreter, the toolchain, and nothing of
# the user's. An allowlist rather than a read-only root, so that a secret nobody
# thought to hide is absent rather than merely unreadable — a deny-list fails by
# omission, and the omissions are silent.
# Binding `/usr` makes `/usr/bin` and the rest of the toolchain read-only.
# `/bin`, `/lib`, and `/lib64` are symlinks into `usr` on a merged-usr distro.
# Bind their contents instead of creating symlinks in the writable sandbox root:
# otherwise a command could replace one of those symlinks even though its target
# is read-only. The explicit `/etc` bind likewise makes the whole directory
# read-only rather than just the linker cache file below.
SYSTEM = (
    "--ro-bind", "/usr", "/usr",
    "--ro-bind", "/bin", "/bin",
    "--ro-bind", "/lib", "/lib",
    "--ro-bind", "/lib64", "/lib64",
    "--ro-bind", "/etc", "/etc",
    "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",  # the dynamic linker's index
)
# The resolver's configuration is still mounted per file when it exists (see
# `resolver`), after the project bind as before. `/etc/hosts` matters more than
# it looks: omit it and a name that is only in hosts resolves to whatever DNS says
# instead, which is a wrong answer rather than a failure. `resolv.conf` is often
# a symlink (systemd-resolved). Mount its target at the target's own path: after
# the `/etc` bind, bwrap cannot mount over the symlink destination itself.
RESOLVER = ("/etc/resolv.conf", "/etc/nsswitch.conf", "/etc/hosts")


def resolver() -> list[str]:
    """The `bwrap` arguments mounting the resolver, for whichever files exist here."""
    argv: list[str] = []
    for name in RESOLVER:
        path = Path(name)
        if not path.exists():
            continue
        target = path.resolve()
        destination = target if path.is_symlink() else path
        argv += ["--ro-bind-try", str(target), str(destination)]
    return argv
# The harness's own config: the one file under $HOME the run needs, and the only
# reason any part of $HOME is mounted at all.
CONFIG = ".config/manivelle/config.toml"


@dataclass(slots=True)
class Sandbox:
    """Describe the one sandbox inherited by the harness and its commands.

    ``writable`` records the project requested by the agent. ``enabled`` now
    means that the bootstrap actually re-execed into that sandbox; it no longer
    means that each command can be wrapped in another bubblewrap process.
    """

    cwd: Path
    writable: Path | None = None

    @property
    def enabled(self) -> bool:
        """Whether the outer bootstrap sandbox is active."""
        return self.writable is not None and os.environ.get(SANDBOXED_ENV) == "1"

    def argv(self, command: str) -> list[str]:
        """Run the shell directly in the harness's existing mount view.

        Keeping this small compatibility method makes the subprocess call site
        explicit: there is deliberately no per-command ``bwrap`` here.
        """
        return [*SHELL, command]

    def note(self) -> str:
        """Tell the model what the single outer mount view allows."""
        if not self.enabled:
            return ""
        assert self.writable is not None  # `enabled` just said so
        return (
            f"# Sandbox\n\nManivelle and its shell commands share one bubblewrap view created at startup. "
            f"The project {self.writable} and /tmp are writable and /tmp persists between commands; other "
            f"mounted paths are read-only apart from disposable caches. The network is available."
        )
