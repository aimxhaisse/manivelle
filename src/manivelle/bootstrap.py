"""The bootstrap that puts the whole process in a sandbox before it does any work.

Sandboxing the `bash` tool isolated the commands the model writes and left the
harness — the process running our code, reading our config, holding the API key
— outside with the whole machine. This module fixes the level: `main` re-execs
itself under `bwrap` as its first act, so the agent loop, the provider's HTTP
calls, the tools, and the shell commands are all inside one mount view.

The view is an allowlist, not a read-only copy of the machine: the interpreter
and toolchain, the project, persistent `/tmp`, and the one config file. System
binaries, libraries, and `/etc` are mounted read-only. `$HOME` is not mounted, so
a secret nobody thought to hide is not merely unreadable — it does not exist.

The re-exec is what makes this work without knowing where the code lives. It
runs `sys.executable -m manivelle.cli`, so an editable install, a venv, or a
site-packages install all resolve exactly as they did before — the interpreter
already knows, and asking it again would only add a way to be wrong.

One marker (`SANDBOXED_ENV`) ends the recursion: the second run sees it and
carries on. Nothing is sandboxed twice.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from .sandbox import BWRAP, CACHEDIRS, CONFIG, SANDBOXED_ENV, SYSTEM, resolver


@dataclass(slots=True)
class Bootstrap:
    """How this run got sandboxed, and how to do it again.

    `writable` is the project, where sessions live; `/tmp` is also a persistent
    writable scratch bind. `network` is deliberately not a field: the harness
    has to reach the LLM, so the outer sandbox always shares the host network.
    Bash commands inherit this same view rather than nesting another sandbox.
    """

    cwd: Path
    enabled: bool = True

    @property
    def sandboxed(self) -> bool:
        """Are we already inside the sandbox? Then the bootstrap is finished."""
        return os.environ.get(SANDBOXED_ENV) == "1"

    def available(self) -> bool:
        """Can this machine sandbox us at all: Linux with bubblewrap, and not already inside."""
        return (
            self.enabled
            and not self.sandboxed
            and sys.platform.startswith("linux")
            and shutil.which(BWRAP) is not None
        )

    def code_dirs(self) -> list[Path]:
        """The directories the sandbox must mount to run this install, read-only.

        `sys.path` rather than a list of known install layouts: it is the
        interpreter's own answer to "where is my code", so a distro package,
        `pip --user`, a venv, an editable install, or a `PYTHONPATH` all land
        here without being named. A list of layouts would miss the next one, and
        the miss is a `ModuleNotFoundError` at startup.

        `sys.executable`'s directory joins it, because the binary is not on
        `sys.path` — a venv installed outside the project would otherwise be
        unable to exec its own interpreter. `sys.prefix` mounts the venv root as
        well, including `pyvenv.cfg`, which Python needs to recognize the venv;
        `base_prefix` covers the interpreter proper, which `/usr` usually already
        has.

        Existing directories only — bwrap fails outright on a source path that
        is not there.
        """
        executable = Path(sys.executable)
        entries = [executable.parent, sys.prefix, sys.base_prefix, *sys.path]
        return list(dict.fromkeys(Path(entry).resolve() for entry in entries if entry and Path(entry).is_dir()))

    def argv(self) -> list[str]:
        """The `bwrap` invocation that re-runs this process, marker included.

        An allowlist, not a read-only copy of the machine: the interpreter, the
        code it runs, the project, and the one config file exist. System binaries,
        libraries, and `/etc` are read-only. `$HOME` is not mounted, so a secret
        that was never listed is not merely unreadable — it is not there. A
        deny-list of `.ssh` and friends would fail by omission, and the omissions
        are silent.

        `-m manivelle.cli` rather than a path: the interpreter resolves the
        package the same way it already did, so the install layout stays the
        caller's problem and not ours.
        """
        argv = [BWRAP, *SYSTEM]  # the interpreter and toolchain; the same allowlist a command gets
        # Cache tmpfs mounts must come first. pipx and uv tool installs live
        # below ~/.local/share; mounting that directory afterwards would hide
        # sys.executable and make bwrap fail before it can re-exec Python.
        for name in CACHEDIRS:  # `uv` will not run against a read-only cache
            argv += ["--tmpfs", str(Path.home() / name)]
        for directory in self.code_dirs():  # where this install lives, read-only
            argv += ["--ro-bind", str(directory), str(directory)]
        argv += [
            # After code mounts, so an install under /tmp cannot make scratch
            # read-only; before the project bind, so a project under /tmp wins.
            "--bind", "/tmp", "/tmp",  # persistent scratch space across commands and runs
            "--bind", str(self.cwd), str(self.cwd),  # the project, writable: sessions live here
            "--dev", "/dev",
            "--proc", "/proc",
            "--die-with-parent",  # an orphaned harness must not outlive its terminal
        ]
        # After the project bind, so it wins: a `.venv` inside the writable
        # project would otherwise be a supply chain a command could reach into.
        venv = self.cwd / ".venv"
        if venv.is_dir():
            argv += ["--ro-bind", str(venv), str(venv)]
        argv += resolver()  # keep the resolver's explicit overlays after the project bind
        config = Path.home() / CONFIG
        if config.is_file():  # the harness's own config, and nothing else under $HOME
            argv += ["--ro-bind-try", str(config), str(config)]
        argv += ["--setenv", SANDBOXED_ENV, "1"]
        # The user's own arguments, or the re-exec would start an empty REPL and
        # quietly swallow the prompt. `sys.argv[1:]`, not `[0]`: `[0]` is the
        # interpreter, which `-m` supplies itself.
        return [*argv, sys.executable, "-m", "manivelle.cli", *sys.argv[1:]]

    def reexec(self) -> None:
        """Run ourselves under bwrap, replacing this process. Returns only if that fails.

        A sandbox that cannot start is not a reason to refuse to work: the
        harness carries on unsandboxed and `main` says so. Exiting would be
        worse than the downgrade, and pretending the isolation happened would
        be worse than either.
        """
        if not self.available():
            return
        os.execvp(BWRAP, self.argv())

    def downgrade_reason(self) -> str:
        """Why we are running unsandboxed on a machine that could have, or "".

        Only a machine that *could* sandbox us but cannot right now is a
        downgrade worth saying out loud — a silent one turns a security control
        into something that is on when it works and off when it does not. Being
        off Linux is not that: nothing was promised there, and printing a
        warning on every macOS run would be noise for someone who never asked.
        """
        if not self.enabled or self.sandboxed or not sys.platform.startswith("linux"):
            return ""
        if shutil.which(BWRAP) is None:
            return "no bubblewrap on PATH"
        return ""
