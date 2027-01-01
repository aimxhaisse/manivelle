"""Tests for the arguments used to re-exec manivelle into a sandbox.

These tests construct the argv directly; they do not require running manivelle
or bubblewrap in the test process.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from manivelle.bootstrap import SANDBOXED_ENV, Bootstrap
from manivelle.sandbox import BWRAP, CACHEDIRS, CONFIG, resolver


def test_the_bootstrap_reexecs_the_same_interpreter_on_the_same_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`sys.executable -m manivelle.cli`, not a path.

    That is what makes the bootstrap work for an editable install, a venv, or a
    site-packages install alike: the interpreter already knows where the package
    is, and asking again would only add a way to be wrong.

    The user's own arguments come after it, or the re-exec would start an empty
    REPL and swallow the prompt.
    """
    monkeypatch.setattr(sys, "argv", ["manivelle", "fix the failing test"])
    argv = Bootstrap(tmp_path).argv()
    assert argv[0] == BWRAP
    head = argv.index(sys.executable)
    assert argv[head : head + 3] == [sys.executable, "-m", "manivelle.cli"]
    assert argv[head + 3 :] == ["fix the failing test"]  # argv entries keep their spacing


def test_the_marker_ends_the_recursion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A sandboxed process must not sandbox itself again."""
    monkeypatch.setenv(SANDBOXED_ENV, "1")
    assert Bootstrap(tmp_path).sandboxed
    assert not Bootstrap(tmp_path).available()


def test_the_project_is_writable_and_the_root_is_not_mounted(tmp_path: Path) -> None:
    """The project and persistent scratch space are writable; `/` is never bound.

    Binding `/` read-only would put the whole filesystem back — the thing this
    policy exists to keep out.
    """
    argv = Bootstrap(tmp_path).argv()
    pairs = [argv[i : i + 3] for i in range(len(argv) - 2)]
    assert ["--ro-bind", "/", "/"] not in pairs
    assert ["--bind", str(tmp_path), str(tmp_path)] in pairs
    assert ["--bind", "/tmp", "/tmp"] in pairs
    assert ["--tmpfs", "/tmp"] not in pairs
    assert "--dev" in argv and "--proc" in argv  # and the terminal still works inside


def test_system_paths_are_read_only(tmp_path: Path) -> None:
    """System binaries, libraries, and configuration must not be replaceable.

    On merged-usr systems `/bin`, `/lib`, and `/lib64` are symlinks into `/usr`.
    Binding their contents, rather than creating symlinks in the writable root,
    keeps both the paths and their targets read-only. `/usr` covers `/usr/bin`.
    """
    argv = Bootstrap(tmp_path).argv()
    pairs = [argv[i : i + 3] for i in range(len(argv) - 2)]
    for path in ("/usr", "/bin", "/lib", "/lib64", "/etc"):
        assert ["--ro-bind", path, path] in pairs, path
    for path in ("/bin", "/lib", "/lib64"):
        assert not any(pair[0] == "--symlink" and pair[2] == path for pair in pairs)


def test_tmp_stays_writable_when_an_install_lives_under_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", ["/tmp"])
    argv = Bootstrap(tmp_path).argv()
    pairs = [argv[i : i + 3] for i in range(len(argv) - 2)]
    assert pairs.index(["--bind", "/tmp", "/tmp"]) > pairs.index(["--ro-bind", "/tmp", "/tmp"])


def test_the_venv_is_locked_inside_the_writable_project(tmp_path: Path) -> None:
    """The venv is third-party code living in the writable project.

    Without this a model-written command could rewrite an installed package, and
    the change would outlive the run. Bound read-only after the project, since
    the last bind wins.
    """
    (tmp_path / ".venv").mkdir()
    argv = Bootstrap(tmp_path).argv()
    venv = str(tmp_path / ".venv")
    pairs = [argv[i : i + 3] for i in range(len(argv) - 2)]
    assert ["--ro-bind", venv, venv] in pairs
    assert pairs.index(["--ro-bind", venv, venv]) > pairs.index(["--bind", str(tmp_path), str(tmp_path)])


def test_the_api_key_is_not_scrubbed_from_the_process(tmp_path: Path) -> None:
    """The harness needs the key to reach the model; only `bash` gets it taken away.

    Scrubbing it here would break the product, and the mistake is invisible
    until a run fails with "no API key" — so it is pinned.
    """
    assert SANDBOXED_ENV in Bootstrap(tmp_path).argv()  # the marker is set ...
    assert not any("MANIVELLE_API_KEY" in part for part in Bootstrap(tmp_path).argv())


def test_the_only_part_of_home_mounted_is_the_config(tmp_path: Path) -> None:
    """The harness reads its own config; nothing else under $HOME is mounted.

    One named file rather than a directory of secrets, and the whole reason any
    of `$HOME` appears in the argv.
    """
    argv = Bootstrap(tmp_path).argv()
    config = str(Path.home() / CONFIG)
    if Path(config).is_file():
        assert ["--ro-bind-try", config, config] in [argv[i : i + 3] for i in range(len(argv) - 2)]
    assert ".ssh" not in " ".join(argv)


def test_a_machine_without_bwrap_runs_unsandboxed_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hard failure would be worse than the downgrade; a silent one would be worse still."""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv(SANDBOXED_ENV, raising=False)
    bootstrap = Bootstrap(tmp_path)
    assert not bootstrap.available()
    assert bootstrap.downgrade_reason() == "no bubblewrap on PATH"


def test_being_off_linux_is_not_a_downgrade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing was promised off Linux, so there is nothing to warn about.

    `--sandbox` defaults to on, which on macOS would otherwise print a warning
    on every run for someone who never asked for a sandbox.
    """
    monkeypatch.setattr(sys, "platform", "darwin")
    bootstrap = Bootstrap(tmp_path)
    assert not bootstrap.available()
    assert bootstrap.downgrade_reason() == ""


def test_no_downgrade_warning_when_sandboxing_was_not_asked_for(tmp_path: Path) -> None:
    assert Bootstrap(tmp_path, enabled=False).downgrade_reason() == ""


def test_the_network_is_open_to_the_harness_and_its_commands(tmp_path: Path) -> None:
    """The shared sandbox does not cut off the harness or its commands.

    The harness needs it to reach the model, and the commands need it for `git`,
    `pip`, and the checks the model runs on its own work.
    """
    argv = Bootstrap(tmp_path).argv()
    assert "--unshare-net" not in argv


def test_the_caches_are_writable_for_the_process_too(tmp_path: Path) -> None:
    """`uv` refuses to run at all with a read-only cache, and the harness shells out to it."""
    argv = Bootstrap(Path.cwd()).argv()
    for name in CACHEDIRS:
        assert str(Path.home() / name) in argv


def test_cache_tmpfs_does_not_hide_an_install_below_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pipx installs live below ~/.local/share, which is also a tmpfs cache.

    The cache mount must be earlier in the argv: a later tmpfs would hide the
    interpreter (and its venv) before bwrap gets a chance to execute it.
    """
    home = tmp_path / "home"
    venv = home / ".local" / "share" / "pipx" / "venvs" / "manivelle"
    (venv / "bin").mkdir(parents=True)
    site_packages = venv / "lib" / "python3.12" / "site-packages"
    site_packages.mkdir(parents=True)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(sys, "executable", str(venv / "bin" / "python"))
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(sys, "path", [str(site_packages)])

    argv = Bootstrap(project).argv()

    def mount_index(mount: list[str]) -> int:
        return next(
            i for i in range(len(argv) - len(mount) + 1) if argv[i : i + len(mount)] == mount
        )

    cache = ["--tmpfs", str(home / ".local" / "share")]
    executable_dir = ["--ro-bind", str(venv / "bin"), str(venv / "bin")]
    assert mount_index(cache) < mount_index(executable_dir)


def test_the_install_is_mounted_wherever_it_lives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sandbox must be able to run the code, whatever layout it is in.

    Deriving the directories from `sys.path` is what makes a distro package,
    `pip --user`, a venv, an editable install, or a `PYTHONPATH` all work; a list
    of known layouts would miss the next one, and the miss is a
    `ModuleNotFoundError` at startup. `sys.executable` joins it because the
    interpreter binary is not on `sys.path`.
    """
    monkeypatch.setattr(sys, "path", [str(tmp_path), "/nonexistent-dir", ""])
    dirs = Bootstrap(tmp_path).code_dirs()
    assert tmp_path in dirs  # the existing entry
    assert Path("/nonexistent-dir") not in dirs  # ... and not the ones bwrap would fail on
    assert all(d.is_absolute() for d in dirs)  # bwrap takes paths, not cwd-relative ones
    assert Path(sys.executable).parent.resolve() in dirs
    assert Path(sys.prefix).resolve() in dirs


def test_an_external_uv_venv_is_mounted_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A UV venv outside the project must survive the re-exec from another cwd.

    Mounting only `site-packages` is not enough: the interpreter also needs its
    `bin` directory and the venv root's `pyvenv.cfg` to start with the same
    environment it had before the sandbox.
    """
    project = tmp_path / "project"
    project.mkdir()
    venv = tmp_path / "uv-venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    site_packages = venv / "lib" / "python3.12" / "site-packages"
    site_packages.mkdir(parents=True)
    monkeypatch.setattr(sys, "executable", str(venv / "bin" / "python"))
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(sys, "path", [str(site_packages)])

    argv = Bootstrap(project).argv()
    pairs = [argv[i : i + 3] for i in range(len(argv) - 2)]
    assert ["--ro-bind", str(venv), str(venv)] in pairs
    assert ["--ro-bind", str(venv / "bin"), str(venv / "bin")] in pairs


def test_the_resolver_is_mounted_so_hostnames_work(tmp_path: Path) -> None:
    """Resolver files remain explicit read-only overlays after the project bind.

    The failure without them would be "Temporary failure in name resolution" on
    the first request, which reads like a network problem rather than a missing
    file. `SYSTEM` now also mounts the rest of `/etc` read-only. A symlinked
    resolver file is mounted at its target, not over the symlink destination.
    """
    argv = Bootstrap(tmp_path).argv()
    pairs = [argv[i : i + 3] for i in range(len(argv) - 2)]
    for name in ("/etc/resolv.conf", "/etc/hosts"):
        path = Path(name)
        if path.exists():
            target = path.resolve()
            destination = target if path.is_symlink() else path
            assert ["--ro-bind-try", str(target), str(destination)] in pairs, name


def test_a_symlinked_resolver_file_is_mounted_at_its_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "resolved.conf"
    target.write_text("nameserver 192.0.2.1\n")
    link = tmp_path / "resolv.conf"
    link.symlink_to(target)
    monkeypatch.setattr("manivelle.sandbox.RESOLVER", (str(link),))

    assert resolver() == ["--ro-bind-try", str(target), str(target)]
