# manivelle

A minimal, extensible coding agent for OpenAI-compatible APIs. Requires Python 3.12+.

```
          ▗      ▜▜
▛▚▀▖▝▀▖▛▀▖▄▌ ▌▞▀▖▐▐ ▞▀▖
▌▐ ▌▞▀▌▌ ▌▐▐▐ ▛▀ ▐▐ ▛▀
▘▝ ▘▝▀▘▘ ▘▀▘▘ ▝▀▘ ▘▘▝▀▘
```

## Quick start

Install with [pipx](https://pipx.pypa.io/):

```bash
pipx install manivelle
```

Configure your provider in `~/.config/manivelle/config.toml` (see `config.example.toml`).

Run `manivelle --help` for options.

## Sandbox

On Linux with bubblewrap, manivelle runs in one read-only system mount view:
`/bin`, `/usr/bin`, `/lib`, `/lib64`, and `/etc` are available read-only. The
project and `/tmp` are writable, `/tmp` persists between commands, and the
network remains available. Other unmounted paths, including most of `$HOME`, are
absent rather than writable.
