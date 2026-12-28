# manivelle

A minimal, extensible coding agent for OpenAI-compatible APIs. Requires Python 3.12+.

```
          ▗      ▜▜
▛▚▀▖▝▀▖▛▀▖▄▌ ▌▞▀▖▐▐ ▞▀▖
▌▐ ▌▞▀▌▌ ▌▐▐▐ ▛▀ ▐▐ ▛▀
▘▝ ▘▝▀▘▘ ▘▀▘▘ ▝▀▘ ▘▘▝▀▘
```

## Quick start

```bash
uv sync
uv run manivelle "Your request"
uv run manivelle
```

Configure your provider in `~/.config/manivelle/config.toml` (see `config.example.toml`).

Run `manivelle --help` for options or `just check` to lint and test.
