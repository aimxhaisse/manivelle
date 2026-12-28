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

Releases use `just release vX.Y.Z` to update the project version, run checks,
commit, tag, and push locally; GitHub Actions then publishes via PyPI OIDC
(see `.github/workflows/publish.yml`).

Run `manivelle --help` for options, `just check` to lint and test, or `just ci-lint` to check workflows.
