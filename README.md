# manivelle

A minimal, extensible coding agent in Python.

```
          ▗      ▜▜
▛▚▀▖▝▀▖▛▀▖▄▌ ▌▞▀▖▐▐ ▞▀▖
▌▐ ▌▞▀▌▌ ▌▐▐▐ ▛▀ ▐▐ ▛▀
▘▝ ▘▝▀▘▘ ▘▀▘▘ ▝▀▘ ▘▘▝▀▘
```

## Retries

Transient provider failures and empty model responses are retried automatically.
The default policy allows three retries per model request, with 2, 4, and 8 second
delays capped at 60 seconds. HTTP rate limits/server failures and transport errors
are retried; authentication, validation, quota, and other permanent errors are not.
Retry notices are shown in all frontends, and cancelled backoff sleeps remain
cancellable.

Configure retries in `config.example.toml`'s `[retry]` table, or with:

- `--retry` / `--no-retry`
- `--max-retries`
- `--retry-base-delay` / `--retry-max-delay` (seconds)
- `MANIVELLE_RETRY`, `MANIVELLE_MAX_RETRIES`,
  `MANIVELLE_RETRY_BASE_DELAY`, and `MANIVELLE_RETRY_MAX_DELAY`

CLI flags take precedence over environment variables, then the config file.

## Sandbox

On Linux with `bwrap`, manivelle re-execs itself into one allowlisted filesystem at
startup. Bash commands inherit that view directly; they do not create a nested
sandbox for each command. The active Python installation or virtual environment
(including a UV `.venv`) is mounted read-only so manivelle can re-exec from any
working directory. The project is writable, `/tmp` is a persistent bind so files
survive between commands and runs, and `$HOME` is not mounted as a whole. API keys
are removed from Bash subprocess environments. The network remains available. Use
`--no-sandbox` to disable the startup sandbox.
