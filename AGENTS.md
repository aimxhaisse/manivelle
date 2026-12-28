# manivelle agent guide

Manivelle is a minimal, extensible terminal coding agent written in Python 3.12+.
It connects an OpenAI-compatible streaming provider to typed tools, persistent
sessions, plugins, and three frontends: one-shot print mode, a line REPL, and a
full-screen Textual UI. This file is loaded into the system prompt when manivelle
runs from this repository.

## Request flow

1. `cli.main` parses arguments and resolves sessions, configuration, and the
   provider. Before doing other work, `Bootstrap` tries to re-exec the process
   under bubblewrap.
2. `make_agent` builds an `Agent`, resolves the selected session, and loads
   explicitly requested and discovered plugins.
3. The frontend chooses one-shot mode, the full-screen REPL when stdout is a
   TTY, or the line REPL otherwise.
4. `Agent.chat` appends the user message, optionally compacts history, sends the
   system prompt plus session messages to the provider, and streams `Delta`s.
5. The agent reassembles streamed tool-call fragments by index, runs complete
   calls through registered tools, records results, and emits UI events until
   the turn finishes.

## Module map

| Module | Responsibility |
| --- | --- |
| `src/manivelle/cli.py` | Argument parsing, configuration, provider/agent assembly, session selection, and plain frontends. |
| `src/manivelle/agent.py` | Agent loop, system prompt, tool registry and hooks, token accounting, retries, and context compaction. |
| `src/manivelle/provider.py` | `Provider` protocol and the OpenAI-compatible HTTP/SSE implementation. |
| `src/manivelle/retry.py` | Bounded retry policy and exponential backoff. |
| `src/manivelle/types.py` | Shared tool-call, delta, usage, intent, and agent-event dataclasses. |
| `src/manivelle/tools.py` | Pydantic-backed tool API, `ToolContext`, built-in `Bash`/`Read`/`Write`/`Edit`, and output limits. |
| `src/manivelle/session.py` | Session documents, legacy log loading, message views, prompt history, and safe compaction cuts. |
| `src/manivelle/display.py` | Display formatting shared by plain modes and the TUI; must not import Textual. |
| `src/manivelle/tui.py` | Textual widgets, event-to-block rendering, workers, transcript replay, prompt history, and session picker. |
| `src/manivelle/motd.py` | Animated startup logo rendered as a transcript block. |
| `src/manivelle/plugins.py` | Plugin loading and discovery, including async setup functions. |
| `src/manivelle/bootstrap.py` | Whole-process bubblewrap re-exec and its mount allowlist. |
| `src/manivelle/sandbox.py` | Shared bubblewrap constants and the outer sandbox description. |
| `src/manivelle/__init__.py` | Public package exports. |

## Core boundaries and invariants

### Agent and provider

- `Provider.stream(messages, tools)` is an async iterator of `Delta` objects.
  Keep provider parsing separate from the agent loop and frontend rendering.
  Transient provider failures and empty answers use the bounded retry policy;
  permanent errors still become `Error` events.
- `Agent` owns the session, tools, statistics, sandbox context, and system
  prompt. The system prompt combines `DEFAULT_SYSTEM`, the sandbox note, and any
  `AGENT.md` and `AGENTS.md` in the working directory.
- Tool-call fragments are keyed by their streamed `index`; do not treat each
  fragment as a complete call.
- Tool results return to the model as session messages. Provider errors and tool
  failures should become events/messages rather than crash the frontend.
- Context compaction summarizes old history into a session entry and retains the
  newest messages. Compacted history must remain provider-compatible: no orphaned
  tool results or unanswered tool calls.

### Tools and sessions

- Tools subclass `Tool[ArgsModel]` with a Pydantic argument model. Schemas are
  generated from that model, and arguments are validated before `run()`.
- `ToolContext` supplies the working directory, outer sandbox description, and path
  resolution. Relative paths resolve against the agent's working directory.
- Built-in tool output is capped before it returns to the model.
- `Intent` is display metadata derived from tool arguments. Transcript-only
  fields such as `reasoning` and the filled-in intent value must not be sent back
  to the provider; use `Session.messages()` and `provider_message()` for the
  model-facing view.
- Sessions live under `.manivelle/sessions/` in the working directory. The JSON
  document is the source of truth for conversation history, statistics, and
  prompt recall. Saves must remain atomic (temporary file followed by
  `os.replace`), and interrupted turns must repair dangling tool calls.
- Older `.jsonl` logs remain readable and are upgraded on the next save.

### User interfaces

- `display.py` owns shared formatting so print mode, line mode, and the TUI do
  not duplicate stats, tool-call summaries, result previews, or command help.
- Keep Textual imports out of `cli.py`, `display.py`, and other plain-mode code.
  `tui.py` is imported only when the full-screen UI is needed.
- The TUI renders `Agent.chat` events into transcript blocks and runs turns as
  workers. Restored sessions rebuild the transcript from the session log.
- The MOTD is display-only: it is not conversation history and is never sent to
  the model or stored in a session.

### Plugins and configuration

- A plugin module exposes `setup(agent)` (sync or async) or a `plugin` attribute
  containing a `Tool` instance. `setup_plugin`/`discover_async` support async
  setup; the synchronous loaders reject coroutine setup functions.
- Discovery order is explicit `-e/--extension` paths, project
  `.manivelle/plugins/*.py`, global `~/.manivelle/plugins/*.py`, then installed
  `manivelle.plugins` entry points.
- Configuration precedence is CLI flags, environment variables, config file,
  then defaults. See `config.example.toml` for supported settings.
- New public APIs should be exported deliberately through
  `src/manivelle/__init__.py`.

## Sandbox policy

Sandboxing is an allowlist security boundary, not a best-effort cleanup step.

- On Linux with `bwrap`, the bootstrap re-execs the whole harness into an
  allowlisted filesystem once at startup. Commands from the `Bash` tool inherit
  that view directly; they do not receive a nested sandbox per invocation.
- The project and `/tmp` are writable; `/tmp` is a persistent bind so files
  survive between commands and runs. Other mounted paths are read-only, apart
  from writable/disposable cache paths. `$HOME` is not mounted as a whole.
- The network remains available. Do not disable it as part of sandboxing.
- API keys belong to the harness and are removed from model-written shell
  command environments without starting another sandbox.
- Without Linux/bubblewrap, or with `--no-sandbox`, the program runs unsandboxed
  and reports that state where appropriate.
- Preserve the mount ordering and resolver/config exceptions when changing
  sandbox arguments; their ordering is intentional.

## Development and verification

- Make small, surgical changes and keep behavior covered by focused tests.
  Tests live beside their subject in `tests/test_<module>.py`.
- Use fake providers for agent/provider tests; tests should not require network
  access. Async pytest tests run automatically with the configured asyncio mode.
- Run the complete check with:

  ```bash
  just check
  ```

  Equivalent direct commands:

  ```bash
  uv run --extra dev ruff check src tests examples
  uv run --extra dev pytest
  ```

- When testing from inside manivelle's own bubblewrap process,
  `MANIVELLE_SANDBOXED=1` makes bootstrap tests behave as though already
  sandboxed. Unset that marker for the full suite, for example:

  ```bash
  env -u MANIVELLE_SANDBOXED uv run --extra dev pytest
  ```

- Update `README.md` when user-facing behavior or configuration changes.
