# manivelle

A minimal, extensible coding agent harness in Python — named after the crank
handle that drives a machine. Python 3.12+, three dependencies (`httpx`,
`pydantic`, `textual`).

## Install

```bash
pip install -e .
export MANIVELLE_API_KEY=sk-...   # not needed for local servers
manivelle                        # interactive REPL
manivelle "fix the failing test"  # one-shot print mode
manivelle -m llama3.1 --base-url http://localhost:11434/v1
```

Works with any OpenAI-compatible endpoint. Config lives in
`~/.config/manivelle/config.toml` (see `config.example.toml`); precedence:
CLI flags > env vars (`MANIVELLE_API_KEY`/`_MODEL`/`_BASE_URL`) > config >
defaults. An `AGENT.md` in the working directory is appended to the system
prompt.

## Sessions

Conversations are stored under `.manivelle/sessions/` **in the directory
manivelle runs from** (`Path.cwd()`), so sessions are per-project: the same
command in another directory sees another set, and `--list`/`--continue`/
`--resume` never reach across projects. Sessions are also what prompt history
is — the TUI's up/down (and the line REPL's) recall what that conversation was
asked, restored sessions included:

```bash
manivelle --list        # stored sessions, newest first
manivelle --continue    # the most recent one
manivelle --resume      # pick one from a menu
```

Context auto-compacts once it reaches `compact_at` of
`context_window`; set `context_window = 0` to disable.

## Sandbox

On Linux with [bubblewrap](https://github.com/containers/bubblewrap) installed,
`manivelle` re-execs itself into a sandbox before it does any work, so the whole
process runs inside it — the agent loop, the tools, and every command the model
asks for. `--no-sandbox` turns it off; without bubblewrap the process simply
runs as before, and says so.

The view is an **allowlist**, not a read-only copy of the machine: the
interpreter and toolchain, the project (writable), and your manivelle config.
`$HOME` is not mounted, so a secret nobody thought to hide is not merely
unreadable — it does not exist. `~/.ssh`, `~/.npmrc`, shell history, and the
rest are absent rather than denied, which is the difference a deny-list cannot
give: a deny-list fails by omission, and the omissions are silent.

Two details worth knowing:

- Your `.venv` is bound read-only, since it lives inside the writable project —
  otherwise a command could rewrite an installed package and outlive the run.
- The bootstrap re-runs `sys.executable -m manivelle.cli`, so an editable
  install, a venv, or a site-packages install all work the same way.

**The network is available**, to the process and to the commands it runs. The
sandbox is a filesystem control; cutting the network off would break `git`,
`pip`, and anything the model runs to check its work.

`Read`, `Write`, and `Edit` run in the harness and can touch any absolute path,
but that process is inside the allowlist — so "any path" means any path that
exists.

## Extending

A plugin is a module with `setup(agent)`: register tools, hook `tool_call`
(guard/block) and `tool_result`. Tools are `Tool[ArgsModel]` classes with
pydantic argument models. Providers are anything implementing
`Provider.stream(messages, tools)`.

```python
def setup(agent):
    agent.register_tool(Now())
    agent.on("tool_call", guard)
```

Loaded from `-e plugin.py`, `.manivelle/plugins/`, `~/.manivelle/plugins/`,
or the `manivelle.plugins` entry-point group. See `examples/plugins/demo.py`.

## Tests

```bash
just check   # lint + tests, via uv (or: pip install -e '.[dev]' && pytest)
```