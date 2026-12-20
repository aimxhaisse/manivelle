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
defaults. `PI.md` or `AGENT.md` in the working directory is appended to the
system prompt.

## Sessions

Conversations are stored under `.manivelle/sessions/` and can be picked up:

```bash
manivelle --list        # stored sessions, newest first
manivelle --continue    # the most recent one
manivelle --resume      # pick one from a menu
```

Context auto-compacts (pi-style) once it reaches `compact_at` of
`context_window`; set `context_window = 0` to disable.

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