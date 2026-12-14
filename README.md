# manivelle

A very minimal, extensible coding agent harness in Python — named after the
**crank handle** that drives a machine: you turn it, the mechanism works.

It's a clone of [pi](https://github.com/earendil-works/pi) in ~850 lines.
Adapt it to your workflow, not the other way around. Everything is typed
(`pydantic` tool arguments, `Protocol` providers), modern Python 3.12+, and
the whole thing is two dependencies: `httpx` and `pydantic`.

```
src/manivelle/
  types.py      ToolCall, streaming Deltas, agent Events, ToolBlocked
  session.py    JSONL session log (id/parent tree, like pi)
  provider.py   Provider protocol + OpenAI-compatible streaming client
  tools.py      Tool[ArgsModel] base + built-ins: bash, read, write, edit
  agent.py      the agent loop + plugin hook surface
  plugins.py    plugin loading & discovery
  ansi.py       colors, display-width math, wrapping, syntax highlighting
  editor.py     terminal key parsing + multi-line prompt buffer
  tui.py        full-screen TUI: status bar, body, bottom editor box
  cli.py        argument parsing, print mode, line-mode REPL
```

## Install

```bash
pip install -e .
export MANIVELLE_API_KEY=sk-...   # or OPENAI_API_KEY
manivelle                          # interactive REPL
manivelle "fix the failing test"  # one-shot print mode
```

Works with any OpenAI-compatible endpoint. Local servers (ollama, vLLM,
llama.cpp) need no API key — the key is only required for remote hosts:

```bash
manivelle -m llama3.1 --base-url http://localhost:11434/v1
```

## Config

`~/.config/manivelle/config.toml` (override with `--config`):

```toml
model = "qwen4-35b-a3"
base_url = "http://blitzcrank:4000/v1"
api_key = "sk-..."

# pi-style auto-compaction (see below)
context_window = 400_000
compact_at = 0.85
compact_keep = 6
```

Precedence: **CLI flags > env vars > config file > defaults**.
Env vars: `MANIVELLE_API_KEY` (or `OPENAI_API_KEY`), `MANIVELLE_MODEL`,
`MANIVELLE_BASE_URL`. See `config.example.toml`.
Context files: `PI.md` / `AGENT.md` in the working directory are appended
to the system prompt automatically.

## The agent loop

One user message → streamed assistant response → tool calls executed and
recorded → repeat until the model stops calling tools. Sessions are JSONL
files under `.manivelle/sessions/`; `--continue` resumes the latest one.

The REPL shows a loading spinner while waiting, and a stats line after each
turn: tokens sent/received, current context size vs. window, turns, tool
calls.

## Context & auto-compaction

Token usage comes from the provider (`stream_options: include_usage`), with a
chars/4 estimate as fallback. When the last prompt reaches
`compact_at × context_window` tokens, manivelle asks the model to summarize
the older part of the conversation, appends it as a `summary` entry to the
session (the tree keeps all original entries), and subsequent requests use
`[summary, …last compact_keep messages]` as context — the same idea as pi's
compaction, stripped to the minimum. `context_window = 0` disables it.

## Extending: plugins

A plugin is a Python module with a `setup(agent)` function. It can register
tools, intercept tool calls, and observe results:

```python
# myplugin.py
from manivelle import Agent, Tool, ToolCall, ToolContext, ToolBlocked
from pydantic import BaseModel, Field

class NowArgs(BaseModel):
    tz: str = "UTC"

class Now(Tool[NowArgs]):
    args_model = NowArgs
    description = "Current time in a timezone."
    async def run(self, args: NowArgs, ctx: ToolContext) -> str:
        ...

async def guard(call: ToolCall) -> str | None:
    if "rm -rf" in call.parsed.get("command", ""):
        raise ToolBlocked("too destructive")
    return None  # returning a string instead short-circuits the tool call

def setup(agent: Agent) -> None:
    agent.register_tool(Now())
    agent.on("tool_call", guard)
```

Hooks:

| hook | signature | semantics |
|---|---|---|
| `tool_call` | `(call) -> str \| None` | run before execution; `None` allows, a `str` replaces the result, raise `ToolBlocked(reason)` to deny |
| `tool_result` | `(call, result) -> None` | observe after execution |

Loading, in order:

1. `manivelle -e myplugin.py` (repeatable)
2. `.manivelle/plugins/*.py` in the project
3. `~/.manivelle/plugins/*.py` globally
4. installed packages via the `manivelle.plugins` entry-point group

See `examples/plugins/demo.py` for a complete plugin.

## Custom tools

Tools are classes with a pydantic argument model; the JSON schema the model
sees is generated from it, and arguments are validated before `run()`:

```python
class GreetArgs(BaseModel):
    name: str = Field(description="Who to greet.")

class Greet(Tool[GreetArgs]):
    args_model = GreetArgs
    description = "Greet someone."
    async def run(self, args: GreetArgs, ctx: ToolContext) -> str:
        return f"Hello, {args.name}!"

agent.register_tool(Greet())
```

## Custom providers

Implement the `Provider` protocol (one async method) to plug in any backend:

```python
class Provider(Protocol):
    def stream(self, messages, tools) -> AsyncIterator[Delta]: ...
```

## The TUI

Full-screen on a terminal (line mode when piped): status bar on top with
live stats and a context block-meter, conversation body, and a pi-style
**editor box at the bottom**:

| key | action |
|---|---|
| `enter` | send |
| `ctrl+j` | newline (multi-line messages) |
| `backspace` / `delete` / `ctrl+w` | edit |
| arrows, `home`/`end`, `ctrl+a`/`ctrl*e`, `alt+b`/`alt+f` | move |
| `ctrl+c` | interrupt the agent / clear the editor |
| `ctrl+d` | quit (when the editor is empty) |

You can keep typing while the agent works; `ctrl+c` interrupts and repairs
the session (dangling tool calls get an "interrupted" result). Multi-line
pastes arrive via bracketed paste and land in the editor intact.

REPL commands: `/help`, `/tools`, `/new` (fresh session), `/exit`.

## Tests

```bash
pip install pytest && pytest
```

The test suite drives the full loop against a fake provider — no network.

## What it deliberately skips

Sub-agents, plan mode, themes, MCP, compaction, TUI widgets. Ask manivelle
to build what you want, or write a plugin. That's the point.