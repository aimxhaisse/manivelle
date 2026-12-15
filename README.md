# manivelle

A very minimal, extensible coding agent harness in Python — named after the
**crank handle** that drives a machine: you turn it, the mechanism works.

It's a clone of [pi](https://github.com/earendil-works/pi) in ~2.4k lines.
Adapt it to your workflow, not the other way around. Everything is typed
(`pydantic` tool arguments, `Protocol` providers), modern Python 3.12+, and
the whole thing is three dependencies: `httpx`, `pydantic`, and `textual`
(the TUI; the line REPL needs neither).

```
src/manivelle/
  types.py      ToolCall, streaming Deltas, agent Events, ToolBlocked
  session.py    session documents: the log, the accounting, restore & list
  provider.py   Provider protocol + OpenAI-compatible streaming client
  tools.py      Tool[ArgsModel] base + built-ins: bash, read, write, edit
  agent.py      the agent loop + plugin hook surface
  plugins.py    plugin loading & discovery
  markdown.py   incremental markdown → ANSI renderer (shared by TUI & line mode)
  ansi.py       colors, display-width math, truncation
  tui.py        full-screen TUI: Textual app + the agent-event pipeline
  banner.py     the MOTD wordmark and its type-out intro
  selectable_log.py  the transcript widget: scrollable, selectable, copyable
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
recorded → repeat until the model stops calling tools.

## Sessions

Every conversation is one JSON document under `.manivelle/sessions/`, holding
everything needed to pick it up later: the metadata (id, creation time, model,
base URL, working directory), the token accounting of the run, and the log of
entries — each message with an id and a timestamp. The file is rewritten
atomically (temp file + rename) on every write, so a session is always one
complete document; a crash can't leave a half-written entry.

```bash
manivelle --list                    # stored sessions, most recent first
manivelle --continue                # the most recent one
manivelle --resume                  # a menu: pick one with up/down, enter to open
manivelle --resume 3fd7027b3b42     # a specific one (id prefix or path)
manivelle --session path/to/file.json
```

The menu is a full-screen Textual `DataTable`: one row per session (id, when,
model, and what was asked), the cursor and the highlight are the widget's own,
and on a narrow terminal the topic column is the one that goes. esc takes the
most recent. With stdout piped there is no menu to draw, so the list is printed
and an id is read instead.

Resuming restores the whole conversation: the model sees the earlier messages,
the accounting continues where it left off, and the transcript is replayed —
prose, thoughts, and tool output — so a resumed session opens with its own
history instead of a blank screen. `/resume [id]` does the same inside a running
session (it replaces what's on screen, so nothing is duplicated), and `/stats`
shows which document you're in.

Older sessions live on as `.jsonl` logs; they're read as-is and upgraded to the
document format on the first write. Reasoning is stored for the transcript but
never sent back to the model.

The REPL shows a loading spinner while waiting, and a stats line after each
turn: tokens sent/received, throughput (tok/s of the last request and the
session average), current context size vs. window, turns, tool calls, and the
total model time. Rates are measured over request time only — time spent
waiting for you at the prompt does not count.

`tokens sent` is the sum of every request's `prompt_tokens`, i.e. all the
input the model actually processed — the context is re-sent on each turn, so
it grows super-linearly by design. The cached share is shown next to it
(`(40% cached)`) when the endpoint reports one; `/nocache` hides it.

## Context & auto-compaction

Token usage comes from the provider (`stream_options: include_usage`), with a
chars/4 estimate as fallback. When the last prompt reaches
`compact_at × context_window` tokens, manivelle asks the model to summarize
the older part of the conversation, appends it as a `summary` entry to the
session (the log keeps all original entries), and subsequent requests use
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

Full-screen on a terminal (line mode when piped), built on
[Textual](https://textual.textualize.io): status bar on top with live stats
and a context block-meter, scrolling conversation body, and a prompt box at
the bottom that grows with your text. Textual handles the terminal plumbing
(alt screen, raw keys, bracketed paste, mouse scrolling, word wrapping);
`tui.py` keeps only the agent-event pipeline (markdown streaming, thoughts/
recap blocks) and the wiring. The body renders the model's **markdown** as it
streams: headings, **bold**/*italic*/`code`, bullet & numbered lists
(`- [ ]` checkboxes too), blockquotes, links, horizontal rules, syntax-
highlighted fenced code, and column-aligned pipe tables. Tool calls show as
`⚙ bash · <command>` with a bounded, gutter-styled preview of their output
(errors in red); a command too long for the terminal folds onto further rows
under the same `│` gutter, so it never spills to the left margin. The renderer
is incremental, so streaming text and tool blocks always keep their order and
never double-space.

| key | action |
|---|---|
| `enter` | send |
| `ctrl+j` | newline (multi-line messages) |
| `ctrl+a` / `ctrl+e` | start / end of the whole prompt (`Home`/`End`: line-local) |
| `up` / `down` | prompt history (at the buffer edges) |
| `backspace` / `delete` / `ctrl+w` / `alt+...` | edit (stock Textual `TextArea`) |
| `ctrl+z` / `ctrl+y` | undo / redo |
| `ctrl+c` | interrupt the agent / copy the selection / clear the prompt |
| `ctrl+d` | quit |
| mouse wheel | scroll the conversation back / forward |
| drag + `ctrl+c` | select transcript text and copy it to the clipboard |

The transcript has no scrollbar: the tail is always visible, new output
follows it, and scrolling up parks the view until you scroll back down. You
can drag across transcript lines to select them; `ctrl+c` copies the selection
to the clipboard (when nothing is selected, `ctrl+c` falls back to interrupt /
clear). The prompt box starts at one row and grows with your text — wrapped
rows count too — up to five, then scrolls inside itself so a long paste can't
eat the transcript.

You can keep typing while the agent works (anything you send queues until
the turn ends); `ctrl+c` interrupts and repairs the session (dangling tool
calls get an "interrupted" result). Multi-line pastes arrive via bracketed
paste and land in the prompt intact.

REPL commands: `/help`, `/tools`, `/stats`, `/nocache`, `/new` (fresh session + fresh stats), `/resume [id]` (pick up a stored session), `/exit`.

### The MOTD

The startup block is a figlet-style wordmark that yields the screen to the
transcript as soon as you type. The word types itself out once, left to right,
then stays as a finished picture; the **glyphs never change** — only color
moves over the fixed artwork, because recoloring characters into shade blocks
(`░▒▓█`) turns the word into unreadable mush. There's one banner, not a menu:
no flag, no env var, no config key.

The compact wordmark is drawn at every width (the big one only appears above
120 columns); below ~30 columns there's no art at all.

## Tests

```bash
pip install pytest && pytest
```

The test suite drives the full loop against a fake provider — no network.

## What it deliberately skips

Sub-agents, plan mode, themes, MCP, rich text widgets (full tables, images,
nested blockquotes). Ask manivelle to build what you want, or write a plugin.
That's the point.