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
  ansi.py       colors for the plain terminal (print mode, line REPL)
  motd.py       the animated logo an empty session opens with
  tui.py        full-screen TUI: Textual app, transcript blocks, prompt box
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
session (it replaces what's on screen, so nothing is duplicated), and the header
names the document you're in.

Older sessions live on as `.jsonl` logs; they're read as-is and upgraded to the
document format on the first write. Reasoning is stored for the transcript but
never sent back to the model.

The REPL shows a loading spinner while waiting, and a stats line after each
turn: tokens sent/received, current context size vs. window, turns, and tool
calls.

`tokens sent` is the sum of every request's `prompt_tokens`, i.e. all the
input the model actually processed — the context is re-sent on each turn, so
it grows super-linearly by design.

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
from manivelle.tools import IntentArg
from pydantic import BaseModel, Field

class NowArgs(BaseModel):
    tz: str = "UTC"
    intent: IntentArg  # the account of a call, written by the model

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
    intent: IntentArg  # ask the model what this call is for

class Greet(Tool[GreetArgs]):
    args_model = GreetArgs
    description = "Greet someone."
    async def run(self, args: GreetArgs, ctx: ToolContext) -> str:
        return f"Hello, {args.name}!"

agent.register_tool(Greet())
```

Every tool also says what its calls are **about**, and the model does the
saying: an `intent: IntentArg` field on the argument model puts an `intent`
argument in the tool's spec (`{"what": ..., "where": "args.<field>"}`), which
the model fills in per call. The agent reads the argument `where` names into
`value`, logs the account with the call, and shows it in place of the raw
trace — so a conversation reads as the shape of the work, in the model's own
words about *this* call rather than in a label the tool stamped on all of them:

```
⚙ bash · check that the tests still pass after the fix
timeout=120
⚙ read · look at how the picker sizes its columns src/manivelle/tui.py
limit=40
```

`Tool.intent` is the fallback: a tool may declare `Intent(what=..., where=...)`
for calls that arrive without an account (a model that skips the field, a log
stored before there was one), and `intent_field` names a field other than
`intent` when an argument model needs to. Neither goes back to the model — it
keeps seeing the arguments as it asked for them.

Both are checked: `agent.register_tool()` refuses a tool that can do neither
(`ToolError`), plugin tools included. A transcript where one line means nothing
is not worth reading, so the rule is kept in the one place every tool passes
through rather than in each caller.

What a call shows is that line, then its arguments — the ones the account did
not already name, so nothing is printed twice — one row each, folded past
`MAX_DETAIL_ROWS` until `enter` on the block opens them. The account is
read out of the call's arguments rather than from the tool that ran it, so a
call the run has no tool for still shows the line the model wrote it.

## Custom providers

Implement the `Provider` protocol (one async method) to plug in any backend:

```python
class Provider(Protocol):
    def stream(self, messages, tools) -> AsyncIterator[Delta]: ...
```

## The TUI

Full-screen on a terminal (line mode when piped), built on
[Textual](https://textual.textualize.io): a stats header on top (model, session
id, tokens, context %, turns, tool calls), a scrolling transcript, and a prompt
box at the bottom that grows with your text. Textual handles the terminal
plumbing (alt screen, raw keys, bracketed paste, mouse scrolling, word
wrapping); `tui.py` only turns agent events into widgets.

The transcript is a stack of blocks, one per event kind, all sharing the same
shape — a left border tinted by kind — so the eye sorts them at a glance:

- **user** (`❯`, accent) — what you sent;
- **thinking** (`💭 thinking`, secondary) — the model's reasoning, streaming in
  as it thinks;
- **tool** (`⚙ bash · check the tests still pass`, primary) — the account the
  model gave the call, then the arguments the call was given, then the output
  it holds back behind a `… hidden — enter to show it` note until `enter` on
  the block opens it;
- **output** (default) — the model's answer, rendered as **markdown** while it
  streams (Textual's own `Markdown` widget: headings, lists, links, fenced
  code); every line the model wrote stays its own line;
- **notices** (warning/error) — compaction, errors, and whatever a `/command` says.

An empty session opens with the **MOTD** (`motd.py`): the name drawn as ASCII
art — five rows in a slanted face — with a comet of colour walking across it and
back, over a line about what this is and where to start. It is a block of the
buffer like any other — it scrolls with the transcript and `tab` lands on it —
and it stops the moment the first thing is said, since a logo still waving under
an answer is noise. A session with a log opens with its own history instead.

| key | action |
|---|---|
| `enter` | send (in the prompt) · widen the block (in the transcript) |
| `tab` / `shift+tab` | the door between the prompt and the transcript (either way) |
| `up` / `down` | block to block in the transcript, stopping at either end (in the prompt: cursor) |
| `ctrl+j` | newline (multi-line messages) |
| `ctrl+p` / `ctrl+n` | prompt history |
| `ctrl+a` / `ctrl+e` | start / end of the line (stock `TextArea` emacs keys) |
| `ctrl+k` / `ctrl+w` / `ctrl+u` | kill to end / word / start (stock `TextArea`) |
| `ctrl+z` / `ctrl+y` | undo / redo |
| `ctrl+c` | interrupt the agent / clear the prompt |
| `ctrl+d` | quit |
| mouse wheel | scroll the conversation back / forward |

The transcript follows the tail while new output arrives, and scrolling up
parks the view so it is not yanked back — scrolling back to the bottom resumes
the follow. The prompt box starts at one row and grows with your text (wrapped
rows count too) up to five, then scrolls inside itself so a long paste can't
eat the transcript.

The transcript is a buffer you can read in, not just watch: `tab` (or
`shift+tab`) is the door between it and the prompt, pressing either way — into
the transcript onto the block nearest the bottom, where your eye already is,
and back out again. The arrows walk from block to block, stopping at either end
rather than looping round, the transcript scrolls to keep the focused one in
view, and its left border lights up so the focus is never a guess. `enter` on
a tool block widens it through the three shapes an output has — folded, then
as much output as the viewport holds (the rest behind a `… N more lines`
marker), then all of it, then folded again. An open block keeps its border lit
in the success green, so what you unfolded stays findable once the focus moves
on. Errors are shown either way.
The session log always keeps everything, so nothing is lost by reading the
short version; line mode has no blocks to open, so it prints the call and
leaves the output to the log.

You can keep typing while the agent works (anything you send queues until
the turn ends); `ctrl+c` interrupts and repairs the session (dangling tool
calls get an "interrupted" result). Multi-line pastes arrive via bracketed
paste and land in the prompt intact.

REPL commands: `/help`, `/tools`, `/new` (fresh session + fresh stats),
`/resume [id]` (pick up a stored session), `/exit`.

## Tests

```bash
pip install -e '.[dev]' && pytest
```

The test suite drives the full loop against a fake provider — no network.

## What it deliberately skips

Sub-agents, plan mode, themes, MCP, rich text widgets (full tables, images,
nested blockquotes). Ask manivelle to build what you want, or write a plugin.
That's the point.