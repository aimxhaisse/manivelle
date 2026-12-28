"""Tools: typed, schema-backed units the model can call.

A tool is a class subclassing `Tool[ArgsModel]` where `ArgsModel` is a
pydantic model. The JSON schema sent to the model is generated from it, and
arguments are validated before `run()` sees them.

A tool also says what each of its calls is for, and the model does the saying:
an `intent: IntentArg` field on the argument model (`Tool.intent_field` names
it) reaches the model as an argument of the tool, carrying the account it gives
of the call it asks for (`Intent`: `what` and `where`). `Tool.execute` takes it
out of the arguments, reads the argument it names into `value`, and shows it in
place of the raw trace — so a session can be read without replaying its output.

Contents: `ToolContext` (the cwd, the sandbox policy, and path resolution a tool
gets besides its arguments), the `Tool` base class (spec generation, validation,
`run`), and the built-ins a coding agent needs (`Bash` — which inherits the
harness's startup sandbox rather than creating a nested one — `Read`, `Write`,
`Edit`, collected in `DEFAULT_TOOLS`). Tool output is capped at `MAX_OUTPUT`
characters before it goes back to the model.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
from abc import ABC, abstractmethod
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, BeforeValidator, Field, WithJsonSchema

from .sandbox import HIDDEN_ENV, Sandbox
from .types import Intent, ToolCall

MAX_OUTPUT = 50_000  # characters of tool output fed back to the model
ACCOUNT_FIELD = "intent"  # the argument the account of a call is written into
INTENT_HINT = (
    "What this call is for, in one line for a reader — not a restatement of the tool. "
    "A JSON object: what the call is about in your own words, and which argument of it "
    'carries that point as "args.<field>". '
    'Example: {"what": "read the tail of the log", "where": "args.path"}'
)
# The account as the model sees it: an object, not our dataclass and its internals.
# The `what` alone in a string is accepted (read as the account) — a misspelling
# of the shape is display trivia, not a reason to fail the call it describes.
def _lenient_intent(value: Any) -> Any:
    return value if isinstance(value, Intent) else Intent.from_dict(value)


IntentArg = Annotated[
    Intent,
    BeforeValidator(_lenient_intent),
    WithJsonSchema({"type": "object", "description": INTENT_HINT}),
]

ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolContext:
    """What a tool gets besides its arguments.

    `sandbox` describes the outer view inherited by `Bash` (`Sandbox`, from
    `sandbox.py`); the other tools ignore it, and `resolve` stays plain path math
    — what a relative path means is a separate question from what exists.
    """

    def __init__(self, cwd: Path, sandbox: Sandbox | None = None) -> None:
        self.cwd = cwd
        self.sandbox = sandbox or Sandbox(cwd)

    def resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        return candidate if candidate.is_absolute() else self.cwd / candidate


class Tool(Generic[ArgsT], ABC):
    """Base class for tools. Subclasses set `args_model` and `description`,
    implement `run`, and ask for the account of a call — `intent: IntentArg`
    on the argument model (`asks_for_an_account` checks it is there).

    The model fills that field in per call, so the line the transcript shows is
    its own account of *this* call — what it is about, and the argument it is
    about (`where`) — and not a label the tool stamped on every use of itself.
    `execute` reads the argument `where` names into the call's `Intent.value`.

    `intent` is the fallback for calls that arrive without an account (a model
    that skipped the field, a log stored before there was one); a tool with
    neither shows its raw arguments. None of it goes back to the model.
    """

    args_model: ClassVar[type[ArgsT]]
    description: ClassVar[str] = ""
    intent: ClassVar[Intent] = Intent()  # the fallback, for calls with no account of their own
    intent_field: ClassVar[str] = ACCOUNT_FIELD

    @classmethod
    def asks_for_an_account(cls) -> bool:
        """Does this tool's argument model carry the account of a call?

        It is the field the model writes the line into, so a tool without one
        and without a declared fallback has nothing to show for its calls.
        """
        return cls.intent_field in cls.args_model.model_fields

    @property
    def name(self) -> str:
        return _snake_case(type(self).__name__)

    def spec(self) -> dict[str, Any]:
        """OpenAI-style function spec for the model request."""
        schema = self.args_model.model_json_schema()
        schema["properties"].setdefault(self.intent_field, {"type": "object", "description": INTENT_HINT})
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    async def execute(self, call: ToolCall, ctx: ToolContext) -> str:
        call.intent = self.intent_of(call)  # read before validating: a call that fails has to show its line too
        args = self.args_model.model_validate(call.parsed)
        return await self.run(args, ctx)

    def intent_of(self, call: ToolCall) -> Intent:
        """The account of this call as the transcript wants it: the model's own
        words, with the argument they name read out of the call into `value`.

        The account is read from the arguments by `intent_field`, so a tool whose
        argument model has no such field, and a model that skipped it, both land
        on the tool's declaration — a line is still there to show either way.
        """
        account = Intent.from_dict(call.parsed.get(self.intent_field) or {})
        if not account.what.strip():
            return self.intent  # nothing said: the tool's own words stand for the call
        return replace(account, value=one_line(str(call.parsed.get(account.field) or "")))

    def details(self, call: ToolCall) -> list[str]:
        """What the call asked for, one line per argument, the account aside.

        The second line of a tool block: the first says what the call is for,
        this one says what it was given. The account itself is not among them —
        it is the line above — and neither are the arguments already shown.
        """
        shown = {self.intent_field, call.intent.field if call.intent else ""}
        return [f"{key}={one_line(value)}" for key, value in call.parsed.items() if key not in shown]

    @abstractmethod
    async def run(self, args: ArgsT, ctx: ToolContext) -> str: ...


def _snake_case(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def one_line(value: Any, limit: int = 120) -> str:
    """A value folded onto one line and cut to `limit` characters.

    Display-only, and shared because two places need it: the transcript's
    tool block and the one-liner the session log keeps.
    """
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT:
        return text
    return text[:MAX_OUTPUT] + f"\n... [truncated, {len(text)} chars total]"


async def _kill_group(process: asyncio.subprocess.Process) -> None:
    """Kill a timed-out command and everything it spawned, then reap it.

    `process.kill()` alone only signals the shell, so a child the command
    backgrounded outlives us. `start_new_session` put the shell at the head of
    its own process group, so that group — numbered by the shell's pid, which
    stays valid even once the shell has exited — is what gets signalled.
    """
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)
        else:  # Windows has no process groups: the shell is all we can signal
            process.kill()
    except (ProcessLookupError, OSError):
        pass  # already gone: nothing to signal
    with suppress(TimeoutError):
        # communicate() closes the pipes; without it the readers can outlive us.
        await asyncio.wait_for(process.communicate(), timeout=5)


class BashArgs(BaseModel):
    command: str = Field(description="Shell command to execute.")
    timeout: int = Field(default=120, description="Timeout in seconds.")
    intent: IntentArg = Intent()  # the account of the call, in the model's words


class Bash(Tool[BashArgs]):
    args_model = BashArgs
    description = "Run a shell command and return its combined output."

    intent = Intent(what="run a shell command", where="args.command")

    async def run(self, args: BashArgs, ctx: ToolContext) -> str:
        argv = ctx.sandbox.argv(args.command)
        # The harness needs these keys for provider requests, but model-written
        # commands must not inherit them. Scrub the environment directly rather
        # than starting another sandbox just to unset two variables.
        env = {key: value for key, value in os.environ.items() if key not in HIDDEN_ENV}
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=ctx.cwd,
                env=env,
                start_new_session=True,  # its own process group, so the timeout can kill it all
            )
        except OSError as exc:  # a missing shell or an inability to spawn the command
            return f"Error: {exc}"
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=args.timeout)
        except TimeoutError:
            await _kill_group(process)
            return f"Error: command timed out after {args.timeout}s"
        output = stdout.decode(errors="replace")
        if process.returncode:
            output = f"Exit code {process.returncode}\n{output}"
        return _truncate(output) or "(no output)"


class ReadArgs(BaseModel):
    path: str = Field(description="File path, relative to the working directory or absolute.")
    offset: int = Field(default=1, description="First line to read (1-indexed).")
    limit: int = Field(default=2000, description="Maximum number of lines.")
    intent: IntentArg = Intent()  # the account of the call, in the model's words


class Read(Tool[ReadArgs]):
    args_model = ReadArgs
    description = "Read a text file. Returns content with line numbers."

    intent = Intent(what="read a file", where="args.path")

    async def run(self, args: ReadArgs, ctx: ToolContext) -> str:
        path = ctx.resolve(args.path)
        if not path.is_file():
            return f"Error: not a file: {path}"
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError as exc:
            return f"Error: {exc}"
        selected = lines[args.offset - 1 : args.offset - 1 + args.limit]
        numbered = [f"{i + args.offset:>6} | {line}" for i, line in enumerate(selected)]
        footer = f"\n[{len(lines)} lines total, showing {args.offset}..{args.offset + len(selected) - 1}]"
        return _truncate("\n".join(numbered) + footer)


class WriteArgs(BaseModel):
    path: str = Field(description="File path to write.")
    content: str = Field(description="Full file content.")
    intent: IntentArg = Intent()  # the account of the call, in the model's words


class Write(Tool[WriteArgs]):
    args_model = WriteArgs
    description = "Write content to a file, creating parent directories. Overwrites."

    intent = Intent(what="write a file", where="args.path")

    async def run(self, args: WriteArgs, ctx: ToolContext) -> str:
        path = ctx.resolve(args.path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args.content)
        except OSError as exc:
            return f"Error: {exc}"
        return f"Wrote {len(args.content)} chars to {path}"


class EditArgs(BaseModel):
    path: str = Field(description="File path to edit.")
    old_text: str = Field(description="Exact text to replace; must appear exactly once.")
    new_text: str = Field(description="Replacement text.")
    intent: IntentArg = Intent()  # the account of the call, in the model's words


class Edit(Tool[EditArgs]):
    args_model = EditArgs
    description = "Replace an exact text span in a file. Fails if old_text is not unique."

    intent = Intent(what="edit a file", where="args.path")

    async def run(self, args: EditArgs, ctx: ToolContext) -> str:
        path = ctx.resolve(args.path)
        if not path.is_file():
            return f"Error: not a file: {path}"
        try:
            # Decoding strictly, so a non-text file is reported instead of being
            # rewritten with U+FFFD in place of every byte we could not read.
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            return f"Error: not UTF-8 text, refusing to edit: {path} ({exc.reason} at byte {exc.start})"
        except OSError as exc:
            return f"Error: {exc}"
        count = text.count(args.old_text)
        if count == 0:
            return "Error: old_text not found in file."
        if count > 1:
            return f"Error: old_text appears {count} times; make it unique."
        try:
            path.write_text(text.replace(args.old_text, args.new_text, 1), encoding="utf-8")
        except OSError as exc:
            return f"Error: {exc}"
        return f"Edited {path}"


DEFAULT_TOOLS: list[Tool[Any]] = [Bash(), Read(), Write(), Edit()]
