"""Tools: typed, schema-backed units the model can call.

A tool is a class subclassing `Tool[ArgsModel]` where `ArgsModel` is a
pydantic model. The JSON schema sent to the model is generated from it, and
arguments are validated before `run()` sees them.

Every tool also declares an `Intent`: the point of a call of it, in the
tool's own words (`what`), and the argument the call is about (`where`). The
agent fills the argument's value in per call (`Tool.intent_of`), logs it with
the call, and the UI shows it in place of the raw trace — so a session can be
read without replaying its tool output.

Contents: `ToolContext` (the cwd and path resolution a tool gets besides its
arguments), the `Tool` base class (spec generation, validation, `run`), and
the built-ins that mirror pi's defaults — `Bash`, `Read`, `Write`, `Edit` —
collected in `DEFAULT_TOOLS`. Tool output is capped at `MAX_OUTPUT` characters
before it goes back to the model.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
from abc import ABC, abstractmethod
from dataclasses import replace
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, Field

from .types import Intent, ToolCall

MAX_OUTPUT = 50_000  # characters of tool output fed back to the model

ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolContext:
    """What a tool gets besides its arguments."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd

    def resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        return candidate if candidate.is_absolute() else self.cwd / candidate


class Tool(Generic[ArgsT], ABC):
    """Base class for tools. Subclasses set `args_model`, `description`, and
    `intent`, implement `run`, and are done.

    `intent` is the tool's one line for a call: `Intent(what=..., where=...)`,
    where `what` is the point in the tool's own words and `where` the argument
    it operates on, named `"args.<field>"`. The argument's value is filled in
    per call (`Tool.intent_of`). That line is what the transcript and the
    session log show in place of the raw trace; the value stays out of the
    model's request, which is none of its business.

    `intent` is mandatory — `Agent.register_tool` refuses a tool that does not
    declare one (`ToolError`), plugins included. `where` is optional: plenty of
    points (a command, a search) are not about one argument.
    """

    args_model: ClassVar[type[ArgsT]]
    description: ClassVar[str] = ""
    intent: ClassVar[Intent] = Intent()  # the declaration; empty means "nothing to say"

    @property
    def name(self) -> str:
        return _snake_case(type(self).__name__)

    def spec(self) -> dict[str, Any]:
        """OpenAI-style function spec for the model request."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }

    async def execute(self, call: ToolCall, ctx: ToolContext) -> str:
        args = self.args_model.model_validate(call.parsed)
        return await self.run(args, ctx)

    def intent_of(self, call: ToolCall) -> Intent:
        """The declared intent of this call, with its value read out of the arguments.

        The declaration says which argument carries the point; this reads it.
        A field that is not there (a tool called with junk arguments) yields an
        empty value rather than an error — a broken call should show as broken,
        not raise in the middle of the transcript.
        """
        declared = self.intent
        field = declared.field
        return replace(declared, value=one_line(str(call.parsed.get(field) or "")))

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


class Bash(Tool[BashArgs]):
    args_model = BashArgs
    description = "Run a shell command and return its combined output."

    intent = Intent(what="run a shell command", where="args.command")

    async def run(self, args: BashArgs, ctx: ToolContext) -> str:
        try:
            process = await asyncio.create_subprocess_shell(
                args.command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=ctx.cwd,
                start_new_session=True,  # its own process group, so the timeout can kill it all
            )
        except OSError as exc:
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
