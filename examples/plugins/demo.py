"""Example manivelle plugins. Load with: manivelle -e examples/plugins/demo.py

Shows all three extension points:
  - register a custom tool the model can call
  - intercept tool calls (policy gate)
  - observe tool results
"""

from __future__ import annotations

from datetime import UTC, datetime

from manivelle import Agent, Intent, Tool, ToolCall, ToolContext
from pydantic import BaseModel, Field


# 1. A custom tool -----------------------------------------------------------


class NowArgs(BaseModel):
    tz: str = Field(default="UTC", description="Timezone name, e.g. 'Europe/Berlin'.")


class Now(Tool[NowArgs]):
    args_model = NowArgs
    description = "Return the current date and time in a timezone."

    # What the transcript and the log show for a call, instead of its trace:
    # the point of the call, and the argument it is about. No `where` here,
    # because the timezone alone is not worth a line of its own.
    intent = Intent(what="check the time")

    async def run(self, args: NowArgs, ctx: ToolContext) -> str:
        try:
            from zoneinfo import ZoneInfo

            now = datetime.now(ZoneInfo(args.tz))
        except Exception:
            now = datetime.now(UTC)
        return now.isoformat(sep=" ", timespec="seconds")


# 2. A policy gate: block destructive bash commands --------------------------


async def guard(call: ToolCall) -> str | None:
    from manivelle import ToolBlocked

    if call.name == "bash" and "rm -rf" in call.parsed.get("command", ""):
        raise ToolBlocked("rm -rf is not allowed by the demo guard plugin")
    return None  # None = allow


# 3. Observe results ----------------------------------------------------------


async def log(call: ToolCall, result: str) -> None:
    print(f"[demo] {call.name} -> {len(result)} chars", flush=True)


def setup(agent: Agent) -> None:
    agent.register_tool(Now())
    agent.on("tool_call", guard)
    agent.on("tool_result", log)
