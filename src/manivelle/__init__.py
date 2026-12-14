"""manivelle: a very minimal, extensible coding agent harness (a pi clone in Python)."""

from .agent import DEFAULT_SYSTEM, Agent
from .plugins import discover, load_plugin
from .provider import OpenAIProvider, Provider, ProviderError
from .session import Session
from .tools import Bash, Edit, Read, Tool, ToolContext, Write
from .types import (
    Delta,
    Error,
    Event,
    TextDelta,
    ToolBlocked,
    ToolCall,
    ToolFinished,
    ToolStarted,
    TurnDone,
)

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "Bash",
    "DEFAULT_SYSTEM",
    "Delta",
    "Edit",
    "Error",
    "Event",
    "OpenAIProvider",
    "Provider",
    "ProviderError",
    "Read",
    "Session",
    "TextDelta",
    "Tool",
    "ToolBlocked",
    "ToolCall",
    "ToolContext",
    "ToolFinished",
    "ToolStarted",
    "TurnDone",
    "Write",
    "discover",
    "load_plugin",
    "__version__",
]