"""Plugin loading and discovery.

A plugin is any module with a `setup(agent)` function (sync or async), or a
`plugin` attribute that is a `Tool` instance. Discovery order:

  1. `--extension path.py` flags (explicit)
  2. `.manivelle/plugins/*.py` in the project (project-local)
  3. `~/.manivelle/plugins/*.py` (global)
  4. installed packages via the `manivelle.plugins` entry-point group

Async `setup` functions are supported: pass them through `setup_plugin` /
`discover_async` (the sync entry points reject them, since a coroutine that
is never awaited would be silently dropped).
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import sys
from importlib.metadata import entry_points
from pathlib import Path

from .agent import Agent
from .tools import Tool


def _load_module(path: str | Path) -> object:
    """Import a plugin file as a module (executes its top-level code)."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"plugin not found: {path}")
    module_name = f"manivelle_plugin_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load plugin: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


async def _apply(agent: Agent, module: object, *, origin: str) -> None:
    """Register a plugin module's tool and/or run its `setup(agent)`."""
    setup = getattr(module, "setup", None)
    if callable(setup):
        result = setup(agent)
        if inspect.isawaitable(result):
            await result
        if isinstance(result, Tool):  # convenience: `return MyTool()` from setup
            agent.register_tool(result)
        return
    plugin = getattr(module, "plugin", None)
    if isinstance(plugin, Tool):
        agent.register_tool(plugin)
        return
    raise ImportError(f"{origin}: no `setup(agent)` function or `plugin` Tool found")


async def setup_plugin(agent: Agent, path: str | Path) -> None:
    """Load and apply one plugin file (awaits an async `setup(agent)`)."""
    module = _load_module(path)
    await _apply(agent, module, origin=str(path))


def load_plugin(agent: Agent, path: str | Path) -> None:
    """Sync variant of `setup_plugin`: run a sync plugin outside any event loop."""
    module = _load_module(path)
    setup = getattr(module, "setup", None)
    if callable(setup) and inspect.iscoroutinefunction(setup):
        raise ImportError(f"{path}: `setup` is async; use `await setup_plugin(...)` instead")
    result = setup(agent) if callable(setup) else None
    if isinstance(result, Tool):  # convenience: `return MyTool()` from setup
        agent.register_tool(result)


async def discover_async(agent: Agent, cwd: Path) -> list[str]:
    """Load auto-discovered plugins (async-safe); returns their paths."""
    loaded: list[str] = []
    for directory in (cwd / ".manivelle" / "plugins", Path.home() / ".manivelle" / "plugins"):
        if directory.is_dir():
            for file in sorted(directory.glob("*.py")):
                await setup_plugin(agent, file)
                loaded.append(str(file))
    for entry_point in entry_points(group="manivelle.plugins"):
        try:
            await _apply(agent, entry_point.load(), origin=entry_point.name)
            loaded.append(f"entry-point:{entry_point.name}")
        except Exception as exc:
            print(f"manivelle: failed to load plugin {entry_point.name!r}: {exc}", file=sys.stderr)
    return loaded


def discover(agent: Agent, cwd: Path) -> list[str]:
    """Sync variant of `discover_async`: run discovery outside any event loop."""
    return asyncio.run(discover_async(agent, cwd))
