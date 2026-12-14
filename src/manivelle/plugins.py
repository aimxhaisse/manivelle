"""Plugin loading and discovery.

A plugin is any module with a `setup(agent)` function (sync or async), or a
`plugin` attribute that is a `Tool` instance. Discovery order:

  1. `--extension path.py` flags (explicit)
  2. `.manivelle/plugins/*.py` in the project (project-local)
  3. `~/.manivelle/plugins/*.py` (global)
  4. installed packages via the `manivelle.plugins` entry-point group
"""

from __future__ import annotations

import importlib.util
import sys
from importlib.metadata import entry_points
from pathlib import Path

from .agent import Agent
from .tools import Tool


def load_plugin(agent: Agent, path: str | Path) -> None:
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
    _apply(agent, module, origin=str(path))


def discover(agent: Agent, cwd: Path) -> list[str]:
    """Load auto-discovered plugins; returns their paths (for /plugins info)."""
    loaded: list[str] = []
    for directory in (cwd / ".manivelle" / "plugins", Path.home() / ".manivelle" / "plugins"):
        if directory.is_dir():
            for file in sorted(directory.glob("*.py")):
                load_plugin(agent, file)
                loaded.append(str(file))
    for entry_point in entry_points(group="manivelle.plugins"):
        try:
            _apply(agent, entry_point.load(), origin=entry_point.name)
            loaded.append(f"entry-point:{entry_point.name}")
        except Exception as exc:
            print(f"manivelle: failed to load plugin {entry_point.name!r}: {exc}", file=sys.stderr)
    return loaded


def _apply(agent: Agent, module: object, *, origin: str) -> None:
    setup = getattr(module, "setup", None)
    if callable(setup):
        result = setup(agent)
        if isinstance(result, Tool):  # convenience: `return MyTool()` from setup
            agent.register_tool(result)
        return
    plugin = getattr(module, "plugin", None)
    if isinstance(plugin, Tool):
        agent.register_tool(plugin)
        return
    raise ImportError(f"{origin}: no `setup(agent)` function or `plugin` Tool found")