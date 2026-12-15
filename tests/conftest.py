"""Shared pytest setup: run every `async def` test without per-test decorators.

Textual's own suite runs `asyncio_mode = "auto"` (pytest-asyncio), so a test is
just `async def` + `async with app.run_test()`. We already depend on `anyio`
(via httpx) and its pytest plugin, so `pytest_collection_modifyitems` marks
coroutine functions with `anyio` here instead — same result, no fourth
dependency in `pyproject.toml`.
"""

from __future__ import annotations

import inspect

import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Run the async tests on asyncio (the only backend Textual supports)."""
    return "asyncio"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark every async test with `anyio`, so tests need no decorator."""
    for item in items:
        if inspect.iscoroutinefunction(getattr(item, "obj", None)):
            item.add_marker(pytest.mark.anyio)