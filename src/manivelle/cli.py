"""Command-line interface: argument parsing, agent assembly, print mode,
and the line-mode REPL (the full-screen TUI lives in tui.py)."""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import banner
from .agent import DEFAULT_SYSTEM, Agent
from .ansi import DIM, PROMPT, RED, RESET, BOLD, THOUGHT
from .markdown import Markdown
from .plugins import discover, load_plugin
from .provider import OpenAIProvider, ProviderError
from .session import Session
from .tui import (
    HELP,
    Spinner,
    format_tool_call,
    format_tool_result,
    fullscreen_repl,
    run_command,
    stats_line,
)
from .types import Compacted, Error, ReasoningDelta, TextDelta, ToolFinished, ToolStarted

DEFAULT_CONFIG_PATH = Path("~/.config/manivelle/config.toml")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "0.0.0.0", None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manivelle",
        description="manivelle: a minimal, extensible coding agent. With a prompt it prints and exits; without, it starts a REPL.",
    )
    parser.add_argument("prompt", nargs="?", help="one-shot prompt (print mode)")
    parser.add_argument("-m", "--model", help="model name")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint")
    parser.add_argument("--config", type=Path, help="config file (default: ~/.config/manivelle/config.toml)")
    parser.add_argument("-e", "--extension", action="append", default=[], metavar="FILE", help="load a plugin .py file")
    parser.add_argument("--session", type=Path, metavar="JSONL", help="open (or create) a session file")
    parser.add_argument("--continue", action="store_true", dest="continue_", help="continue the most recent session")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="override the system prompt")
    parser.add_argument(
        "--banner",
        metavar="FLAVOR",
        help=f"MOTD art flavor: {', '.join(banner.BANNERS)} (default: {banner.BANNER_DEFAULT})",
    )
    return parser


def load_config(path: Path | None) -> dict[str, Any]:
    """Load the config file (TOML). Missing file is fine; malformed is not."""
    config_path = (path or Path(DEFAULT_CONFIG_PATH)).expanduser()
    if not config_path.is_file():
        return {}
    with config_path.open("rb") as fh:
        try:
            return tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            sys.exit(f"manivelle: bad config {config_path}: {exc}")


def _first(*candidates: str | None) -> str:
    """First non-empty candidate (precedence chain helper)."""
    for candidate in candidates:
        if candidate:
            return candidate
    return ""


def resolve_provider(args: argparse.Namespace, cfg: dict[str, Any]) -> OpenAIProvider:
    """Precedence: CLI flag > env var > config file > default."""
    model = _first(args.model, os.environ.get("MANIVELLE_MODEL"), cfg.get("model"), "gpt-4o-mini")
    base_url = _first(args.base_url, os.environ.get("MANIVELLE_BASE_URL"), cfg.get("base_url"), "https://api.openai.com/v1")
    api_key = _first(os.environ.get("MANIVELLE_API_KEY"), os.environ.get("OPENAI_API_KEY"), cfg.get("api_key"))
    if not api_key and urlparse(base_url).hostname not in LOCAL_HOSTS:
        sys.exit("manivelle: no API key. Set MANIVELLE_API_KEY, put api_key in the config file, or use a local --base-url.")
    return OpenAIProvider(model=model, api_key=api_key, base_url=base_url)


def resolve_banner(args: argparse.Namespace, cfg: dict[str, Any]) -> str:
    """Precedence: CLI flag > env var > config file > default.

    An unknown name is not an error: it falls back to the static wordmark, so
    a typo in a config file never blocks a session.
    """
    name = _first(args.banner, os.environ.get("MANIVELLE_BANNER"), cfg.get("banner"), banner.BANNER_DEFAULT)
    return name if name in banner.BANNERS else "plain"


def resolve_session(args: argparse.Namespace) -> Session:
    if args.session:
        return Session.open(args.session)
    directory = Path.cwd() / ".manivelle" / "sessions"
    if args.continue_:
        latest = max(directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, default=None)
        if latest is None:
            sys.exit("manivelle: --continue but no sessions found in .manivelle/sessions")
        return Session.open(latest)
    return Session.create(directory)


def make_agent(args: argparse.Namespace, cfg: dict[str, Any] | None = None) -> Agent:
    cfg = load_config(args.config) if cfg is None else cfg
    agent = Agent(
        resolve_provider(args, cfg),
        session=resolve_session(args),
        system=args.system,
        context_window=cfg.get("context_window", 400_000),
        compact_at=cfg.get("compact_at", 0.85),
        compact_keep=cfg.get("compact_keep", 6),
    )
    for extension in args.extension:
        load_plugin(agent, extension)
    discover(agent, Path.cwd())
    return agent


# ------------------------------------------------------------- print mode


async def run_prompt(agent: Agent, prompt: str) -> None:
    """One-shot mode: raw markdown to stdout (pipe-friendly), notices to stderr."""
    spinner = Spinner()
    await spinner.start()
    try:
        async for event in agent.chat(prompt):
            await spinner.stop()
            if isinstance(event, TextDelta):
                sys.stdout.write(event.text)
            elif isinstance(event, ToolStarted):
                print("\n".join(format_tool_call(event.call)), file=sys.stderr)
    finally:
        await spinner.stop()
    print()
    print(f"{DIM}{stats_line(agent, cache=True)}{RESET}", file=sys.stderr)


# ---------------------------------------------------------- line-mode REPL


def print_event(event: object, markdown: Markdown) -> None:
    """Print one agent event to the terminal with the shared styling."""
    cols = shutil.get_terminal_size().columns
    if isinstance(event, TextDelta):
        for line in markdown.feed(event.text):
            print(line)
    elif isinstance(event, ReasoningDelta):
        # Thoughts stream to stderr in the thought tone (stdout stays clean).
        print(f"{THOUGHT}{event.text}{RESET}", file=sys.stderr, end="")
    elif isinstance(event, ToolStarted):
        print("\n".join(format_tool_call(event.call)))
    elif isinstance(event, ToolFinished):
        for line in format_tool_result(event.result, cols):
            print(line)
        print()  # breathing room before the model's next words
    elif isinstance(event, Compacted):
        print(f"{DIM}… context compacted ({len(event.summary)}-char summary){RESET}")
    elif isinstance(event, Error):
        print(f"{RED}error: {event.message}{RESET}", file=sys.stderr)


async def line_repl(agent: Agent) -> None:
    print(f"{BOLD}manivelle{RESET} {DIM}model={agent.provider.model} base={agent.provider.base_url} cwd={agent.cwd}{RESET}")
    print(f"{DIM}session: {agent.session.path}{RESET}")
    print(f"{DIM}{HELP}{RESET}")
    import readline  # noqa: F401  # native arrow-key prompt history in input()

    while True:
        try:
            text = input(f"\n{BOLD}{PROMPT}❯{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text.startswith("/"):
            if not run_command(agent, print, text):
                return
            continue
        print()  # blank line after the instruction
        spinner = Spinner()
        await spinner.start()
        markdown = Markdown()
        try:
            async for event in agent.chat(text):
                await spinner.stop()
                print_event(event, markdown)
        except (ProviderError, OSError) as exc:
            print(f"{RED}error: {exc}{RESET}", file=sys.stderr)
        except KeyboardInterrupt:
            print(f"\n{DIM}(interrupted){RESET}")
        finally:
            await spinner.stop()
            for line in markdown.flush():
                print(line)
        print()
        print(f"{DIM}{stats_line(agent, cache=True)}{RESET}")


async def repl(agent: Agent, banner_flavor: str = banner.BANNER_DEFAULT) -> None:
    """Full-screen TUI on a terminal, plain line mode when piped."""
    if sys.stdout.isatty():
        await fullscreen_repl(agent, banner_flavor)
    else:
        await line_repl(agent)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    agent = make_agent(args, cfg)
    try:
        if args.prompt:
            asyncio.run(run_prompt(agent, args.prompt))
        else:
            asyncio.run(repl(agent, resolve_banner(args, cfg)))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()