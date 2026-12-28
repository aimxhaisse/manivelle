"""Command-line interface: argument parsing, agent assembly, print mode,
and the line-mode REPL (the full-screen TUI lives in tui.py).

The two plain modes share their text with the TUI through `display`, so
neither one imports Textual: it is loaded only in `repl` and `choose_session`,
where there is actually a screen to draw on.

Contents: `build_parser` and `make_agent` (flags, config file, env vars,
and plugin discovery combined into a ready `Agent` — precedence is CLI flag
> env var > config file > default), `resolve_session` for which conversation
a run picks up (`--session`, `--resume`, `--continue`, or new),
`print_session_log` for echoing a restored session in line mode,
`run_prompt` for one-shot print mode (raw markdown on stdout so pipes stay
clean, notices on stderr), and `line_repl` for the fallback REPL used when
stdout is piped — one line per call, no transcript to open there. `main` is
the console-script entry point.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .agent import DEFAULT_SYSTEM, Agent
from .ansi import BOLD, DIM, PROMPT, RED, RESET
from .bootstrap import Bootstrap
from .display import (
    HELP,
    Spinner,
    details_of,
    format_call,
    format_retry,
    is_error_result,
    print_sessions,
    result_lines,
    resume_latest,
    run_command,
    sandbox_note,
    stats_text,
)
from .plugins import discover, load_plugin
from .provider import OpenAIProvider, ProviderError
from .retry import RetryPolicy
from .session import Session, SessionError, SessionInfo, latest_session, list_sessions
from .types import (
    Compacted,
    Error,
    ReasoningDelta,
    RetryScheduled,
    TextDelta,
    ToolError,
    ToolFinished,
    ToolStarted,
)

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
    parser.add_argument(
        "--session", type=Path, metavar="FILE", help="continue a session file (.json, or an older .jsonl log)"
    )
    parser.add_argument("--continue", action="store_true", dest="continue_", help="continue the most recent session")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="",  # `--resume` with no value: choose from the stored sessions
        default=None,
        metavar="ID",
        help="resume a session by id prefix, or choose from a menu when given no id",
    )
    parser.add_argument("--list", action="store_true", dest="list_sessions", help="list stored sessions and exit")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="override the system prompt")
    parser.add_argument(
        "--sandbox",
        dest="sandbox",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run the whole process under bubblewrap, re-execing into it (default: on Linux where bwrap is installed)",
    )
    parser.add_argument(
        "--retry",
        dest="retry_enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="retry transient model failures and empty responses (default: on)",
    )
    parser.add_argument("--max-retries", type=int, default=None, help="maximum retries per model request")
    parser.add_argument("--retry-base-delay", type=float, default=None, help="initial retry delay in seconds")
    parser.add_argument("--retry-max-delay", type=float, default=None, help="maximum retry delay in seconds")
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


def resolve_flag(args: argparse.Namespace, cfg: dict[str, Any], name: str, env_var: str, default: bool) -> bool:
    """A three-state flag (CLI > env > config > default).

    `argparse.BooleanOptionalAction` yields `True`/`False` for an explicit flag
    and `None` for none, which is what makes "the user said --no-sandbox"
    distinguishable from "the user said nothing".
    """
    given = getattr(args, name)
    if given is not None:
        return bool(given)
    if (from_env := os.environ.get(env_var)) is not None:
        return from_env.strip().lower() not in ("0", "false", "no", "")
    return bool(cfg.get(name, default))


def resolve_retry(args: argparse.Namespace, cfg: dict[str, Any]) -> RetryPolicy:
    """Resolve retry settings with the same precedence as other options."""
    settings = cfg.get("retry", {})
    if isinstance(settings, bool):
        settings = {"enabled": settings}
    if not isinstance(settings, dict):
        settings = {}

    enabled = getattr(args, "retry_enabled", None)
    if enabled is None:
        from_env = os.environ.get("MANIVELLE_RETRY")
        if from_env is not None:
            enabled = from_env.strip().lower() not in ("0", "false", "no", "")
        else:
            enabled = bool(settings.get("enabled", True))

    def number(name: str, env_var: str, key: str, default: int | float) -> int | float:
        value = getattr(args, name, None)
        if value is not None:
            return value
        from_env = os.environ.get(env_var)
        raw = from_env if from_env is not None else settings.get(key, default)
        try:
            return type(default)(raw)
        except (TypeError, ValueError):
            sys.exit(f"manivelle: invalid {env_var if from_env is not None else key}: {raw!r}")

    try:
        return RetryPolicy(
            enabled=bool(enabled),
            max_retries=int(number("max_retries", "MANIVELLE_MAX_RETRIES", "max_retries", 3)),
            base_delay=float(number("retry_base_delay", "MANIVELLE_RETRY_BASE_DELAY", "base_delay", 2.0)),
            max_delay=float(number("retry_max_delay", "MANIVELLE_RETRY_MAX_DELAY", "max_delay", 60.0)),
        )
    except ValueError as exc:
        sys.exit(f"manivelle: invalid retry settings: {exc}")


def sessions_dir() -> Path:
    """Where this project keeps its session documents."""
    return Path.cwd() / ".manivelle" / "sessions"


def resolve_session(args: argparse.Namespace, agent: Agent) -> Session:
    """Which session the run picks up: `--session` > `--resume` > `--continue` > new.

    The agent exists already, because the model identity is what gets stamped
    into the document; `--resume` swaps the session it carries for the stored
    one and picks up its accounting (see `Agent.resume`). An id-less `--resume`
    is settled by the picker in `main` before the run starts.
    """
    directory = sessions_dir()
    if args.resume:
        return agent.resume(args.resume)  # an id: found in this project's sessions
    if args.session:
        return agent.adopt_session(Session.open(args.session))
    if args.continue_:
        latest = latest_session(directory)
        if latest is None:
            sys.exit(f"manivelle: --continue but no sessions found in {directory}")
        return agent.adopt_session(latest)
    return agent.adopt_session(Session.create(directory))


def make_agent(args: argparse.Namespace, cfg: dict[str, Any] | None = None) -> Agent:
    cfg = load_config(args.config) if cfg is None else cfg
    agent = Agent(
        resolve_provider(args, cfg),
        session=Session.create(sessions_dir()),  # replaced below unless this run continues one
        system=args.system,
        context_window=cfg.get("context_window", 400_000),
        compact_at=cfg.get("compact_at", 0.85),
        compact_keep=cfg.get("compact_keep", 6),
        sandbox=resolve_flag(args, cfg, "sandbox", "MANIVELLE_SANDBOX", True),
        retry=resolve_retry(args, cfg),
    )
    resolve_session(args, agent)
    for extension in args.extension:
        load_plugin(agent, extension)
    discover(agent, Path.cwd())
    return agent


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
                print(f"⚙ {event.call.name} {format_call(event.call)}".rstrip(), file=sys.stderr)
            elif isinstance(event, (RetryScheduled, Error)):
                print_event(event)
    finally:
        await spinner.stop()
    print()
    print(f"{DIM}{stats_text(agent, plain=True)}{RESET}", file=sys.stderr)


def print_event(event: object, tools: dict[str, Any] | None = None) -> None:
    """Print one agent event: the answer on stdout, everything else around it.

    A call is its head — the account the model wrote — with the arguments it was
    given under it, as in the TUI. Line mode has no transcript to open a block
    in, so a good output stays in the log; a failed one is worth reading at once.
    """
    if isinstance(event, TextDelta):
        sys.stdout.write(event.text)
    elif isinstance(event, ReasoningDelta):
        print(f"{DIM}{event.text}{RESET}", file=sys.stderr, end="")
    elif isinstance(event, ToolStarted):
        head = format_call(event.call)
        print(f"⚙ {event.call.name}{f' {head}' if head else ''}")
        for line in details_of(event.call, tools or {}):
            print(f"{DIM}{line}{RESET}")
    elif isinstance(event, ToolFinished) and is_error_result(event.result):
        for line in result_lines(event.result):
            print(line)
    elif isinstance(event, Compacted):
        print(f"{DIM}… context compacted{RESET}")
    elif isinstance(event, RetryScheduled):
        print(f"{DIM}{format_retry(event)}{RESET}", file=sys.stderr)
    elif isinstance(event, Error):
        print(f"{RED}error: {event.message}{RESET}", file=sys.stderr)


def print_session_log(agent: Agent) -> None:
    """Echo a session's log plainly (line mode has no transcript widget)."""
    for entry in agent.session.entries:
        message = entry.message
        role = message.get("role")
        if role == "user":
            print(f"{BOLD}{PROMPT}❯{RESET} {message.get('content') or ''}")
        elif role == "tool":
            print(f"{DIM}{message.get('content') or ''}{RESET}")
        elif message.get("content"):
            print(message["content"])
    print()


def resume_session(agent: Agent, needle: str) -> Session | None:
    """Switch to a stored session from the line REPL and show what came with it.

    Returns the session it switched to, or None when there was none to switch to
    (an unknown id) — the caller's cue to take the new conversation's prompts as
    its history.
    """
    try:
        session = agent.resume(needle) if needle else resume_latest(agent)
    except (SessionError, OSError) as exc:
        print(f"{RED}error: {exc}{RESET}", file=sys.stderr)
        return None
    print_session_log(agent)  # the conversation first, the notice below it (as in the TUI)
    print(f"{DIM}resumed {session.id[:12]}: {session.title()} ({len(session.entries)} entries){RESET}")
    return session


async def line_repl(agent: Agent) -> None:
    sandbox = sandbox_note(agent)
    mode = f" {sandbox}" if sandbox else ""
    print(
        f"{BOLD}manivelle{RESET} {DIM}model={agent.provider.model} base={agent.provider.base_url} "
        f"cwd={agent.cwd}{mode}{RESET}"
    )
    print(f"{DIM}session: {agent.session.id[:12]} · {agent.session.path}{RESET}")
    if agent.session.entries:
        print_session_log(agent)  # a restored session shows what it already holds
    print(f"{DIM}{HELP}{RESET}")
    import readline  # noqa: F401  # native arrow-key prompt history in input()

    def remember(text: str) -> None:
        """Add a prompt to the recall buffer (readline's own, so up/down work in `input`)."""
        readline.add_history(text)

    def forget() -> None:
        """Empty the recall buffer (a fresh or resumed session has its own)."""
        readline.clear_history()

    async def emit(line: str) -> None:
        print(line)

    while True:
        try:
            text = input(f"\n{BOLD}{PROMPT}❯{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text.startswith("/"):
            command = text.partition(" ")[0]
            if command in ("/exit", "/quit"):
                return
            if command == "/resume":  # the one command that shows a conversation
                if resume_session(agent, text.partition(" ")[2].strip()) is not None:
                    forget()  # another conversation: its prompts, not this one's
                    for prompt in agent.prompts():
                        remember(prompt)
                continue
            if command == "/new":  # a fresh conversation: the old prompts go with it
                if not await run_command(agent, emit, text):
                    return
                forget()
                continue
            if not await run_command(agent, emit, text):
                return
            continue
        remember(text)
        print()  # blank line after the instruction
        spinner = Spinner()
        await spinner.start()
        try:
            async for event in agent.chat(text):
                await spinner.stop()
                print_event(event, agent.tools)
        except (ProviderError, OSError) as exc:
            print(f"{RED}error: {exc}{RESET}", file=sys.stderr)
        except KeyboardInterrupt:
            print(f"\n{DIM}(interrupted){RESET}")
        finally:
            await spinner.stop()
        print()
        print(f"{DIM}{stats_text(agent, plain=True)}{RESET}")


async def repl(agent: Agent) -> None:
    """Full-screen TUI on a terminal, plain line mode when piped."""
    if sys.stdout.isatty():
        from .tui import fullscreen_repl  # textual only where there is a screen to fill

        await fullscreen_repl(agent)
    else:
        await line_repl(agent)


def pick_for(args: argparse.Namespace, directory: Path) -> SessionInfo | None:
    """The session `--resume` (with no id) should pick up, or None when it names one.

    The menu needs a terminal; with stdout piped, the list is printed and an id
    is read instead, so the choice works in a script too. Cancelling means "the
    most recent one" — what `--continue` does.
    """
    if args.resume is None or args.resume.strip():  # nothing to choose, or an id was given
        return None
    infos = list_sessions(directory)
    if not infos:
        sys.exit(f"manivelle: --resume but no sessions found in {directory}")
    return choose_session(infos) or infos[0]  # cancelled: the most recent one


def choose_session(infos: list[SessionInfo]) -> SessionInfo | None:
    """The picker for `--resume` without an id: a menu on a terminal, the list when piped."""
    if not sys.stdout.isatty():
        print_sessions(sessions_dir())
        try:
            answer = input(f"{DIM}resume which id (enter = latest)?{RESET} ").strip()
        except EOFError:  # nothing to read: take the most recent one
            return infos[0]
        for info in infos:  # an exact id, a prefix, or nothing at all
            if not answer or info.id.startswith(answer):
                return info
        sys.exit(f"manivelle: no session matching {answer!r}")
    from .tui import pick_session  # textual only where a menu can be drawn

    return asyncio.run(pick_session(infos))


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    directory = sessions_dir()
    if args.list_sessions:
        print_sessions(directory)
        return
    # Before anything reads the API key: an unsandboxed process never holds it.
    # `reexec` replaces this process on success, so nothing below runs until we
    # are inside; if it returns, the sandbox was unavailable and we say so.
    bootstrap = Bootstrap(Path.cwd(), enabled=bool(args.sandbox))
    bootstrap.reexec()
    if reason := bootstrap.downgrade_reason():
        print(f"{DIM}running unsandboxed: {reason}{RESET}", file=sys.stderr)
    cfg = load_config(args.config)
    try:
        agent = make_agent(args, cfg)
    except ToolError as exc:  # a plugin or tool that is not shaped right
        sys.exit(f"manivelle: {exc}")
    if args.resume is not None and not args.resume.strip():  # no id: ask which one
        chosen = pick_for(args, directory)
        agent.resume(chosen.id)  # the same road as `--resume <id>`: adopt and repair
    try:
        if args.prompt:
            asyncio.run(run_prompt(agent, args.prompt))
        else:
            asyncio.run(repl(agent))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
