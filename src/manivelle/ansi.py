"""ANSI styling constants for the plain terminal (print mode, line REPL).

The full-screen TUI doesn't need these — Textual and Rich own its styling.
This is the line-mode palette, nothing more.
"""

BOLD, RESET = "\033[1m", "\033[0m"
DIM = "\033[38;5;242m"  # soft gray
RED = "\033[31m"
PROMPT = "\033[1;38;5;45m"  # bright cyan ❯
