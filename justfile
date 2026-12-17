# Development tasks for manivelle.
#
# Everything runs through uv, which resolves the lockfile and keeps the dev
# tools available; no activation or manual venv setup is needed. Run `just` on
# its own to list the available commands.

# `--extra dev` pulls in pytest and ruff; plain `uv run` would drop them.
uv := "uv run --extra dev"
# Sources the linter and formatter look at.
sources := "src tests examples"

# Show the available commands.
default:
    @just --list

# Lint the sources (rules live in pyproject.toml; this passes today).
lint:
    {{ uv }} ruff check {{ sources }}

# Rewrite fixable lint violations, then format the sources.
fix:
    {{ uv }} ruff check --fix {{ sources }}
    {{ uv }} ruff format {{ sources }}

# Run the unit tests; extra arguments go to pytest, e.g. `just test -k tui`.
test *ARGS:
    {{ uv }} pytest {{ ARGS }}

# Lint, then test: the full local check.
check: lint test

# Install the project and its dev dependencies into .venv.
install:
    uv sync --extra dev

# Remove build and tool caches.
clean:
    rm -rf .pytest_cache .ruff_cache dist
    find . -name __pycache__ -type d -not -path "./.venv/*" -exec rm -rf {} +
