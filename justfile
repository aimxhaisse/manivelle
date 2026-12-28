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
    just ci-lint

# Lint GitHub Actions workflows with zizmor.
ci-lint:
    uvx --from zizmor==1.33.1 zizmor .github/workflows/*.yml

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

# Run checks and build/validate release artifacts without publishing them.
release-build:
    just check
    rm -rf dist
    uv build
    uvx --from twine==7.0.0 twine check dist/*

# Locally set the version, commit, validate, tag, and push; CI publishes via OIDC.
release tag:
    #!/usr/bin/env bash
    set -euo pipefail

    tag="{{tag}}"
    status="$(git status --porcelain)"
    if [[ -n "$status" ]]; then
        echo "error: commit or stash all changes before releasing" >&2
        exit 1
    fi
    if [[ "$(git branch --show-current)" != "main" ]]; then
        echo "error: releases must run from main" >&2
        exit 1
    fi
    if ! git check-ref-format "refs/tags/$tag"; then
        echo "error: invalid git tag: $tag" >&2
        exit 1
    fi
    if [[ "$tag" != v* || "$tag" == "v" ]]; then
        echo "error: release tag must be v followed by a version" >&2
        exit 1
    fi
    version="${tag#v}"
    if git show-ref --verify --quiet "refs/tags/$tag"; then
        echo "error: local tag already exists: $tag" >&2
        exit 1
    fi
    remote_tag="$(git ls-remote --tags origin "refs/tags/$tag")"
    if [[ -n "$remote_tag" ]]; then
        echo "error: remote tag already exists: $tag" >&2
        exit 1
    fi

    uv version "$version" --no-sync
    if ! git diff --quiet -- pyproject.toml uv.lock; then
        git add pyproject.toml uv.lock
        git commit -m "feat: release $tag"
    fi

    just release-build
    git tag -a "$tag" -m "$tag" HEAD
    git push origin main
    git push origin "refs/tags/$tag"
