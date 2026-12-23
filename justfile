check:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace
    uv run --directory python/omni-worker ruff check .
    uv run --directory python/omni-worker ruff format --check .
    uv run --directory python/omni-worker mypy src
    uv run --directory python/omni-worker pytest
    npm --prefix web run typecheck
    npm --prefix web run build

build:
    npm --prefix web ci
    npm --prefix web run build
    cargo build --workspace --release
    uv sync --directory python/omni-worker --python 3.12

dev:
    python scripts/dev.py

smoke:
    python scripts/smoke.py
