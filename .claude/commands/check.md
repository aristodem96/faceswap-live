---
description: Run ruff (format check + lint), mypy and pytest; short report
allowed-tools: Bash(uv run *), Bash(uv sync), Read, Grep, Glob
---

Run the project quality gate and give a short report in Ukrainian.

Run each step even if a previous one fails:
1. `uv run ruff format --check .`
2. `uv run ruff check .`
3. `uv run mypy src` (skip with a note if mypy is not installed)
4. `uv run pytest -q`

Report as a compact table: step · status (✅/❌) · counts (files, errors, tests passed/failed/skipped).
For each failure: file:line and a one-line cause. Propose fixes, but do **not** apply them unless
the failures are trivial formatting/lint auto-fixes — for anything else ask first.
