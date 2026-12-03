#!/usr/bin/env bash
# PostToolUse hook (Edit|Write): run `ruff format` + `ruff check --fix` on the edited .py file.
# Input: hook JSON on stdin; edited path is .tool_input.file_path (always absolute).
# Exit 0 = ok/skip. Exit 2 = remaining lint errors are shown to Claude (tool already ran).
set -uo pipefail

file_path="$(jq -r '.tool_input.file_path // empty' 2>/dev/null)"

[[ -z "$file_path" || "$file_path" != *.py || ! -f "$file_path" ]] && exit 0

project_dir="${CLAUDE_PROJECT_DIR:-$(pwd)}"

# Prefer the project's ruff (pinned in the dev group); fall back to a global one; else skip quietly.
if [[ -x "$project_dir/.venv/bin/ruff" ]]; then
  ruff="$project_dir/.venv/bin/ruff"
elif command -v ruff >/dev/null 2>&1; then
  ruff="$(command -v ruff)"
else
  exit 0
fi

cd "$project_dir" || exit 0

"$ruff" format --quiet "$file_path" >/dev/null 2>&1

if ! output="$("$ruff" check --fix --quiet "$file_path" 2>&1)"; then
  echo "ruff found issues it could not auto-fix in $file_path:" >&2
  echo "$output" >&2
  exit 2
fi
exit 0
