---
description: Short project status - done, next, known issues
allowed-tools: Read, Grep, Glob, Bash(git status), Bash(git log *)
---

Give a short project status in Ukrainian (max ~15 lines). Named `/progress` because `/status` is a
built-in Claude Code command.

Sources: `docs/PLAN.md` (checkboxes, "Known issues" section), `git log --oneline -10`, `git status`.

Format:
- **Зроблено:** completed milestones (one line each) + last 3 commits.
- **Зараз:** current milestone and its progress (x/y items).
- **Далі:** next 1–3 unchecked items.
- **Відомі проблеми:** from PLAN.md "Known issues" + uncommitted changes, if any.
