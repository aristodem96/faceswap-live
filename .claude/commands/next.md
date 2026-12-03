---
description: Pick the next unchecked task from docs/PLAN.md, show a plan, wait for approval
allowed-tools: Read, Grep, Glob, Bash(git status), Bash(git log *)
---

1. Read `docs/PLAN.md`. Find the first milestone that has unchecked `- [ ]` items, and the first
   unchecked item in it. Also skim `docs/ARCHITECTURE.md` and `docs/DECISIONS.md` for constraints.
2. Check `git status` for uncommitted work that might belong to the previous task — mention it.
3. Present in Ukrainian:
   - the task (milestone + item);
   - a numbered implementation plan: files to create/change, key functions/classes, how it will be
     verified (tests, `/check`, what the user must look at visually);
   - any trade-off with options + your recommendation;
   - anything that needs downloading (file, source URL, size) — downloads need explicit approval.
4. **Stop and wait** for the user's "ок" (or corrections). Do not write code in this command.
