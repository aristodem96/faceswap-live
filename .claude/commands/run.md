---
description: Launch the FaceSwap Live app and report startup problems
argument-hint: "[extra CLI args]"
allowed-tools: Bash(uv run *), Bash(uv sync), Read, Grep
---

Launch the app for the user to look at.

1. If `.venv/` is missing, run `uv sync` first.
2. Run in the background so the session is not blocked:
   `uv run python -m faceswap $ARGUMENTS`
3. Watch the first ~10 seconds of output. Report in Ukrainian, briefly:
   - started OK, or the exact error + likely cause;
   - which onnxruntime providers were actually used (if logged);
   - for camera failures, remind where to grant access:
     System Settings → Privacy & Security → Camera → the terminal / IDE app, then restart it.
4. Tell the user exactly what to check visually in the window (relevant to the current milestone
   in `docs/PLAN.md`) and wait for their feedback. Do not claim visual results you cannot see.
