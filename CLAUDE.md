# FaceSwap Live

Desktop app (macOS, Apple Silicon) that replaces the user's face in the live MacBook webcam feed
with a face from a photo, in real time. Output goes to an on-screen preview, a virtual camera
(OBS Virtual Camera via pyvirtualcam) and optionally an mp4 file.

**Current stage:** see the first unchecked milestone in @docs/PLAN.md.

## Communication
- Talk to the user in **Ukrainian**. Code, comments, identifiers, file names, docs and commit messages in **English**.
- User is an intermediate Python dev: briefly explain key decisions, skip the obvious.

## Stack
Python **3.11 only** (insightface breaks on newer) · `uv` + `pyproject.toml` · PySide6 · OpenCV + numpy ·
insightface (`buffalo_l` FaceAnalysis) · `inswapper_128.onnx` · onnxruntime with
`["CoreMLExecutionProvider", "CPUExecutionProvider"]` · optional GFPGAN/CodeFormer ONNX ·
pyvirtualcam · PyAV + sounddevice (recording D40, voice changer D50) · AI voice: RVC v2 on
onnxruntime, PyTorch only to convert voices on import, faiss-cpu for voice indexes (D54) · ruff, pytest, mypy · PyInstaller (dev only: .app, D46). Propose before changing anything in the stack.

## Commands
```bash
uv sync                                   # create .venv and install deps (incl. dev group)
uv run python -m faceswap                 # run the app (entry: src/faceswap/app.py)
uv run pytest -q                          # tests
uv run ruff format . && uv run ruff check --fix .   # format + lint
uv run mypy src                           # type check
uv run python scripts/download_models.py  # fetch models into models/ (ASK USER FIRST)
uv run python scripts/check_env.py        # verify onnxruntime providers / CoreML (M0)
uv run python scripts/build_app.py         # dist/FaceSwap Live.app + .dmg (D46)
```
Slash commands: `/run`, `/check`, `/next`, `/perf`, `/progress`. Subagents: `code-reviewer`,
`perf-optimizer`, `macos-debugger`.

## Architecture map
Details: @docs/ARCHITECTURE.md. Decision log: @docs/DECISIONS.md.

```
src/faceswap/
  app.py        entry point: builds config, core pipeline, Qt window
  config.py     single AppConfig dataclass, JSON load/save
  core/         NO Qt imports. capture, detector, tracker, swapper, enhancer, mouth_mask,
                source_faces, pipeline (processing thread), frame_slot (latest-frame handoff)
  output/       virtual_cam, recorder (sinks fed by the pipeline)
  ui/           PySide6 only: main_window, widgets, Qt bridge to core
  utils/        fps meter, stage timers, image helpers
scripts/        download_models.py (SHA256-verified), check_env.py, benchmark tools
models/         ONNX models, gitignored
tests/          pytest, runs headless (no camera, no window, no models unless marked)
```
Threads: **capture** → latest-frame slot → **processing** → result slot → **UI** (Qt main) and
**output** (vcam/recorder). Stale frames are dropped, never queued.

## Code conventions
- Type hints everywhere (public APIs fully annotated); `from __future__ import annotations`.
- ruff is the formatter and linter (config in `pyproject.toml`); a hook runs it after every Edit/Write.
- Names: `snake_case` modules/functions, `PascalCase` classes, `UPPER_CASE` constants.
- Frames are `np.ndarray` uint8, shape `(H, W, 3)`, **BGR**, C-contiguous, unless a name says
  otherwise (`rgb`, `_small`, `_crop`). Convert to RGB only at the edges (Qt, pyvirtualcam).
- **No business logic in UI classes.** UI reads/writes `AppConfig` and calls core methods; core
  never imports `PySide6`. Everything in `core/` must be testable without a window.
- No per-frame work that can be done once (source embeddings, model sessions, masks of fixed size).
- No unbounded queues. Avoid per-frame allocations of full-size buffers in hot paths.
- Errors: raise specific exceptions in core (`CameraError`, `ModelNotFoundError`, ...); UI turns
  them into human-readable messages.
- Logging via `logging` (module-level `logger = logging.getLogger(__name__)`), no `print` in src.

## Workflow rules
1. One milestone at a time. Before a large change: show a short plan and wait for "ок".
2. Small steps. After each step: run it (`/check`, and the app when relevant) and verify.
3. If a result can only be checked visually (window, camera), tell the user exactly what to look
   at and wait for feedback.
4. When there are real trade-offs, list options briefly and recommend one; log it in `docs/DECISIONS.md`.
5. At the end of a milestone: update `docs/PLAN.md` checkboxes, then commit
   (conventional style: `feat:`, `fix:`, `perf:`, `docs:`, `chore:`, `test:`).
   The user is the sole author: **no `Co-Authored-By` or any AI attribution lines** in commit
   messages or PR descriptions.
6. Don't invent library APIs. Verify with `uv run python -c "import x; help(x.y)"` or docs.

## macOS / Apple Silicon specifics
- onnxruntime CoreML EP: verify with `onnxruntime.get_available_providers()`; after creating a
  session check `session.get_providers()` — CoreML can silently fall back to CPU for some ops/models.
  First CoreML session creation can be slow (model compilation); measure warm timings only.
- Camera: use `cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)`. If frames never arrive / open fails,
  the app running it (Terminal, iTerm, PyCharm) lacks permission:
  System Settings → Privacy & Security → Camera → enable that app, then restart it.
- Qt widgets must only be touched from the main thread; core threads talk to UI via a Qt signal bridge.
- Virtual camera needs OBS Studio installed and its virtual camera started once (system extension
  approved). If missing → clear message, app keeps working.
- insightface **2.1** (API differs from 0.7.x tutorials — read the installed code, see D10).
  `FaceAnalysis` auto-downloads `buffalo_l` unless `name` is an existing directory: check files in
  `models/` first, pass the directory path, raise `ModelNotFoundError` instead of downloading.

## Hard rules
- **Never download models (or any large file) without explicit user confirmation.** First state:
  file name, source URL, size.
- Never commit `models/`, `*.onnx`, `.venv/`, recordings, user config.
- Never delete files the user didn't ask to delete. Never `rm -rf`, never `git push --force`.
- Don't read `.env` or secret files.
- Only use faces of the user or of people who consented; inswapper is non-commercial license.
