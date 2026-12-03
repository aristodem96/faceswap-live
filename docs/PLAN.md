# Plan

One milestone at a time. Each milestone ends with: run + verify → update this file → commit.
Target: ≥25 FPS at 720p without enhancement (M3 Pro).

## M0 — Project scaffolding & environment
- [x] Claude Code structure: `CLAUDE.md`, `.claude/` (settings, hook, commands, agents)
- [x] `docs/` (PLAN, ARCHITECTURE, DECISIONS), `.gitignore`, `README.md`, git init
- [x] `pyproject.toml` (Python `>=3.11,<3.12`, src layout, ruff/mypy/pytest config), `.python-version`
- [x] `uv sync` with runtime deps (PySide6, opencv-python, numpy, insightface, onnxruntime, pyvirtualcam) and dev group (ruff, mypy, pytest)
- [x] Package skeleton `src/faceswap/` (`__init__`, `__main__`, `app.py`, `config.py` with JSON load/save) + tests
- [x] `scripts/check_env.py`: Python version, arch (arm64), package versions, AVFoundation backend, CoreML provider runs a test model
- [x] `/check` passes (ruff, mypy strict, pytest)

## M1 — Live camera window
- [x] `core/frame_slot.py`: thread-safe latest-frame slot (overwrite, seq id, wait for new) + tests
- [x] `core/capture.py`: capture thread on AVFoundation, 1280×720 request, actual size/FPS read back, clean stop; `CameraError` with permission hint
- [x] Camera enumeration: names from `system_profiler` (instant), probing as fallback (D12)
- [x] Camera permission check via AVFoundation status + main-thread prompt (D13)
- [x] `utils/fps.py`: rolling FPS meter + stage timer + tests
- [x] `core/pipeline.py` (passthrough) + `core/session.py` (capture + pipeline wiring)
- [x] `ui/main_window.py`: preview widget (QImage BGR888, no copies), camera combo, Start/Stop
- [x] Qt bridge: core → UI via coalesced signal, UI never blocks on core
- [x] FPS overlay (camera / process / display FPS, capture→display latency)
- [x] Headless tests: fake camera end-to-end, offscreen UI (start/stop/errors/permissions)
- [x] Visual check by user: smooth preview, correct camera names, camera switch, clean close

## M2 — Face detection
- [x] `scripts/download_models.py` with SHA256 manifest (buffalo_l pinned) — downloaded with user approval
- [x] `core/models.py`: models dir, `require_files` → `ModelNotFoundError`, `LazyModel` (background load)
- [x] `core/detector.py`: FaceAnalysis detection-only, single det_size 640, CoreML, no auto-download
- [x] `core/pipeline.py`: detect stage with timing, runtime `PipelineSettings`, errors reported once
- [x] Debug view "Show faces": bboxes + 5 kps + score (preview only), detect ms + faces count in overlay; detection runs only when needed (D17)
- [x] Verified providers: detection runs on CoreML (11 ms @720p vs 66 ms CPU)
- [x] Tests: fake detector pipeline/UI tests; real detector on insightface sample photo (marked `models`)
- [x] Visual check by user: box + landmarks follow the face, FPS / detect ms in overlay

## M3 — Face swap (single source)
- [ ] Add `inswapper_128.onnx` to download manifest — **ask before downloading** (source, size, license)
- [ ] `core/source_faces.py`: load photo → detect → embedding computed once; "no face found" error
- [ ] `core/swapper.py`: inswapper wrapper (source latent cached), paste-back
- [ ] UI: load source photo, toggle swap on/off
- [ ] Visual check by user; record baseline FPS + stage timings in Known issues / DECISIONS

## M4 — Performance ≥25 FPS @720p
- [ ] `scripts/benchmark.py` (camera or video file, warm-up, p50/p95 per stage)
- [ ] Profile baseline; confirm CoreML is really used per session (node partitioning)
- [ ] Detection on downscaled copy; configurable det size
- [ ] Detect every N frames + tracking/kps smoothing between detections
- [ ] ROI-only paste-back, buffer reuse, minimize color conversions/copies
- [ ] Compare CoreML options vs CPU EP per model; pick best
- [ ] Check CoreML reduced precision (FP16) doesn't visibly degrade swap quality vs CPU (see D10)
- [ ] Reach ≥25 FPS (document numbers in DECISIONS)

## M5 — Mouth mask
- [ ] Mouth region from 106-point landmarks (only computed when enabled)
- [ ] Blend original mouth over swapped face; size + edge blur settings
- [ ] Sliders in UI; tests for mask geometry

## M6 — Multiple sources
- [ ] Source gallery (thumbnails), add/remove, click to select
- [ ] Hotkeys 1–9 to switch source instantly (embeddings precomputed)
- [ ] Original / Swapped toggle (button + hotkey)

## M7 — Enhancement (GFPGAN / CodeFormer ONNX)
- [ ] Choose model(s), add to manifest — **ask before downloading**
- [ ] `core/enhancer.py`: enhance face ROI only, toggle, blend strength
- [ ] Enhancement timing in overlay; measure FPS impact

## M8 — Virtual camera
- [ ] `output/virtual_cam.py`: pyvirtualcam sink on its own thread, RGB conversion, fixed FPS
- [ ] Detect missing OBS Virtual Camera → clear message with install/enable steps
- [ ] Verify in Zoom / Google Meet / Discord (user)

## M9 — Recording
- [ ] `output/recorder.py`: mp4 via `cv2.VideoWriter` on its own thread, bounded buffer
- [ ] Record button, output folder, file naming, correct FPS/timestamps
- [ ] Verify playback in QuickTime

## M10 — Polish
- [ ] `AppConfig` persisted to JSON between runs (load on start, save on change/exit)
- [ ] Error handling pass: no camera, no permission, no model, no face, OBS missing
- [ ] UI polish: layout, tooltips, status bar, shortcuts help
- [ ] README: install, models, permissions, usage, troubleshooting, license/consent

## Known issues
- `opencv-python` (full) is used, not headless: insightface 2.1 depends on it (D9).
- Environment baseline (2026-12-03): Python 3.11.8, numpy 2.4.6, opencv 5.1.0, onnxruntime 1.32.0,
  insightface 2.1, PySide6 6.12.1, pyvirtualcam 0.15.0. OBS Studio not installed yet (needed in M8).
- Camera 0 (FaceTime HD) measured headless: 1280x720 @ 29.9 fps, passthrough pipeline +0.12 ms,
  stop 17 ms. Opening the camera takes ~1.5 s (AVFoundation).
- M2 headless on FaceTime camera: 30 fps captured / 29.9 processed, detect p50 11.3 ms (p95 13.6),
  detector load 4.5 s (CoreML compile) in background.
- OpenCV prints a harmless "out device of bound" line to stderr when probing; it bypasses
  `cv2.utils.logging` (native AVFoundation backend output).
