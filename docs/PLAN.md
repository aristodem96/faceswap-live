# Plan

One milestone at a time. Each milestone ends with: run + verify → update this file → commit.
Target: ≥25 FPS at 720p without enhancement (M3 Pro).

## M0 — Project scaffolding & environment
- [x] Claude Code structure: `CLAUDE.md`, `.claude/` (settings, hook, commands, agents)
- [x] `docs/` (PLAN, ARCHITECTURE, DECISIONS), `.gitignore`, `README.md`, git init
- [ ] `pyproject.toml` (Python `>=3.11,<3.12`, src layout, ruff/mypy/pytest config), `.python-version`
- [ ] `uv sync` with runtime deps (PySide6, opencv-python, numpy, insightface, onnxruntime, pyvirtualcam) and dev group (ruff, mypy, pytest)
- [ ] Package skeleton `src/faceswap/` (`__init__`, `__main__`, `app.py`, `config.py` stub) + smoke test
- [ ] `scripts/check_env.py`: Python version, arch (arm64), package versions, onnxruntime providers include `CoreMLExecutionProvider`
- [ ] `/check` passes

## M1 — Live camera window
- [ ] `core/frame_slot.py`: thread-safe latest-frame slot (overwrite, seq id, wait for new) + tests
- [ ] `core/capture.py`: capture thread on AVFoundation, 1280×720 request, actual size/FPS read back, clean stop; `CameraError` with permission hint
- [ ] Camera enumeration (probe indices; names via `system_profiler SPCameraDataType` if feasible)
- [ ] `utils/fps.py`: rolling FPS meter + stage timer + tests
- [ ] `ui/main_window.py`: preview widget (QImage from BGR without extra copies), camera combo, Start/Stop
- [ ] Qt bridge: core → UI via signal, UI never blocks on core
- [ ] FPS overlay (capture FPS, display FPS)
- [ ] Visual check by user: smooth preview, camera switch, no lag growth

## M2 — Face detection
- [ ] `scripts/download_models.py` with SHA256 manifest (buffalo_l first) — **ask before downloading**
- [ ] `core/detector.py`: FaceAnalysis wrapper, `allowed_modules`, providers, no auto-download (`ModelNotFoundError`)
- [ ] `core/pipeline.py`: processing thread between capture slot and result slot; per-stage timings
- [ ] Debug overlay: bboxes + 5 kps; detection ms in overlay
- [ ] Verify which providers detection sessions actually use
- [ ] Tests with a static image (marked `models`, skipped if models absent)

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
- _none yet_
