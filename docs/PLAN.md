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
- [x] `inswapper_128.onnx` in download manifest (official insightface release, SHA256 pinned) — downloaded with user approval
- [x] `core/source_faces.py`: photo → largest face → ArcFace embedding once (CPU); `NoFaceFoundError`, `ImageReadError`
- [x] `core/swapper.py`: inswapper on CoreML MLProgram/GPU, latent cached per source, ROI-only paste-back with precomputed soft mask
- [x] Pipeline swap stage (works on a copy; detection auto-enabled), timings in overlay
- [x] UI: "Load face…" + thumbnail, "Swap" toggle, source path persisted; model load failures reported once per model, non-fatal
- [x] Tests: paste-back geometry, fake swapper pipeline/UI, real swap identity check on sample photo (marked `models`)
- [x] Baseline measured (camera, 1 face): 13.5 fps processed, swap 65 ms, detect 10 ms (see D18)
- [x] Visual check by user: swap works, no visible seams; overlay 12.8 fps, swap 66 ms, detect 11 ms, latency 112 ms

## M4 — Performance ≥25 FPS @720p
- [x] `scripts/benchmark.py` (synthetic moving face or camera, warm-up, p50/p95 per stage)
- [x] Profile baseline; confirm CoreML is really used per session (D18, D23)
- [x] Smaller detector input (320) + detection in ROIs around tracked faces (D23)
- [x] Tracking with stable ids + One Euro landmark smoothing; full-frame scan every 10 frames
  (replaces "detect every N frames": ROI detection is cheap enough for every frame)
- [x] ROI-only paste-back (M3), own alignment without scikit-image (D21)
- [x] Compare CoreML options vs CPU EP per model; pick best (D18, D20, D23)
- [x] inswapper: FP16 model built locally (56 ms) (D20); async re-paste tried and rejected (D22)
- [x] Frame-exact pipelined swap (detect N+1 ‖ swap N), elliptical mask, swap-model adapters (D24)
- [x] Performance modes in the UI: Low latency (GPU) / Smooth (GPU + Neural Engine) (D25)
- [x] Model selector in the UI (models whose files exist)
- [x] Face-outline blend mask from 106 landmarks; mask shape selector (outline/oval) (D26, D27, D28)
- [x] FP16 quality equals FP32 (identity 0.852 vs 0.851, pixel diff ≤ 1) (D20)
- [x] Target revised: ≥25 FPS is not reachable with inswapper on M3 Pro without temporal tricks
  (D22, D25): 17 fps / ~90 ms (low latency) or ~23.5 fps / ~175 ms (smooth). Accepted after a
  visual check on the camera (2026-12-03).

## M5 — Mouth mask
- [x] Mouth region from 106-point landmarks (only computed when enabled) (D29)
- [x] Blend original mouth over swapped face; size + edge blur settings
- [x] Sliders in UI; tests for mask geometry
- [x] Visual check on the camera while talking (2026-12-03)

## M6 — Multiple sources
- [x] Source gallery (thumbnails), add/remove, click to select (D30)
- [x] Hotkeys 1–9 to switch source instantly (embeddings precomputed)
- [x] Original / Swapped toggle (button + hotkey 0)
- [x] Visual check: gallery, hotkeys, restore after restart (2026-12-03)

## M7 — Enhancement (GFPGAN / CodeFormer ONNX)
- [x] Choose model(s), add to manifest — **ask before downloading** (GPEN-BFR-256, GFPGAN 1.4)
- [x] `core/enhancer.py`: enhance face ROI only, toggle, blend strength (D31)
- [x] Enhancement timing in overlay; measure FPS impact (D31 table)
- [x] Missing models: the app asks (file, source, size, license) and downloads with progress (D32)
- [x] Visual check: enhancer quality/strength, FPS, download dialog

## M8 — Virtual camera
- [x] `output/virtual_cam.py`: pyvirtualcam sink on its own thread, BGR (no conversion needed), fixed FPS
- [x] Detect missing OBS Virtual Camera → clear message with install/enable steps
- [x] Verify in a call app (user): FaceTime ✓; WhatsApp for Mac shows black — not supported (D39)

## M9 — Recording
- [x] `output/recorder.py`: mp4 (H.264 libx264 + AAC mic sound via PyAV) on its own thread, bounded buffer (D40)
- [x] Record button, output folder, file naming, correct FPS/timestamps (capture-time pts, A/V sync)
- [x] Verify playback in QuickTime (user: sound present, lips in sync)

## M10 — Polish
- [x] `AppConfig` persisted to JSON between runs (load on start, save on change/exit) (D41)
- [x] Error handling pass: no camera, no permission, no model, no face, OBS missing, recording errors
- [x] UI polish: layout, tooltips, status bar, shortcuts help (? button, R = record)
- [x] Dark theme with an electric-blue accent by default; View → Appearance (D43)
- [x] README: install, models, permissions, usage, troubleshooting, license/consent

## M11 — Weaker Macs
- [x] Detect the Mac (chip, memory); rough requirements next to modes and enhancers (D44)
- [x] "Light" mode: Low latency capped at an even 15 fps, default on base chips (D44)
- [x] Self-measurement of the swap speed on each Mac; hints show expected FPS (D45)

## M12 — Packaging
- [x] `FaceSwap Live.app` + `.dmg` via PyInstaller, models downloaded on first start (D46)
- [x] Logs to ~/Library/Logs, Help menu: models / log folders, app icon

## M13 — Swap quality
- [x] HyperSwap 256 swap model, faster and sharper than inswapper; the default (D48)
- [x] HyperSwap 1b and 1c as optional models to compare (D48)
- [x] "Hands in front" occlusion mask (XSeg on the GPU) (D48)
- [x] "Face shape (AI)" mask from face parsing (BiSeNet on the Neural Engine) (D48)
- [x] "Match color": swapped face takes the camera face's colors (D48)
- [x] Speed hints per swap model and for the AI masks (D48)
- [x] Download chooser: tick models, advice per model, ★ recommended set (D49)
- [x] Visual check by the user (live camera)

## M14 — Voice changer
- [x] Pitch + timbre shift (own phase vocoder, 43 ms) → BlackHole virtual microphone (D50)
- [x] Voice row: Change voice, Pitch, Timbre, Test (3 s record → play changed)
- [x] Recording takes the changed voice while it runs, in sync
- [x] Help → Voice and Camera for Calls… (OBS + BlackHole setup)
- [x] Offer to install BlackHole / OBS when missing, after consent (SHA256, admin prompt) (D51)
- [x] Level meter next to "Change voice"; BlackHole output volume forced to 100 % (D52)
- [x] WhatsApp/FaceTime silence fixed: opposite-phase 2nd channel + Mic Mode Standard (D53)
- [ ] Check FaceTime with "Safari / FaceTime" and Chrome with "Chrome, Zoom, Discord"
- [ ] Check by the user: Test button, then a real call with BlackHole as the microphone
- [x] Next milestone: a specific person's voice → M15

## M15 — AI voice (RVC)
- [x] Spike: RVC v2 on onnxruntime (ContentVec + RMVPE + voice), quality and speed measured (D54)
- [x] Streaming like RVC's real-time mode: context, pitch cache, index, loudness, SOLA (D54)
- [x] ContentVec on the CoreML GPU with a fixed window + compile cache; ~125 ms per 0.25 s block
- [x] Effect chooser (Pitch / Timbre | AI voices), Similarity, Test = the live algorithm
- [x] "Add voice…": .pth / .zip (+ .index) → ONNX, mandatory consent, credit
- [x] "Get a free voice (Tsukuyomi-chan)" with the author's credit
- [x] "Sync lips": the virtual camera waits for the voice (~0.48 s)
- [x] Check by the user: Test with an AI voice, then a real call (voice + Sync lips) with the swap on
- [x] Measure FPS of the face swap while the AI voice runs: 12.6 fps with it vs 15.2 without
  (synthetic, HyperSwap + occlusion); voice block p95 229 of 250 ms, so the block stays 0.25 s
- [x] Fixes after real calls: voice import in a child process (D57), Similarity keeps consonants
  (RVC protect), onnxruntime pools don't spin + "can't keep up" warning (D58)

## M16 — Real-time picture: speed and quality
- [x] Color match and paste-back in OpenCV (4.1 → 0.55 ms, 1.7 → 0.37 ms per face): +12-16 % fps (D59)
- [x] Cubic paste-back + "Sharpen" slider (unsharp mask, ~0.15 ms) (D59)
- [x] "Combine": photos of the same person averaged into one identity (D59)
- [x] Tried and rejected: CoreML FastPrediction (−2 fps in the full pipeline) (D59)
- [x] "Keep my eyes" (eyes mask from the 106 landmarks) (D60)
- [x] One-time "add light" hint when the camera itself is slow (D60)
- [x] Tried and rejected: Poisson blend (no visible gain, 7.4 ms per face) (D60)
- [x] Scouted and measured: AlphaFace 256 (same likeness, 6x slower) and identity weight (no gain) (D61)
- [x] Visual check by the user: Sharpen 0 vs 30 %, Combine with 3-5 photos, Keep my eyes

## M17 — Maintenance: cache and release build
- [x] Compiled-model cache pruned on start: stale, unused 30 days, LRU over 10 GB (D62)
- [ ] New .app / .dmg build with M16 + M17
- [ ] Check in the built app: AI voice import (spawned process), cache cleanup in the log

## Known issues
- `opencv-python` (full) is used, not headless: insightface 2.1 depends on it (D9).
- Environment baseline (2026-12-03): Python 3.11.8, numpy 2.4.6, opencv 5.1.0, onnxruntime 1.32.0,
  insightface 2.1, PySide6 6.12.1, pyvirtualcam 0.15.0. OBS Studio not installed yet (needed in M8).
- Camera 0 (FaceTime HD) measured headless: 1280x720 @ 29.9 fps, passthrough pipeline +0.12 ms,
  stop 17 ms. Opening the camera takes ~1.5 s (AVFoundation).
- M2 headless on FaceTime camera: 30 fps captured / 29.9 processed, detect p50 11.3 ms (p95 13.6),
  detector load 4.5 s (CoreML compile) in background.
- M3 baseline (FaceTime camera, 1 face): process 13.5 fps (camera 30), swap p50 65 ms, detect 10 ms,
  capture->processed 93 ms. inswapper FP32 on CoreML GPU is the bottleneck → M4.
- M4 synthetic benchmark (`scripts/benchmark.py`, 1 face, 1280x720@30): low latency 17.0 fps,
  latency p50 87 ms; smooth (`--ane-worker --detector gpu`) 23.5 fps, presenter delay ~180 ms.
- ~~insightface `FaceAnalysis` creates CoreML sessions for every model in buffalo_l before ignoring
  them~~ — fixed in M10: det_10g loads directly via `model_zoo.get_model` (1.8 s → 0.05-0.6 s, D42).
- All face alignment (live frames and source photos) is `core/align.py`; the scikit-image
  FutureWarning from insightface's `estimate_norm` is gone (D21).
- OpenCV prints a harmless "out device of bound" line to stderr when probing; it bypasses
  `cv2.utils.logging` (native AVFoundation backend output).
- M7 live (user, 720p, Enhance Off → GPEN 256 → GFPGAN 1.4): Smooth ~21 → ~12 → ~6 fps; Low
  latency ~17–18 fps with Off. GPEN (~70 ms on the ANE) is the ceiling; strength costs nothing.
  "Fast" enhance on every 2nd frame looked choppy live and was dropped (D36). Oval is the default
  mask (D34); outline forehead capped (D37).
