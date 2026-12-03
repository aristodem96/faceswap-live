# Decisions

Format: **Decision** — why — alternatives considered. Newest at the bottom.

### D1. Python 3.11, managed by uv (2026-12-03)
Pinned `>=3.11,<3.12`. — insightface and its compiled deps are unreliable on newer Pythons;
3.11.8 is already installed locally. — Alternatives: 3.12 (risky with insightface), conda/miniforge
(heavier, user prefers uv).

### D2. Core threads use `threading`, not `QThread` (2026-12-03)
— Keeps `core/` free of Qt and testable headless; heavy work (onnxruntime, OpenCV) releases the GIL.
A thin `ui/bridge.py` turns core callbacks into Qt signals. — Alternative: QThread workers (tighter Qt
integration, but couples core to Qt).

### D3. Single-slot "latest frame" handoff instead of queues (2026-12-03)
— Minimal latency: stale frames are overwritten, memory is bounded by design. — Alternative:
`queue.Queue(maxsize=1)` with drop-oldest (more code paths for the same effect, easy to misuse).

### D4. Overlay (FPS/latency, debug boxes) drawn in the UI layer (2026-12-03)
— Virtual camera and recordings stay clean; overlay costs nothing for the outputs. — Alternative:
drawing on the frame with OpenCV (simpler, but leaks into outputs).

### D5. Models never auto-downloaded (2026-12-03)
`scripts/download_models.py` with a SHA256 manifest, run only after user confirmation; code checks
files exist before constructing insightface objects (FaceAnalysis would otherwise auto-download
`buffalo_l`). — Alternative: rely on insightface auto-download (unverified, silent, against project rules).

### D6. Config file in `~/Library/Application Support/FaceSwapLive/config.json` (2026-12-03)
— Standard macOS location, not inside the repo (never committed). — Alternative: `./config.json` in
the project (simpler, but easy to commit by accident).

### D7. Slash command `/progress` instead of `/status` (2026-12-03)
— `/status` is a built-in Claude Code command; a project command with the same name would shadow it.

### D8. Repo files in English, chat in Ukrainian (2026-12-03)
— Per project rules: code/comments/commits in English; docs follow the same rule for consistency.

### D9. `opencv-python` instead of `opencv-python-headless` (2026-12-03)
— insightface 2.1 hard-depends on `opencv-python`; installing both puts two copies into the same
`cv2` package (known conflict). On macOS the full wheel uses Cocoa for highgui, not a bundled Qt, so
it doesn't clash with PySide6. We never call `cv2.imshow`. — Alternative: uv dependency override to
swap in headless (fragile, fights the upstream metadata).

### D10. insightface 2.1 (not 0.7.x) — notes for M2/M3 (2026-12-03)
uv resolved insightface 2.1 (prebuilt, no local compile). Differences found by reading the installed code:
- `FaceAnalysis(name=..., root=..., allowed_modules=..., providers=...)`: if `name` is an existing
  directory it is used directly and `ensure_available()` (auto-download) is **not** called → pass
  `models/buffalo_l` as a path (implements D5).
- Default providers: `insightface.model_zoo.get_default_providers()` → CoreML + CPU fallback.
  With CoreML first, FaceAnalysis uses a fixed (static) detector input size, because dynamic SCRFD
  shapes are unsafe on CoreML.
- New: model-package manifests, signed `MODEL.LICENSE` verification, liveness addons, a CoreML cache.
  No license file → public non-commercial terms.
- `INSwapper.get(img, target_face, source_face, paste_back=True)` and `emap` are unchanged.
- CoreML computes in reduced precision: on a test conv model the max relative diff vs CPU is ~5e-4
  (FP16-level). Check visual quality of the swap on CoreML vs CPU in M4.

### D11. mypy in strict mode for `src/` (2026-12-03)
— Cheap to keep from day one, catches threading/Optional bugs early. Third-party libs without stubs
(cv2, insightface, onnxruntime, pyvirtualcam) are `ignore_missing_imports`. Scripts/tests are not
type-checked strictly.

### D12. Camera names from `system_profiler`, ordered by unique ID like OpenCV (2026-12-03)
— OpenCV's AVFoundation backend sorts devices by `uniqueID` (its binary references
`devicesWithMediaType:`, `sortedArrayUsingComparator:`, `uniqueID`), so indices do NOT follow the
system_profiler order. First version mapped by system_profiler order → user saw FaceTime and
iPhone swapped. Fix: sort system_profiler entries by `spcamera_unique-id`; if any entry lacks it,
fall back to `probe_cameras()` (unnamed). Instant and doesn't wake Continuity cameras (probing
took ~5 s). — Alternatives: pyobjc AVFoundation enumeration (exact, new dependency); Qt
`QMediaDevices` (names, ordering vs OpenCV not guaranteed). Revisit if a mismatch shows up again.

### D13. Camera permission via AVFoundation status (ctypes) + prompt on the main thread (2026-12-03)
— OpenCV can only show the macOS permission prompt when the camera is opened on the main thread
("can not spin main run loop from other thread"). We query `authorizationStatusForMediaType:` via
ctypes (no new dependency): Denied/Restricted → message with the fix; NotDetermined → open camera
0 on the main thread to trigger the prompt; Authorized → enumerate in background.
`QCameraPermission` was rejected: for a non-bundled Python process it reported Granted while
AVFoundation said NotDetermined. — Alternative: pyobjc (cleaner API, extra dependency).

### D14. Detector: CoreML, one det_size (640), background load (2026-12-03)
Measured on a 1280x720 frame (insightface sample photo, 6 faces), p50:
CoreML 640 = 11.2 ms; insightface default det_size (runs 128 AND 640 per frame) = 13.7 ms;
CPU 640 = 66.4 ms; CPU 320 = 19.0 ms. CoreML session init ≈ 4 s → the detector is a `LazyModel`
loaded in a background thread at app start and shared across sessions; frames pass through with
a "Loading face detector…" status meanwhile. SCRFD resizes internally, so no separate downscale
step is needed. — Alternatives: CPU 320 (fast init, worse small-face recall), loading on Start
(4 s frozen preview). det_size / interval tuning revisited in M4.

### D15. Model checksums pinned on first download (2026-12-03)
InsightFace publishes no checksums. `buffalo_l.zip` SHA256 was computed on the first (approved)
download and pinned in `scripts/download_models.py`; later downloads must match. — Alternative:
no verification (silent corruption / tampering risk).

### D16. Non-camera errors are non-fatal in the UI (2026-12-03)
`CameraError` stops the session; model errors (`ModelNotFoundError`, `ModelLoadError`) show a
message, switch the feature off and keep the preview running.

### D17. No "Detect faces" switch — detection runs when something needs faces (2026-12-03)
User feedback: two checkboxes ("Detect faces" + "Show faces") were confusing. Detection is an
internal stage; `core.pipeline.pipeline_settings(config)` enables it when a consumer is on —
the "Show faces" debug view now, the swap from M3 on. The detector still preloads at app start.
On a detector error "Show faces" is unchecked and disabled for this run only (config unchanged).

### D18. inswapper on CoreML MLProgram + GPU, own ROI paste-back (2026-12-03)
Measured per face (inswapper_128 FP32, M3 Pro), p50:
| Provider / options | time | max diff vs CPU (0-255) |
|---|---|---|
| CPU EP | 732 ms | — |
| CoreML NeuralNetwork, ALL | 91 ms | 5.8 |
| CoreML MLProgram, ALL or CPUAndGPU | **66 ms** | 0.0 |
| CoreML MLProgram, CPUAndNeuralEngine / CPUOnly | 298 ms | 0.0 |
With MLProgram the whole graph runs on CoreML (1 partition); `SpecializationStrategy` and
`AllowLowPrecisionAccumulationOnGPU` change nothing. The FP32 model does not use the Neural Engine.
→ use MLProgram + CPUAndGPU. 66 ms caps the pipeline at ~14 fps with one face — M4 must attack it
(FP16 model for the ANE, pipelining). Paste-back: insightface's `INSwapper.get()` recomputes the
latent per call and does several full-frame warps/erode/blur; ours warps a precomputed 128×128 soft
mask into the face ROI only (~3 ms). Identity check on the sample photo: ArcFace similarity to the
source 0.84–0.95 after swap (≈0 before).

### D19. Model load failures reach the UI via LazyModel done-callbacks (2026-12-03)
Found by a UI test: when a model failed before Start, the pipeline never touched it (stage
disabled), so the user saw no message. `LazyModel.add_done_callback` → `model_failed` signal →
one message per model + affected controls disabled for this run (config untouched).
ArcFace for source photos runs on CPU (once per photo; avoids another CoreML compile).
