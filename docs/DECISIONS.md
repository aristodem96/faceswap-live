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

### D20. inswapper FP16, converted locally (2026-12-03)
`scripts/convert_fp16.py` builds `models/inswapper_128_fp16.onnx` (278 MB) from the downloaded FP32
model with `onnxruntime.transformers.float16.convert_float_to_float16(keep_io_types=True)` — no
download, I/O stays float32. CoreML MLProgram/GPU: 56 ms vs 66 ms (FP32). Quality: ArcFace identity
to the source 0.852 (FP16) vs 0.851 (FP32), max pixel diff 1/255. On the Neural Engine all ops are
placed on the ANE but it takes 120 ms → GPU. The emap (`buff2fs`) is read by name, not position.
FP32 stays the fallback (warning in the log).

### D21. Own face alignment (Umeyama) instead of insightface/scikit-image (2026-12-03)
`core/align.py` reimplements `face_align.estimate_norm` (same ArcFace template, Umeyama least
squares) in numpy: matches insightface within 1e-4 px (test), removes the scikit-image
`SimilarityTransform.estimate` FutureWarning (removed in skimage 2.2) and per-frame object overhead.

### D22. Asynchronous swap: generate off the frame path, re-paste with the current geometry (2026-12-03) — REJECTED, see D24
Even FP16 inswapper (56 ms) caps an inline pipeline at ~14 fps. Option A (chosen by the user): a swap
worker thread generates swapped 128×128 crops from the newest aligned crops; every frame pastes the
latest crop of each track using that frame's alignment matrix. Head motion is followed at camera
fps; only expression lags (~100 ms p50). New tracks / new source are generated inline once so the
real face never shows. Results are keyed by track id and source identity. `swap_mode: "sync"` in the
config keeps the old behaviour for comparison. Synthetic benchmark: 14 → 30 fps, latency 90 → 15 ms.
A second worker on the ANE (planned option) is not used: the ANE now runs the detector (D23), and
sharing it would bring back the queueing problem.
**Rejected after the user's visual test:** with motion the face visibly slid, expressions lagged
and square edges showed. The re-paste only updates position/scale/roll; yaw, perspective,
expression and the background inside the crop stay ~100 ms old. Deep-Live-Cam ships the same
idea as an optional single-face mode with the same caveat; its default is per-frame sync.

### D23. Detector on the Neural Engine at 320, ROI detection around tracked faces (2026-12-03)
With the swap worker on the GPU, GPU detection (10 ms alone) waited behind 56 ms generations:
45 ms p50 / 64 ms p95 → 20 fps. Measured under swap load (det_10g):
| Variant | p50 | landmark diff vs GPU 640 full frame |
|---|---|---|
| GPU 640 full frame | 45 ms | — |
| ANE 640 full frame | 38 ms | — |
| CPU 320 / 256 full frame | 19 / 12 ms | 3.9 / 4.4 px |
| ANE 320 full frame | 11.5 ms | 3.9 px |
| ANE 320, ROI 1.6–2.0× face box | 10.7 ms | 1.8–1.9 px |
→ ANE (MLProgram, CPUAndNeuralEngine), det_size 320, detect in a 1.8× ROI around each tracked face,
full-frame scan when nothing is tracked and every 10 frames (new faces appear within ~0.3 s).
Config field renamed `det_size` → `detector_input_size` so old saved 640 values are ignored.
insightface 2.1 already builds a static-shape SCRFD session for CoreML (1 partition; the raw
dynamic model has 4 partitions / 11 CPU nodes) — the Deep-Live-Cam "Shape/Gather fold" trick is
not needed here. Raw inference @320: GPU 3.2 ms, ANE 10 ms; the rest is Python pre/post.
"Detect every N frames" was not needed: ROI detection every frame fits the budget and gives
fresh landmarks for every pasted frame.

### D24. Frame-exact pipelined swap, elliptical mask, swap-model adapters (2026-12-03)
Every output frame is swapped from itself. Parallelism comes from pipelining instead: the pipeline
thread detects/tracks/aligns frame N+1 while a swap worker generates + pastes frame N
(`core/job_pool.LatestJobPool`: one pending job, newest wins, nothing queues). Results publish in
capture order. Synthetic benchmark: 17 fps, ~88 ms latency (sync M3 path: 14 fps).
Mask: soft ellipse in aligned-crop space (brows→chin, cheek→cheek, σ=6 px @128) instead of the
eroded square — keeps the target's own hairline, ears and background; idea from Deep-Live-Cam
(`_fast_paste_back`). Models: `Swapper` is an adapter (crop_size, align, source_latent, generate);
`core/swap_models.SWAP_MODELS` lists selectable models, offered only if their files exist.
Research (2026-12): Deep-Live-Cam reports >20 fps on M3 Max with inswapper (27 ms; 40-core GPU vs
our 18-core → our 56 ms is in line); their CoreML Pad fix is already in ORT 1.32 (1 partition).

### D25. Performance modes: low latency (GPU) vs smooth (GPU + Neural Engine) (2026-12-03)
Throughput of inswapper FP16 (swaps/s): 1 GPU 18.3; 2 GPU sessions/threads 18.5–18.8 (GPU
saturated); GPU + ANE 26.3; 2 GPU + ANE 27.5. With two workers of different speed (56 vs 120 ms)
frames finish out of order, so a `Presenter` publishes each at capture + D (D = p90 latency +
3 ms, adaptive) — in order and evenly paced. Benchmark (synthetic, 1 face):
| Mode | Detector | Output | Picture delay |
|---|---|---|---|
| low_latency: GPU worker | ANE | 17.0 fps | ~90 ms |
| smooth: GPU + ANE workers | GPU | 23.5 fps | ~180 ms |
| smooth with CPU detector | CPU | 23.2 fps | ~170 ms |
The app does not delay audio: ~175 ms video delay is a visible lip-sync offset in calls, ~90 ms is
within the usual tolerance. → user choice in the UI ("Mode"), default low_latency.

### D26. Blend mask from the 106-point face outline; selectable mask shape (2026-12-03)
User report: with the oval mask the ears "floated" — its feathered edge crossed the ears, mixing
the real ear with generated skin. The oval lives in aligned space and cannot know where a given
person's ears are (worse with yaw). Now the mask is the convex hull of the `2d106det` jaw contour
(points 0-32; index order: see D27) + eyebrows raised by 0.5 × brow→chin distance, feathered
INSIDE only (erode, blur σ = k/6), so it is 0 on the outline. Landmarks: 1.6 ms GPU / 2.4 ms ANE,
smoothed per track with One Euro; the mask is built in crop space (128×128) per face.
Identity transfer (ArcFace similarity to source, 5 sample faces) vs mask:
| Mask | mean | note |
|---|---|---|
| square (M3) | 0.90 | covers ears/hair/background corners |
| oval 48×58 | 0.82 | edge crosses ears |
| outline, forehead +0.25, feather 0.10 | 0.69 | |
| outline, forehead +0.5, feather 0.05 | ~0.75 | chosen |
| outline, forehead +0.65, feather 0.04 | 0.78 | reaches into hair on people with hairstyles |
A tighter mask keeps more of the target's own face shape (jaw, cheeks) → lower ArcFace score; the
visual result looks natural. User choice in the UI: Face outline (default) / Oval / Square.
inswapper does not transfer hair; "Square" only widens the area (forehead, hairline).

### D27. Outline mask fix: 2d106det chin is point 0, not 16 (2026-12-03)
User report: with the outline mask the sides of the face "shimmer" when turning the head. Analysis
of a recorded clip (`scripts/record_clip.py` → offline replay of cached pipeline intermediates):
- landmark jitter is small (contour ~1 px @128 crop, smoothing changes it little), generated-face
  temporal change is not above the real face's, and the colour step at the seam is ~2/255. Colour
  transfer (LAB mean/std or mean shift), crop-space landmark smoothing and wider feather did not
  improve it measurably (wider feather lowers identity).
- The real cause: `CHIN = 16` assumed a temple → chin → temple contour order. In `2d106det` the
  contour is ordered 0 = chin, 1/17 = temples, 9-16 and 2-8 down the left side, 25-32 and 18-24
  down the right side (`JAW_PATH`). Point 16 is on the jaw side, so "up" (chin → brows) was tilted
  ~35° and the raised forehead was pushed sideways: the mask covered background next to the head
  (garland lights), which inswapper re-renders blurred and differently each frame → shimmer, worst
  on the far side when the head is turned.
Fix: `CHIN = 0`, forehead raise stays 0.5 × brow→chin (≈ hairline). On the clip (100 frames),
ArcFace similarity to source: 0.761 → 0.801 (frontal 0.80 → 0.83, yaw 0.73 → 0.77); the mask is
now symmetric and stays on the head. Regression test with points in the real index order.

### D28. Square mask removed (2026-12-03)
User report: the "Square" mask (M3) makes the ears half-transparent. It covers almost the whole
128×128 aligned crop, whose soft edge always runs across the ears, so that cannot be tuned away.
Tried a "wide outline" instead (outline sides, forehead raised 0.8-1.0 × brow→chin): ArcFace
0.817-0.824 vs 0.802 for the outline, but a visible seam across the scalp on head turns
(generated vs real skin/stubble). Not worth an option. Square removed (user agreed); masks are
Face outline (default) and Oval. A saved `"square"` in an old config falls back to outline.

### D29. Mouth mask: cut the lips out of the face blend mask (2026-12-03)
Goal: keep the user's real mouth (lips, teeth, tongue) so speech looks natural; inswapper renders
the mouth interior blurred. Options: (a) paste the original mouth ROI over the swapped frame in a
second pass (Deep-Live-Cam style); (b) multiply the face blend mask by (1 − mouth) in crop space.
Chose (b): same result (the original pixels show through), no extra full-ROI blend, ~0.02 ms per
face, and the mouth edge is feathered together with the face. Geometry: outer lip contour of
2d106det (`OUTER_LIPS`, indices checked on real frames: corners 52/61), scaled around its center by
"size" (default 130 %), Gaussian edge centered on the contour, width "edge" (default 15 % of the
mouth width). Works with both face masks (the oval then also needs landmarks). Off by default; the
UI has "Keep my mouth" + Size/Edge sliders, applied live.

### D30. Source gallery, hotkeys and the Original/Swapped toggle (2026-12-03)
- `core.source_gallery.SourceGallery` (no Qt) holds the loaded SourceFaces in order and the
  selection; each already has its embedding, so switching is a settings reference swap (the
  inswapper latent, one 512×512 matmul, is recomputed on the first frame after a switch).
- Config: `source_paths` (gallery order) + `source_path` (selected). An old config with only
  `source_path` becomes a one-face gallery; photos that no longer exist are dropped on startup.
- Photos load sequentially in one background thread per "Add faces…" batch (order kept). A user
  batch selects each added face and shows failures in one dialog; the startup batch restores the
  saved selection and only reports in the status bar.
- The old "Swap" checkbox became a two-segment switch [ Original | Swapped ] (`ui/swap_switch.py`;
  the highlighted half is the current state — a single toggle button whose label showed the state
  read like an action and confused the user). "Original" turns the swap
  off for the whole output (preview and, from M8, the virtual camera): the point is to show the
  real face in a call. Keys: 1-9 select a face AND switch to Swapped; 0 toggles. Space was not
  used: it would also press the focused button.
