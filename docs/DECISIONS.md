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
Since D32 the app can download too, but only after the user clicks "Download" in a dialog that
names the file, source, size and license.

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

### D31. Face enhancer: GPEN-BFR-256 / GFPGAN 1.4, separate stage on the Neural Engine (2026-12-03)
Models (user's choice; ONNX exports from facefusion-assets models-3.0.0): GPEN-BFR-256 (76 MB,
256 px) and GFPGAN 1.4 (340 MB, 512 px). CodeFormer and GPEN-512 not taken (slower, CodeFormer
alters identity more). Both: FFHQ 5-point alignment, RGB [-1, 1]. The old GPEN export lists all
weights as graph inputs; they are removed in memory at load so ORT treats them as constants.
- Applied after paste-back on an FFHQ crop of the swapped frame, blended only inside the swap mask
  (ears/hair/background and a kept mouth untouched) × "strength" (default 70 %): enhancers pull
  the face toward a generic one (ArcFace to source: swap 0.82, GPEN 0.77, GFPGAN 0.73 at 100 %).
- CoreML: GFPGAN is one partition (115 ms GPU, 610 ms ANE). GPEN splits into 13 partitions
  (6-D reshapes in upfirdn2d, ConvTranspose with dynamic weights): ~50 ms GPU, 58 ms ANE; graph
  surgery would save ≤10 ms (profiled), not done.
- GPEN on the ANE runs concurrently with inswapper on the GPU almost without slowing either
  (17.6 + 16.3 /s). So with an ANE enhancer it is a separate pipeline stage (own worker) and the
  detector moves ANE → GPU; with a GPU enhancer it runs right after the swap in the same worker
  (a separate stage there only adds contention: GFPGAN 4.7 → 3.4 fps). GPU vs ANE output differs
  by ≤ 1/255.

| Low latency mode, 1 face, synthetic 720p | fps | latency p50 |
|---|---|---|
| no enhancer | 17.1 | 90 ms |
| GPEN on GPU, after the swap | 8.6 | 149 ms |
| GPEN on the Neural Engine, own stage (used) | 14.3 | 214 ms |
| GFPGAN on GPU, after the swap | 4.7 | 244 ms |

Enhancement is off by default; it is a quality option (recording, still-ish scenes), not for
lip-synced calls.

### D32. In-app model download with explicit consent (2026-12-03)
User request: when a model is missing the app should say so and download it. The manifest and the
SHA256-verified installer moved from the script to `core/model_catalog.py` (the script is a thin
CLI now). On startup, missing required models (buffalo_l, inswapper) → a dialog lists file,
source URL, size and license; nothing is fetched until "Download" is clicked; progress dialog with
Cancel; after download the FP16 inswapper is built locally and models are reloaded. Enhancers not
yet downloaded are listed as "GPEN 256 (download 76 MB)" and ask the same way when selected.
Declining keeps the previous behaviour (clear error, app keeps working).

### D33. Serialize insightface imports in loader threads (2026-12-03)
Bug found by a smoke start: the detector and the landmarks model load in parallel threads and both
import insightface submodules; Python's import machinery raised `_DeadlockError` at random, so a
model failed to load. `core.models.import_insightface()` imports them under one lock before any
loader uses insightface (a no-op once imported).

### D34. Oval is the default blend mask (2026-12-03)
User test with the mouth mask and GPEN on: "Face outline" leaves a visible cut along the jaw
against the neck and keeps the user's own face shape, so the swap reads weaker; the oval looks
better. Oval is now the default and listed first; the outline stays as an option. Existing user
configs keep their saved choice.

Enhancer cost confirmed by the user (Low latency, 720p): Off ~21 fps, GPEN 256 ~12–13 fps,
GFPGAN 1.4 ~6 fps. Strength is free (blend only, ~1.9 ms per face at any value). Advice in the
UI: GPEN or Off for live calls, GFPGAN for recordings.

### D35. GPEN takes the Neural Engine in Smooth mode too (2026-12-03)
Smooth + GPEN ran GPEN on the GPU right after the swap (user: 11.8 fps, 268 ms; swap 64 +
enhance 50 ms in series). Now, as in Low latency, GPEN runs as its own stage on the ANE, the ANE
swap worker is dropped (`ModelHub.swap_units`) and the detector moves to the GPU, so with GPEN both
modes share one layout. Live result in Low latency + GPEN: 12.5 fps, 266 ms. The ceiling is GPEN
itself (~75 ms per frame on the ANE under load); GFPGAN stays on the GPU in series.

### D36. Speeding up the enhancer: tried, nothing kept (2026-12-03)
User asked to try making GPEN faster before committing M7. GPEN on the ANE, synthetic benchmark,
app closed:

| Detector with GPEN on ANE | fps  | latency p50 |
|---------------------------|------|-------------|
| GPU (kept)                | 14.2 | 217 ms      |
| CPU                       | 9.6  | 309 ms (CPU parts of CoreML partitions starve; GPEN 99 ms) |
| ANE                       | 11.2 | 221 ms (shares the ANE with GPEN; GPEN 89 ms) |

"Fast" enhance: run the model on every 2nd frame per face and add its last correction
(enhanced − input in the FFHQ-aligned crop) in between. Numbers looked good (GPEN 14.3 → 15.9 fps,
215 → 150 ms; GFPGAN 4.7 → 7.3 fps), but live the user saw it as worse, "frame by frame": the
output alternates real and approximated enhancement and the stage time alternates 70 / 2 ms, so
frames arrive unevenly. **Rejected and removed.** The limit stays GPEN itself (~70 ms per frame on
the ANE); for calls the advice is Enhance Off, enhancers are for recordings.

### D37. Outline mask: forehead capped by a large ellipse (2026-12-03)
User: with "Face outline" the swapped forehead sticks out at the top. Cause: the forehead part of
the outline is the brows raised by 0.5 × (brows − chin), i.e. up to the hairline, joined by a
convex hull into a wide flat top; it covered the hair and, with the head turned, ran past the far
temple onto the background (confirmed by drawing both masks on insightface's t1.jpg). Fix: the
outline mask is multiplied (min) by `swapper.forehead_limit`, a soft ellipse in crop space (center
64,80 @128, axes 46×62, top at y=18 vs the oval's 24). It is never tighter than the oval mask, so
the jaw/cheek part of the outline is unchanged and only the forehead corners go. A first try that
switched to the ellipse only above the eyes left a visible kink at the far temple; one ellipse
gives a smooth edge. Also `MASK_SHAPES` now lists oval first, so an unknown saved shape falls back
to oval (the default since D34).

### D38. Virtual camera: fixed 30 fps, newest frame re-sent, fed from the result callback (2026-12-03)
`output/virtual_cam.VirtualCamSink` wraps `pyvirtualcam.Camera(fmt=BGR)` (pyvirtualcam 0.15 takes
BGR, no conversion in our code) on its own thread. The swap delivers 12-23 fps with jitter; call
apps expect a steady stream, so the sink sends at 30 fps and repeats the newest frame until a newer
one arrives (black before the first one). Hand-off is a `LatestSlot`: stale frames replaced, never
queued. Frames are fed from the window's `on_result` callback (pipeline thread) rather than from
`LiveSession`, so the "Virtual camera" checkbox can switch the sink on/off mid-session without a
restart; the sink lives only while a session runs. Only the clean processed image is sent (overlay
and face boxes are painted by the preview widget). A missing / busy OBS Virtual Camera raises
`VirtualCamError` with steps; the app keeps running and unticks the box. OBS Studio 33.0.3 was
installed via Homebrew with the user's permission (2026-12-03).

### D39. WhatsApp for Mac cannot use the OBS Virtual Camera (2026-12-03)
User test: FaceTime shows the virtual camera picture; WhatsApp for Mac lists "OBS Virtual Camera"
but the self-view stays black. Our side verified: an AVFoundation client (OpenCV) reads live
swapped frames from the device (1920x1080, OBS scales). Cause, per a Sep 2026 report
(github.com/kortexa-ai/aicamera/issues/71): WhatsApp for Mac (Catalyst) fails on camera
extensions that publish `32BGRA` source formats — which is what OBS publishes — and works with
`420v`; WhatsApp also states virtual devices are unsupported on desktop. The published format is
fixed inside OBS's camera extension, not settable from pyvirtualcam. Options: use FaceTime / Zoom /
Meet / Discord / Telegram (chosen); a third-party 420v virtual camera (unverified); our own CMIO
camera extension (Swift + Developer ID signing, out of scope — revisit after M10 if needed).
Not recommended: stripping WhatsApp's code signature (forum workaround).

### D40. Recording with sound: PyAV (software libx264 + AAC) + sounddevice, capture-time pts (2026-12-03)
User wants sound in recordings, which `cv2.VideoWriter` cannot do. Options: (a) PyAV + sounddevice
in-process (chosen; FFmpeg libs and PortAudio come inside the wheels, `uv add av sounddevice`,
approved by the user); (b) the `ffmpeg` CLI fed by a pipe (big Homebrew install, harder A/V sync).
- Video: **software** `libx264` (preset veryfast, crf 20, 2 threads; ~3-8 ms per 720p frame) in
  the recorder thread. Apple hardware encoders are NOT used: while probing codecs, a
  `cv2.VideoWriter` `hvc1` (hardware HEVC) write hung and the Mac kernel-panicked in the Apple Video
  Encoder driver (`dart-ave … PTE invalid exception`). libx264 is GPL — fine for this personal,
  non-distributed tool; revisit before any distribution.
- Sync: video pts = camera capture time − record start (1 ms time base, variable frame rate);
  audio pts from the first microphone block's time, then contiguous samples (48 kHz mono AAC).
  The processing delay (90-270 ms) therefore does not shift picture vs sound in the file. Frames
  captured before Record was pressed are skipped. Mic/system clock drift is ignored (negligible
  for minutes-long clips).
- Bounded queues (30 frames, 400 audio blocks); full → drop and count, never block the pipeline.
- Files: `~/Movies/FaceSwap Live/faceswap_<date>_<time>.mp4` (folder selectable, saved in
  config); `+faststart` so QuickTime opens them quickly. Stop also finishes the recording.
- Microphone: TCC status checked via AVFoundation (`microphone_access`); denied → clear message.
- Known wart: opencv-python and PyAV each ship `libavdevice`, so macOS logs duplicate ObjC classes
  (`AVFFrameReceiver`). They belong to FFmpeg's avfoundation *input* device, which we never use
  (camera = OpenCV videoio, mic = PortAudio), so it is harmless here.

### D41. Settings are saved shortly after every change, not only on exit (2026-12-03)
A kernel panic (D40) showed that settings saved only on a clean exit get lost on a crash. The UI
changes `AppConfig` fields from many handlers, so instead of hooking each, `config.ConfigAutosaver`
compares `to_dict()` with the last saved state every 2 s (QTimer in `app.py`) and writes atomically
only when something changed, plus once on exit. Cost: a dict comparison every 2 s. Also in the
M10 error pass: "No face in view" status after 0.5 s without a face while swapping (overlay and
status bar; tracker coasting keeps short gaps silent), and a recording that fails mid-way (disk
full) stops at once with a message instead of on the next click.

### D42. Load the SCRFD detector directly, not through FaceAnalysis (2026-12-03)
`FaceAnalysis(allowed_modules=["detection"])` creates sessions for all five buffalo_l models and
then discards four (~1.8 s per detector, and the app loads up to two detectors). `detector.
_load_scrfd` calls `model_zoo.get_model(det_10g.onnx)` with the same CoreML setting FaceAnalysis
applies (`_default_coreml_detector_input_size`, a private insightface helper) and `prepare()`.
Measured: init 1.8 s → 0.64 s (ANE) / 0.17 s (GPU); same 11 ms detect, same faces, CoreML
provider. If the private helper disappears in a future insightface, it falls back to FaceAnalysis.
No download risk: a path to an existing file is passed.

### D43. Dark theme with an electric-blue accent by default (2026-12-03)
User request: a dark look like macOS Dark Mode, default on, with a light electric-blue accent.
Options: (a) a full custom style sheet (Fusion + QSS) — total control, but combos, checkboxes and
sliders stop looking native; (b) ask Qt for the macOS dark appearance
(`QStyleHints.setColorScheme(Qt.ColorScheme.Dark)`, Qt 6.8+) and style only our own buttons.
Chose (b): every native control, menu and dialog is real macOS Dark Mode, independent of the system
setting. On top (`ui/theme.py`): window `#15171c`, push/tool buttons dark with a dimmed blue outline
that lights up on hover, Start electric blue (red while running), a glowing blue line above the
video, a thin blue frame around it, Swapped in blue. View → Appearance: Dark (default) / Light /
Match System, saved as `AppConfig.theme`; the light theme keeps the previous look (green Start).
`is_dark(theme)` resolves from the chosen theme (only "system" asks macOS), so tests on the
offscreen platform, which ignores the scheme request, behave the same.

### D44. Hardware hints and a "Light" mode for base chips / MacBook Air (2026-12-03)
User asked for a lighter model for a MacBook Air M4 16 GB. There is no lighter face-swap model of
usable quality: inswapper 128 already is the light real-time one (SimSwap, HifiFace… are heavier).
Measured on the M3 Pro, inswapper FP16 per face: GPU 54 ms, Neural Engine 120 ms, CPU 708 ms;
peak memory in Smooth 2.3 GB. So memory is not the limit; the GPU is (Low latency is GPU-bound).
Estimate for a base M4 (fewer GPU cores): Low latency ~11-14 fps, Smooth ~15-18 fps, less after
a long call on a fanless Air.
- `core/system_info.py` reads the chip and memory via `sysctl` (`machdep.cpu.brand_string`,
  `hw.memsize`) → tier base / Pro / Max. Every mode, swap model and enhancer has a rough
  `Requirement` ("M Pro+ · 16 GB"); the UI shows it next to Mode and Enhance, amber with ⚠ when
  this Mac is below it, right-aligned next to every item in the open lists (`ui/hint_delegate.py`;
  macOS combo popups show tooltips unreliably) and in the tooltips. Intel / unknown Macs get no warnings. Numbers are
  estimates from one M3 Pro, the tooltips say so.
- New mode **Light** = Low latency capped at **15 fps** (`PipelineSettings.max_fps`,
  `utils.fps.FrameLimiter`). User asked for 18; chose 15 because with a 30 fps camera it is
  exactly every 2nd frame (even 66 ms steps), while 18 alternates 33/66 ms steps and judders;
  a base M4 likely tops out around 14-16 fps anyway. Measured on M3 Pro: 17.1 → 15.0 fps, latency
  89 → 75 ms (the GPU is no longer saturated), GPU time left for the call app, less heat.
  Limited frames are not counted as dropped. Switching between Light and Low latency only updates
  the settings (same models, no session restart).
- On the first start (no config file) base chips get Light, others keep Low latency.

### D45. Every Mac measures its own swap speed; hints show expected FPS (2026-12-03)
The tier table of D44 is a guess for any Mac other than the M3 Pro (an M1 Air and an M4 Air
look the same to it). Owning every Mac to measure is impossible, so the app measures itself:
once per chip + swap model, while the camera is off, a background thread times 8 warm
`generate()` calls of the swap model on the GPU and on the Neural Engine
(`core/perf_probe.time_generate`). The result is saved in the config (`perf_*` fields) and
re-measured when the chip (config copied to another Mac) or the swap model changes. Starting the
camera cancels a running measurement (it would disturb both); it retries after Stop.
FPS per mode / enhancer comes from these two numbers with a small model calibrated on the M3 Pro
(`estimate_fps`, table in its docstring; all five M3 Pro cases within the measured ranges, tests).
Hints then read "~13 fps on this Mac", amber with ⚠ below 10 fps or when memory is below the
requirement; until the first measurement finishes, the D44 tier hints are shown. Cost: loading
the Neural Engine swap model once (it also makes a later switch to Smooth instant).

### D46. A double-clickable FaceSwap Live.app built with PyInstaller (2026-12-03)
Goal: copy the app to another Mac and run it without Python, uv or a terminal.
Options: (a) PyInstaller .app — mature PySide6/onnxruntime/cv2/av/sounddevice hooks; (b) py2app —
weak PySide6 support; (c) Briefcase — more setup, same result; (d) copy the project + uv — needs a
terminal and internet, permissions stay with Terminal. Chose (a), dev dependency only.
- `scripts/build_app.py` → `dist/FaceSwap Live.app` (~370 MB, arm64, macOS 13+) and
  `dist/FaceSwap-Live-<version>.dmg` (~160 MB, app + /Applications link, `hdiutil` UDZO).
  Spec: `packaging/faceswap.spec`; unused Qt modules, tkinter, matplotlib excluded.
- Info.plist has camera and microphone usage strings: macOS asks for FaceSwap Live itself
  (not for Terminal), and without them it would kill the app on camera access.
- Models are not bundled (user's choice: ~1 GB, non-commercial licenses): a packaged app keeps
  them in `~/Library/Application Support/FaceSwapLive/models` (an .app can't write into itself)
  and offers the download on first start, as before; the FP16 copy is built locally.
  Copying that folder from another Mac skips the download. Run from source: `<project>/models`.
- Logs go to `~/Library/Logs/FaceSwap Live/faceswap.log` (no terminal); Help menu → Show Models
  Folder / Show Log Folder.
- Ad-hoc signature only (no paid Apple Developer ID, no notarization): on another Mac Gatekeeper
  says the app "may contain malware". Since macOS 15 right-click → Open no longer bypasses it:
  System Settings → Privacy & Security → Open Anyway, or `xattr -dr com.apple.quarantine` on the
  app (the warning was seen on a second Mac). Real fix if ever needed: Developer ID + notarytool.
- Icon drawn in code (`packaging/make_icon.py`, dark theme + electric blue) → `iconutil`.
- Downloads use certifi's CA bundle (`model_catalog.ssl_context`, `certifi` now a direct
  dependency): the python.org Python the app is built from looks for certificates in its
  installer folder, so on another Mac every model download failed with
  CERTIFICATE_VERIFY_FAILED. Reproduced here with a bogus SSL_CERT_FILE; certifi fixes it.

### D47. WhatsApp: call from WhatsApp Web in Chrome, no own camera extension (2026-12-03)
Follow-up to D39. An own CMIO camera extension publishing `420v` would fix the WhatsApp for Mac
app, but macOS installs camera extensions only from apps signed by a paid Apple Developer Program
team (a free Personal Team lacks `com.apple.developer.system-extension.install`); the only free
route is disabling SIP on every Mac — rejected. The user does not want the $99/year membership.
Since July 2026 WhatsApp Web (web.whatsapp.com) has voice/video calls in the browser, and Chrome
accepts the `32BGRA` OBS Virtual Camera. User test: FaceSwap Live → OBS Virtual Camera →
WhatsApp Web in Chrome works. Documented in README and the in-app tips; no code change. Revisit
the extension only if a paid membership becomes acceptable.

### D48. HyperSwap 256, AI masks (occlusion, face parsing), color match (2026-12-03)
User asked for a better swap on the same hardware (comparison with FaceFusion / Deep-Live-Cam /
DeepFaceLive) and picked all four improvements; downloads confirmed (file, source, size, license).
Models from facefusion-assets, SHA256 pinned on first download, CRC32 matched FaceFusion's .hash:
`hyperswap_1a_256.onnx` (403 MB, ResearchRAIL non-commercial), `xseg_1.onnx` (70 MB, GPL-3.0),
`bisenet_resnet_18.onnx` (53 MB, MIT). All optional: offered in the UI with "(download N MB)",
downloaded only after the user confirms. Pre/post-processing taken from FaceFusion's source.
- **HyperSwap 1a 256** (`HyperSwapSwapper`): same ArcFace template as inswapper (FaceFusion's
  `arcface_128` = ours shifted +8 @128) at 256 px, RGB in [-1, 1], source = normalized ArcFace
  embedding (no emap). Its own `mask` output is unused (our masks follow the camera face). M3 Pro
  generate(): GPU 41 ms (inswapper FP16 54), ANE 61 ms (120), CPU 187 ms. Full pipeline: Low
  latency 18.8 fps (inswapper 16.8), Smooth 28.3 fps (23.1); sharper eyes/teeth/skin. Identity
  similarity on the sample photo ~0.6-0.7 (inswapper ~0.65-0.7). **Default** (user's call): first
  in the menu, the first-start download on a new Mac is buffalo_l + HyperSwap (691 MB instead of
  843 MB with inswapper); any swap model satisfies `missing_required`, inswapper is an optional
  download (installing it still builds the FP16 copy). Configs saved before keep a deliberate
  choice: `swap_model_version` < 2 with inswapper FP16 (then the only real option) moves to
  HyperSwap once. A selected but missing model falls back to an available one, and the menu and
  config show the one that really runs.
- **HyperSwap 1b and 1c** added on the user's request: FaceFusion's code describes 1a/1b/1c
  identically (same architecture, size, fp16, license); third-party guides contradict each other
  and FaceFusion publishes no ranking, so it is an optional menu item to compare live. Same
  403 MB, SHA256 pinned (CRC32 36312901 matched). On the sample photo (5 target faces) identity
  similarity 1b 0.62 vs 1a 0.60, same speed. 1a stays the default (FaceFusion's default too).
  1c: same size, SHA256 pinned (CRC32 83c5ce36 matched), same adapter and speed.
- **Occlusion mask** (XSeg, "Hands in front"): face ∩ visible face. **Face shape (AI)** (BiSeNet
  regions skin, brows, eyes, glasses, nose, mouth, lips): a third mask shape, capped by the
  forehead ellipse (D37) and the crop border; the oval until it is loaded. The mouth mask is cut
  out after both. Masks are computed from the camera crop, so each swap worker runs them on its
  own mask threads (2, one per model) while the GPU generates the face, and waits only before the
  paste: at most one task per mask model and worker, nothing queues.
- Placement measured (M3 Pro, HyperSwap, Low latency / Smooth): XSeg on the ANE 15.1 fps, on the
  GPU 18.5 / 27.1 (nearly free; the ANE also runs the detector) → GPU. BiSeNet on the ANE 15.8 /
  18.2; on the GPU CoreML aborts the process while compiling it (MPSGraph assertion in
  `optimizeOriginalModule`, macOS 27) → ANE only, `lazy_face_parser` refuses the GPU. Both
  masks 13.1 / 18.7 (side by side; one after the other on the ANE it was 7.5). Both ONNX files
  have a dynamic batch dim; `add_free_dimension_override_by_name(…, 1)` makes CoreML ~1.5x faster
  (XSeg ANE 64 → 42 ms), same as a static copy of the file.
- **Color match** (Reinhard transfer in LAB, swapped crop → camera crop, inner face, std ratio
  clamped to 0.6-1.6): ~1 ms, no FPS cost.
- Speed hints: each swap model carries its M3 Pro reference times (`ref_gpu_ms`, `ref_ane_ms`,
  `ref_extra_ms` = per-frame paste work, larger at 256 px); the Mac's speed is measured / reference
  of the same model (with HyperSwap's 61 ms the ANE would otherwise look 2x faster). Mask costs:
  occlusion x0.92, parsing ≤ 0.9 x 1000 / 55 ms of ANE (shared with GPEN), both x0.8 more.

### D49. Pick the models to download with checkboxes, with advice (2026-12-03)
User: the first start downloaded everything required without a choice; let the user tick what to
download and explain which model is better for what. `ModelChooser` (ui.download_dialog) lists
every missing model grouped Required / Face swap model (at least one) / Optional extras, each with
a title, size, advice (what it is for, FPS cost), file, license and source; ★ marks the
recommended set (face detector + HyperSwap 1a + Hands in front, ~760 MB) and "Tick recommended"
selects it. Pre-ticked: only what the app needs to run (buffalo_l, locked; HyperSwap 1a when no
swap model exists). Download is disabled while the selection would leave the app without a
detector or a swap model. Used on the first start and from Help → Download Models…; selecting a
missing model in a menu still asks for that one file. Logic (`download_choices`,
`selection_problem`) lives in core.model_catalog and is unit-tested. The CLI
(`scripts/download_models.py`) now fetches only the ★ models by default; `all` for everything.

### D50. Voice changer: own phase vocoder → BlackHole virtual microphone (2026-12-03)
User: change the voice in video calls; first pitch (this milestone), later a specific person's
voice (RVC, a separate milestone after a measured spike). The user approved the stack additions
and installed BlackHole 2ch 0.7.1 (Homebrew cask, existential.audio, GPL-3.0 driver).
- **Routing**: default microphone → `core.voice.VoiceChanger` (one duplex PortAudio stream,
  10.7 ms blocks) → "BlackHole 2ch" output; call apps pick BlackHole as their microphone, as they
  pick OBS Virtual Camera for the picture. Missing BlackHole → a clear error with the install
  command; BlackHole as the *system* input is refused (it would loop). Not started automatically
  (it opens the microphone); pitch / timbre / output are saved.
- **Effect**: own streaming phase vocoder in numpy (Bernsee-style, 2048-sample frame, 4x
  overlap) with a cepstral spectral envelope (lifter 1.5 ms): **pitch** moves the harmonics,
  **timbre** moves the envelope (formants) separately. Pitch alone keeps the formants (no
  chipmunk); both together sound like another person. 0/0 = plain microphone, no delay. Cost ~1%
  of a core; added latency one frame = 43 ms.
- Rejected: `pedalboard.PitchShift` (Rubber Band; GPL-3.0): measured ~1.1 s of streaming latency
  at 512-sample blocks (it buffers internally), and no formant control. Removed again.
- PortAudio duplex between two devices adds a sync buffer: input latency 232 ms with "low",
  104 ms with an explicit 10 ms request (MacBook microphone, measured) → explicit 10 ms.
- **Recording**: while the voice changer runs, a new recording takes its processed blocks
  (`output.recorder.VoiceSource`) stamped with the microphone time minus the vocoder delay, so
  lips stay in sync in the file; otherwise the plain microphone as before.
- **Test** button: records 3 s, plays them changed on the default output (speakers). No live
  monitoring: it would feed back through the speakers.
- Help → **Voice and Camera for Calls…**: one-time setup of OBS (camera) and BlackHole (voice).

### D51. Offer to install BlackHole and OBS from the app, after consent (2026-12-03)
User: when BlackHole or OBS is missing, ask and install them after the user agrees.
`core.helper_apps`: SHA256-pinned downloads (values of the Homebrew casks; BlackHole's checked on
the real .pkg): BlackHole 2ch 0.7.1 (.pkg, 103 KB, existential.audio, GPL-3.0) and OBS Studio
33.0.3 (.dmg, 210 MB, cdn-fastly.obsproject.com, GPL-2.0). The same consent dialog as for models
(file, source, size, license; button "Install N MB") and the same progress dialog run them.
- **BlackHole**: `installer -pkg` as root through `osascript … with administrator privileges`
  (macOS's own password dialog; the app never sees the password; cancel = -128 → cancelled), in
  the same script coreaudiod is restarted (`launchctl kickstart -k`, fallback `killall`), then
  PortAudio is re-initialized (`sd._terminate/_initialize`, private but the only way to rescan)
  until BlackHole is listed (≤ 6 s), else "restart the Mac". Never while a recording stream is
  open. A failed voice start also rescans once (BlackHole installed while the app ran).
- **OBS**: `hdiutil attach -nobrowse -readonly` → `ditto OBS.app /Applications` (admin prompt
  only if the folder is not writable) → always detach. Its virtual camera is a system extension
  only the user can approve, so the app opens OBS and shows the three clicks; the "Virtual
  camera" box stays off until then.
- Offered when ticking "Change voice" / "Virtual camera" with the app missing, and from
  Help → Voice and Camera for Calls… (now a dialog: ✓/✗ per app + Install buttons + the steps).
- Checked on this Mac: both detected, rescan finds BlackHole, voice → BlackHole runs without
  dropouts (latency in 104 ms + vocoder 43 ms + out 21 ms). The admin-prompt install itself was
  not re-run (BlackHole was already installed via Homebrew); unit tests fake the commands.

### D52. Set the virtual microphone to 100 % output volume (2026-12-03)
User: with BlackHole picked as the microphone, FaceTime and WhatsApp got no sound at all, while
the Test button and the level meter worked. Measured: a 3 kHz tone of 0.100 written to BlackHole
came back as 0.0136 (-17.3 dB); CoreAudio reported BlackHole's output volume at 73 % scalar =
-17.3 dB. The voice reached the call apps at about -50 dBFS and their noise suppression removed
it. `core.audio_volume` (CoreAudio through ctypes: device name → `volm` / `mute` on the output
scope) sets the virtual mic to 100 % and unmutes it on every voice start (logged); never raises.
After that the loopback measured 1.00 (0 dB). The phase vocoder itself was checked on the user's
microphone recording: level change -0.3 dB at pitch -10 / timbre -11.
- Second cause (system log, `avconferenced`): during the call FaceTime used
  `BuiltInMicrophoneDevice` although BlackHole was picked in its menu, and the built-in mic's
  input volume was 30 % (FaceTime measured -54 dB RMS). Fix: the app now always reads the *real*
  microphone (`pick_microphone`: the system input unless it is the virtual mic, then the built-in
  one), for the voice changer, Test and recordings. So the user can make BlackHole the system
  input and every call app that follows the system (FaceTime, WhatsApp) gets the changed voice.

### D53. Opposite phase in the virtual mic's 2nd channel for Mac call apps (2026-12-03)
User: in a live WhatsApp Web call in Safari with BlackHole as the microphone the other side heard
nothing, while Test and the level meter worked. Found in the system log, during the call:
1. Safari (WebKit GPU process, WhatsApp Web) asks for the "voice isolation" DSP; it cannot attach to
   BlackHole (`ADM failed to negotiate 'ucfg'`, "Unsupportable configuration for DSP") and the
   app falls back to the built-in mic (FaceTime too). Fix by the user: Control Center → Mic Mode
   → Standard (once per app).
2. Even then the uplink was silent. Apple's voice processing reports per node: `hwmic` (input)
   -25 dB with a loud test phrase played into BlackHole, `ulout` (sent to the call) -105 dB. It
   treats the 2 BlackHole channels as a microphone array and removes what both channels share.
   Measured `ulout` per channel layout (same call, loud test phrase): identical -105 dB; ch1 only
   -65…-86; ch2 only -35…-42; ch2 delayed 1/10 ms mostly -64…-90; **ch1 = voice, ch2 = -voice
   -20…-22 dB**; the other side heard the phrase.
- `core.voice.fill_channels`: "Safari / FaceTime" (default) = ch2 in opposite phase; "Chrome, Zoom, Discord" = same
  voice in both channels, because apps that mix the channels to mono would cancel opposite
  phase to silence (not measured yet). UI: "Call in: Safari / FaceTime (default) | Chrome, Zoom, Discord (if not heard)",
  enabled (with Pitch, Timbre, Test) only while Change voice is on. Checked by the user in
  Safari: only the default gives sound there. FaceTime is assumed to
  behave like Safari (same Apple voice processing); not measured yet.
- Help → Voice and Camera for Calls and the status bar mention Mic Mode → Standard.

### D54. AI voice (RVC v2) on onnxruntime, own voices with consent, lip sync (2026-12-04)
Goal (user): the voice of a specific character/person in live calls, as realistic as possible
but working in real time; any RVC voice the user may use can be added "simply".
- **Model kind: RVC v2** (Retrieval-based Voice Conversion). Thousands of community voices exist
  as a `.pth` (~55 MB) + optional faiss `.index`. Zero-shot converters (Seed-VC, OpenVoice) are
  heavier and less natural live. RVC v1, so-vits-svc, XTTS are not supported (clear message).
- **Inference without PyTorch**: three ONNX models. ContentVec (`contentvec_768l12.onnx`, MIT,
  huggingface voiceclonnx/rvc, 378 MB) = what is said; RMVPE (`rmvpe.onnx`, MIT, official
  lj1995/VoiceConversionWebUI, 362 MB) = pitch; the voice's synthesizer, converted on import.
  Mel bank / F0 decoding re-implemented in numpy (checked: 220 Hz tone → 220.15 Hz).
- **Import ("Add voice…")** converts `.pth`/`.zip` → ONNX with PyTorch (dependency added, only
  imported then; `torch.load(weights_only=True)` so a downloaded file cannot run code) and the
  vendored RVC model code (`third_party/rvc`, MIT, tag 2.2.231006) with fixes: the tag's ONNX
  model crashed on export (flow tuples); `int()`/`max()` on lengths froze the attention to the
  export length; `@torch.jit.script` needs sources the .app lacks. The export takes `skip_head`
  and synthesizes only the new frames (RVC's real-time `infer(rate)`): 85 ms instead of 675 ms
  for a 2.8 s window; the prior noise is scaled by 0.66666 inside (RVC's `infer`; upstream ONNX
  left it out → noisier voice). Parity with PyTorch: correlation 0.9999.
- **Streaming = RVC's real-time GUI algorithm** (gui_v1 / rvc_for_realtime): 0.25 s blocks, 2.5 s
  of past context for ContentVec (measured: more context → features closer to the whole-clip
  ones, 1.0 s 0.80 → 2.5 s 0.84 cosine; the newest frames lack future context in any streaming),
  pitch only for new audio + cache, index blend on new frames, loudness follows the microphone
  (pauses silent), SOLA join (best offset in 10 ms + 50 ms crossfade): no clicks (test).
- **Speed (M3 Pro, per 0.25 s block)**: all CPU 198 ms median, p95 252 — too close to the budget
  with the face swap running. ContentVec with a *fixed* input length (`add_free_dimension_
  override_by_name`) compiles on CoreML MLProgram GPU: 20 ms instead of 87, identical output
  (cosine 1.0000); with a free length CoreML refuses it. The first compile takes ~75 s, so it is
  cached (`ModelCacheDirectory`, models/.coreml-cache, ~1.4 GB); later loads 0.2 s. The
  synthesizer cannot be built by CoreML (dynamic `skip_head`), stays on CPU (78-90 ms); RMVPE on
  CPU (13 ms). Total ~125 ms per 250 ms block, max 144.
- **Delay**: block + worst compute of 3 timed warm blocks (2 untimed first: the first run after a
  CoreML load took 755 ms) + 40 ms margin + SOLA tail ≈ **0.47-0.48 s**, fixed (the PortAudio
  callback only copies; a worker thread runs the models). Real-time replay through the voice
  changer: 0 underruns. Pitch/Timbre stays the instant option (43 ms).
- **Lip sync**: "Sync lips" (default on) holds the virtual camera's frames back by the voice's
  delay (bounded queue, references only). The preview stays live; recordings already align
  audio by time.
- **No leak of the real voice**: while an AI voice loads the virtual mic gets silence.
- **Consent**: adding a voice requires ticking "my own voice / a fictional or synthetic voice I may
  use / the owner agreed"; stored in voice.json. The assistant did not fetch or test models of
  real people without consent (e.g. a politician's fan model); a cartoon fan model (SpongeBob,
  no license) was used only for a local test and is not distributed.
- **Free voice**: "Get a free voice (Tsukuyomi-chan)…" downloads the official model zip (256 MB,
  SHA256-pinned) from the author's site and installs variant 通常1. Terms: voice changing allowed
  (live too), no politics / attacks on real people, credit shown while used; not bundled in
  the .dmg (the author forbids standalone redistribution).
- Similarity slider = RVC index rate (default 0.5); faiss-cpu (MIT, 5 MB) added for `.index`.
- RVC's `protect` = 0.33 (fixed, no slider): on unvoiced frames the index replaces at most 33 % of your features. Without it a high Similarity swallowed consonants (s/t/k): their nearest index frames are often pauses or vowels.

## D55. All PortAudio calls go through one lock (2026-12-04, M15)
**Problem**: the app crashed (SIGABRT, heap corruption in PortAudio `CloseStream`) while another
thread was in `Pa_OpenStream` and a third was stopping a stream: the Test clip thread, the voice
changer (UI thread) and the recorder open/close streams independently, and PortAudio is not
thread-safe. `sounddevice.rec/play` made it worse: they share one module-global stream and
`play` closes the previous one from whichever thread calls it.
**Decision**: `core/audio_io.py` owns PortAudio access. Opening + starting, stopping + closing,
listing devices and re-initializing (device rescan after installing BlackHole) run under one
`PORTAUDIO_LOCK` (RLock). Audio callbacks never take it. Test clips use their own
`InputStream`/`OutputStream` (callback + event, timeout) instead of `rec/play`. A rescan is
refused while any stream is open (terminating would free it under its owner).
**Check**: a test churns open/close/query from 4 threads on fake streams: 0 overlaps with the
lock, 199 without it.

## D56. A persistent CoreML compile cache for every model (2026-12-04, M15)
**Problem**: a recording had no sound: the AI voice was still loading (the call and the file get
silence meanwhile, by design) and loading took 66 s instead of 2 s. Cause: every ONNX Runtime
CoreML session without `ModelCacheDirectory` converts the model to a new temporary CoreML model;
macOS compiles it again and stores the result in its own cache
(`~/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache`, the .app: `local.faceswaplive`)
under a key that is never used again. That cache grew by ~1 GB per launch: 55 GB in two days, the
disk 97 % full, and macOS then cleared cache entries, so even cached models compiled again.
Only insightface's detector and ContentVec (models/.coreml-cache) had a cache.
**Decision**: `core/coreml_cache.with_model_cache()` adds `ModelCacheDirectory` to the CoreML
provider of every session: swappers (GPU and Neural Engine), enhancers (loaded from bytes: a
variant key), XSeg / BiSeNet masks, landmarks (insightface caches only the detector), ContentVec.
ONNX Runtime keys its cache by the model path only, so each distinct session gets its own
directory in `~/Library/Caches/FaceSwap Live/CoreML/<model>-<hash>`: resolved path, size and
mtime of the file, CoreML options, fixed input sizes, a variant and the ONNX Runtime version.
**Measured** (each model loaded twice in separate processes, M3 Pro): second load adds 0 macOS
cache entries for every model (before: +1..+18 per model per launch, forever); outputs identical;
load 0.1-0.8 s instead of 2-5 s; ContentVec 0.5 s instead of 75 s.
**UI**: while an AI voice loads, the voice row shows a progress bar and an orange note with the
stage and the seconds waited ("Preparing the AI voice for this Mac (once, 1-2 min)… 12 s: silence
until ready, don't record yet"); then a green "AI voice ready" for 8 s. Stages come from
`AiVoices.create_effect(progress=…)`: speech models (a first compile is detected from the
ContentVec cache folder: ~80 s expected, else ~3 s), the voice, 5 warm-up runs. Inside one
model load there is no real progress, so the bar moves by time (1 - e^(-t/expected)) and never
passes the stage's end. Record warns while loading (the status bar alone was overwritten).
The old system cache is not deleted by the app (it belongs to macOS / Python); the user can
delete it once.

## D57. Voices are converted in a separate process (2026-12-04, M15)
**Problem**: the app aborted (SIGABRT, `OMP: Error #15`) while adding a voice. faiss-cpu and
PyTorch each ship their own `libomp.dylib`; once a voice index had run a faiss search, faiss'
OpenMP was initialized, and importing PyTorch for the `.pth` → ONNX export initialized a second
copy, which OpenMP answers with `abort()`. Reproduced in a plain script (faiss search, then
`import torch`). The killed import also left a `models/voices/.import-*` work folder.
**Options**: `KMP_DUPLICATE_LIB_OK=TRUE` (Intel calls it unsafe: wrong results or crashes);
importing torch first (then faiss' copy aborts instead); one shared libomp (we do not build
these wheels); a child process for the export.
**Decision**: `rvc_export.export_voice_isolated()` runs `export_voice` in a spawned process
(`ProcessPoolExecutor`, 1 worker), the default exporter of `import_voice`. PyTorch never loads in
the app process; its errors (`VoiceImportError`) come back as before, and a native crash in the
child becomes a `VoiceImportError` instead of closing the app. Costs ~2 s of child start-up per
added voice. `multiprocessing.freeze_support()` in both entry points (the frozen .app needs it).
`AiVoices` deletes leftover `.import-*` folders on start (only the app's own temp folders).

## D58. onnxruntime thread pools don't spin (2026-12-04, M15)
**Problem:** in video calls the AI voice was choppy. With the face swap running, a 0.25 s voice
block took 290-960 ms instead of ~125 ms: the output had gaps. Every onnxruntime session's CPU
pool busy-waits (spins) after each run; with a dozen sessions those threads took the cores the
voice synthesizer (CPU) needed. Nothing showed the gaps (`underruns` was never reported).
**Decision:** one `core/ort_options.session_options()` for every session: spinning off
(`session.intra_op/inter_op.allow_spinning = 0`). insightface copies only some SessionOptions
fields for the detector, so its options factory is pointed at ours (internal API, guarded).
The voice row shows "AI voice can't keep up" for 3 s after a gap, and the log gets a line at
most every 10 s.
**Measured** (M3 Pro, HyperSwap 1a + occlusion + color match, synthetic camera, voice paced in
real time): voice block median 287 → 194 ms, p95 438 → 229 ms, blocks over the 250 ms budget
89 % → 0 %; face output 10.2 → 12.6 fps. Fewer threads per session (4/6) was slower than the
default count with spinning off.

## D59. Faster per-face CPU work, Sharpen, combined identity (2026-12-04, M16)
User: real-time video matters most; asked for both speed and quality.
**Measured first** (M3 Pro, HyperSwap 1a, occlusion + color match, synthetic camera): Low
latency 16.9 fps, the swap stage 56 ms of which the model is ~41 ms. CPU parts per face: color
match 4.1 ms (numpy float LAB), paste-back 1.7 ms (float32 blend), the rest < 0.5 ms.
- **Color match in OpenCV**: `meanStdDev` with the mask on uint8 LAB and one `cv2.transform`
  (per-channel affine, saturating) → 0.55 ms, output identical (max diff 0).
- **Paste-back with `cv2.blendLinear`** → 0.37 ms, max diff 1 level (rounding).
- Result, old vs new alternated twice: Low latency 15.3/17.0 → 19.0/18.4 fps, Smooth
  24.0/26.0 → 28.6/27.2 fps, latency ~90 → ~80 ms. More than the 5 ms saved: the numpy code held
  the GIL and stalled the other pipeline threads; OpenCV releases it.
- **Quality**: paste-back warps the face with `INTER_CUBIC` (0.18 vs 0.17 ms; Lanczos 3 ms, not
  worth it). **Sharpen** slider (default 30 %): unsharp mask on the 256 px swapped face, sigma 1
  px, ~0.15 ms; brings back eyes / teeth / skin detail the swap models soften. GPEN stays the
  heavy option (D36).
- **Combine** (default on): photos in the gallery whose ArcFace cosine to the selected one is
  ≥ 0.5 count as the same person and the swap uses their normalized mean embedding (FaceFusion
  averages several source photos the same way). One photo carries its angle, light and
  expression; the mean is closer to the person. 0.5 is high on purpose (same person ~0.5-0.8,
  different people usually < 0.3), so look-alikes are not merged. The label shows "+ N more of
  this person"; unticked, each photo is used alone.
- **Rejected: CoreML `SpecializationStrategy=FastPrediction`.** Alone the model got faster (ANE
  66 → 56 ms, GPU 41 → 39 ms, same output), but in the full pipeline every A/B pair lost 2-2.5
  fps in both modes (detector, masks and swap share the GPU / Neural Engine). `coreml_options()`
  is now the single place for CoreML options; load-time hints are excluded from the CoreML
  cache key, so trying one never recompiles the models.
- Not done: `AllowLowPrecisionAccumulationOnGPU` (~5 %, but pixels differ by up to 17 levels).

## D60. Keep my eyes, a one-time "add light" hint; Poisson blend rejected (2026-12-04, M16)
User asked what modern analogs do (FaceFusion 3.9, Deep-Live-Cam 2.7, VisoMaster) and picked:
- **Keep my eyes** (Deep-Live-Cam has an eyes mask): the camera's own eyes, lids and lashes stay
  (own gaze and blinks). 2d106det indices checked on 6 faces against the detector's eye points:
  33-42 = eye on the image's left, 87-96 = on the right. Per eye a soft ellipse along the eye axis
  (1.35x the corner-to-corner width, height ≥ 0.6x the width or 1.8x the open eye), feathered
  15 % of the width; cut out of the blend mask like the mouth (D29). Off by default.
- **"Add light" hint**: the user's screenshot showed Camera = Process = 16.9 fps: in a dim room
  macOS slows the built-in camera (longer exposure), the swap was not the limit.
  `SlowCameraWatch` (core, no Qt) fires once when the camera stays < 22 fps for 8 s while its
  format promised ≥ 25. The window shows a thin amber bar above the video, hidden after 30 s;
  its ✕ sets `low_light_hint_closed` and it is never shown again (the user asked: show once, no
  nagging).
- **Poisson blend rejected**: `cv2.seamlessClone` on a real HyperSwap result looked the same as
  our soft mask + Match color (no visible seam either way) and costs 7.4 ms per 330 px face vs
  0.6 ms.
- Not for live video on this Mac: RIFE frame interpolation (adds at least a frame of delay, heavy),
  FaceFusion's pixel boost (4+ model runs per face), LivePortrait expression restore, TensorRT.

## D61. AlphaFace and FaceFusion's identity "weight": measured, not kept (2026-12-04, M16)
User asked to download and try what newer tools use (download confirmed: file, source, size,
license). Metric: 6 faces of the sample photo, each swapped onto each other (30 swaps); likeness =
ArcFace cosine of the pasted result to the source photo, plus how much it still looks like the
target.
- **AlphaFace 256** (FaceFusion 3.9 model set, 2026, non-commercial; `alphaface_256.onnx` 556 MB
  from huggingface.co/facefusion/models-3.9.0, SHA256 efcca3ff… = Hugging Face's LFS hash, CRC32
  e73fddf3 = FaceFusion's .hash). Pre/post-processing from FaceFusion's face_swapper: RGB [0, 1]
  in and out; raw or normalized ArcFace source gives the same result. Likeness 0.694 vs
  HyperSwap 1a 0.697 (same within noise). Speed: CoreML takes 664 of 665 nodes, yet generate is
  258 ms on the GPU and 1370 ms on the Neural Engine (HyperSwap: 39 / 54 ms); an FP16 copy runs
  211 ms but its output is broken (up to 181 levels off). ~4 fps: not usable live → removed from
  the code; the downloaded file can be deleted by the user.
- **Identity weight** (FaceFusion's `face_swapper_weight`: mix the target's own embedding into
  the source, ±0.35): pushing away from the target lowered "still like the target" 0.21 → 0.08
  but did not raise the likeness to the source (0.697 → 0.689). Only "less of me", not "more of
  them" → no slider.
- HyperSwap 1a stays the default and best real-time model on Apple Silicon.

## D62. Compiled-model cache stays small (2026-12-04, M17)
- Every CoreML session setup has its own folder (D56), about twice its model's size (converted
  model + compiled copy). One day of model tests left 67 folders, 20 GB.
- On every start a background thread prunes it (`coreml_cache.prune_cache`):
  1. folders whose model file is gone or was replaced (each folder stores a `signature.json`);
  2. folders unused for 30 days (a `.last_used` file is touched whenever a session loads);
  3. least recently used folders while the cache is over 10 GB.
- Folders used within the last 24 h are never pruned for size: recompiling a model the user needs
  costs minutes (AI voice), more than disk space is worth.
- Safety: only folders named `<model>-<16 hex>` are touched; a folder is renamed to `*.deleting`
  before removal (a removal cut short by quitting is finished on the next start, never reused);
  a lock keeps the cleanup from picking a folder a session is about to load from.
- Not touched: macOS's own compile cache (`~/Library/Caches/<app id>/com.apple.e5rt.e5bundlecache`),
  managed by macOS.
