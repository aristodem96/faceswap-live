# Architecture

Status: M3 implemented (capture → pipeline[detect → swap] → UI). Later modules are still design.

## Goals that shape the design
1. Low latency over completeness: always process the *newest* frame; drop stale ones.
2. ≥25 FPS at 720p without enhancement on M3 Pro.
3. `core/` is pure Python + numpy/OpenCV/onnxruntime — no Qt — and testable headless.

## Threads and data flow

```
┌──────────────┐   LatestFrameSlot    ┌────────────────────┐   LatestResultSlot   ┌──────────────┐
│ Capture      │  (1 slot, overwrite) │ Processing          │  (1 slot, overwrite) │ UI (Qt main) │
│ thread       │ ───────────────────▶ │ thread (Pipeline)   │ ───────────────────▶ │ preview +    │
│ cv2 AVFound. │   CapturedFrame      │ detect/track/swap/  │   ProcessedFrame     │ overlay      │
└──────────────┘                      │ mouth/enhance       │ ──┐                  └──────────────┘
                                      └────────────────────┘   │ OutputSlot (1 slot)
                                                               ▼
                                                     ┌──────────────────┐
                                                     │ Output thread    │──▶ pyvirtualcam (RGB)
                                                     │ (sinks)          │──▶ VideoWriter (mp4, BGR)
                                                     └──────────────────┘
```

- **Capture thread** (`core/capture.py`): reads continuously so the camera buffer never backs up;
  each frame overwrites the slot. Never blocks on consumers.
- **Processing thread** (`core/pipeline.py`): waits for a frame with `seq > last_seq`, processes it,
  publishes the result. If it is slower than the camera, intermediate frames are simply skipped.
- **UI thread**: the Qt bridge (`ui/bridge.py`) gets a callback from the pipeline and emits a Qt
  signal (queued connection) carrying only a notification; the UI then reads the latest result.
  Repaints never queue up — at most one pending.
- **Output thread** (`output/`): sinks for virtual camera and recorder, so a slow sink never stalls
  processing. Virtual cam drops frames if late; recorder keeps a small bounded buffer (frames dropped
  and counted if exceeded).
- All threads are started/stopped by a single `Pipeline`/`App` controller; stop = set event → join
  with timeout → release devices.

`LatestFrameSlot` = lock + condition variable + one reference. No `queue.Queue` with unbounded size anywhere.

## Frame formats per stage

| Stage | Object | Format |
|---|---|---|
| Capture | `CapturedFrame(seq, t_capture_ns, image)` | `uint8 (720,1280,3)` BGR, C-contiguous |
| Detection input | full frame | SCRFD resizes internally to det_size×det_size (letterboxed) |
| Detection output | `Face` (insightface) | bbox `float32 (4,)`, kps `float32 (5,2)` in **full-frame** coords |
| Swap input | aligned crop | `(128,128,3)` via affine `M` from kps (insightface `norm_crop`) |
| Swap model I/O | ONNX tensors | target `float32 (1,3,128,128)` RGB [0,1]; source latent `float32 (1,512)` |
| Paste-back | ROI of full frame | BGR uint8; mask warped from 128×128 crop space into the ROI only |
| Swap output | copy of the frame | the captured frame is never modified (Original view in M6) |
| Mouth mask | ROI | original-frame mouth region blended with feathered mask |
| Enhancer | face crop | e.g. `(512,512,3)` RGB float, back to BGR ROI |
| Result | `ProcessedFrame(seq, image, faces, timings, t_capture_ns)` | BGR `uint8 (720,1280,3)` |
| UI | `QImage` | `Format_BGR888` (avoids a cvtColor) or RGB888 — decide in M1 |
| Virtual cam | pyvirtualcam | RGB `uint8 (H,W,3)` |
| Recorder | `cv2.VideoWriter` | BGR `uint8` |

Exact model tensor layouts are to be verified against the installed insightface/onnx files in M2/M3.

## Modules

- `config.py` — `AppConfig` dataclass (camera index, resolution, det size, det interval, swap on/off,
  mouth mask size/blur, enhancer, vcam, record dir, sources list, selected source…). JSON
  load/save; unknown keys ignored, missing keys default. Lives in
  `~/Library/Application Support/FaceSwapLive/config.json`.
- `core/capture.py` — `CameraCapture` (thread), `CapturedFrame`, `VideoSource` protocol (fakeable).
- `core/cameras.py` — `list_cameras()` (system_profiler names), `probe_cameras()` fallback.
- `core/permissions.py` — `camera_access()` (AVFoundation TCC status via ctypes),
  `request_camera_access_on_main_thread()`.
- `core/session.py` — `LiveSession`: owns slots + capture + pipeline; the only object the UI drives.
- `core/errors.py` — `FaceSwapError`, `CameraError`, permission hint text.
- `core/frame_slot.py` — generic `LatestSlot[T]`.
- `core/models.py` — model paths, existence checks, `ModelNotFoundError`, providers/session options.
- `core/models.py` — models dir resolution, `require_files()` → `ModelNotFoundError`,
  `LazyModel[T]` (loads once in a background thread; `get()` never blocks).
- `core/detector.py` — `FaceDetector` (insightface FaceAnalysis, detection only, single det_size,
  CoreML), `DetectedFace(bbox, kps, score)` in frame pixels, `lazy_face_detector()`. Landmark
  module only when mouth mask needs it (M5).
- `core/tracker.py` — keeps last faces between detections, smooths kps (EMA), decides when to re-detect.
- `core/source_faces.py` — `SourceFace(path, embedding, thumbnail, faces_in_photo)`;
  `FaceEmbedder` (ArcFace w600k_r50, CPU); `load_source_face()` (largest face). Once per photo.
- `core/swapper.py` — `FaceSwapper` (inswapper on CoreML MLProgram/GPU, `source_latent()` once per
  source, `swap()` = norm_crop2 → ONNX → ROI-only paste-back with a precomputed 128×128 soft mask).
- `core/mouth_mask.py` — mask geometry + blending (pure numpy/OpenCV, unit-tested).
- `core/enhancer.py` — optional GFPGAN/CodeFormer ONNX.
- `core/pipeline.py` — `Pipeline`: owns the processing thread, applies stages per config, timings.
- `output/virtual_cam.py`, `output/recorder.py` — sinks implementing a small `FrameSink` protocol.
- `ui/main_window.py`, `ui/widgets/*`, `ui/bridge.py` — Qt only, no processing logic.
- `utils/fps.py`, `utils/timing.py`, `utils/image.py`.

## Error model
Core raises typed exceptions (`CameraError`, `CameraPermissionError`, `ModelNotFoundError`,
`NoFaceFoundError`, `VirtualCamUnavailableError`). Worker threads catch, log and publish an error
state instead of dying silently; UI shows a human-readable message with the fix.
