# Architecture

Status: M4 implemented (capture → pipeline[find faces → track → align] → swap worker(s) → UI).
Later modules are still design.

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

Inside processing (M4, D23–D25):

  pipeline thread: FaceFinder (ROI detection per tracked face + full scan every 10 frames)
                 ─▶ FaceTracker (ids, One Euro smoothing) ─▶ Swapper.align ─▶ SwapJob
                                                   │ LatestJobPool (1 pending job, newest wins)
                    ┌──────────────────────────────┴───────────────────────────┐
                    ▼                                                          ▼
         swap worker 0 (GPU)                                 swap worker 1 (Neural Engine,
         generate + paste frame N                            "Smooth" mode only)
                    └──────────────▶ publish in capture order ◀─────────────────┘
                                     (Presenter: capture + D when >1 worker)
```

- **Capture thread** (`core/capture.py`): reads continuously so the camera buffer never backs up;
  each frame overwrites the slot. Never blocks on consumers.
- **Processing thread** (`core/pipeline.py`): waits for a frame with `seq > last_seq`, processes it,
  publishes the result. If it is slower than the camera, intermediate frames are simply skipped.
- **Swap worker threads** (`core/job_pool.py`): one per compute unit (GPU; + Neural Engine in
  "Smooth" mode). Each takes the newest job, generates + pastes that same frame and publishes.
  Every output frame is swapped from itself (D24).
- **UI thread**: the Qt bridge (`ui/bridge.py`) gets a callback from the pipeline and emits a Qt
  signal (queued connection) carrying only a notification; the UI then reads the latest result.
  Repaints never queue up — at most one pending.
- **Output thread** (`output/`): sinks for virtual camera and recorder, so a slow sink never stalls
  processing. The window's result callback (pipeline thread) hands each frame to the active sink
  via a latest-frame slot. The virtual camera thread sends at a fixed 30 fps, re-sending the newest
  frame (D38); the recorder places frames by capture time and keeps a bounded queue (frames dropped and counted
  if exceeded); microphone blocks come from a PortAudio thread (D40).
- **Voice thread** (PortAudio callback, D50): mic block → `PitchShifter` → BlackHole, and the
  same block to the recorder's queue while recording. Independent of the camera pipeline.
  With an AI voice (D54) the callback only copies 512-sample blocks into / out of `RvcEffect`;
  its **rvc-voice** worker thread runs ContentVec (CoreML GPU) + RMVPE + the voice (CPU) per
  0.25 s block; the output is delayed by a fixed ~0.48 s. "Sync lips" delays the virtual camera
  thread's frames by the same amount.
- All threads are started/stopped by a single `Pipeline`/`App` controller; stop = set event → join
  with timeout → release devices.

`LatestFrameSlot` = lock + condition variable + one reference. No `queue.Queue` with unbounded size anywhere.

## Frame formats per stage

| Stage | Object | Format |
|---|---|---|
| Capture | `CapturedFrame(seq, t_capture_ns, image)` | `uint8 (720,1280,3)` BGR, C-contiguous |
| Detection input | ROI around a tracked face, or full frame | SCRFD letterboxes to 320×320 |
| Detection output | `TrackedFace` | bbox `float32 (4,)`, kps `float32 (5,2)` in **full-frame** coords, smoothed, `track_id` |
| Swap input | aligned crop | `(128,128,3)` via similarity `M` from kps (`core/align.py`, Umeyama) |
| Swap model I/O | ONNX tensors | target `float32 (1,3,128,128)` RGB [0,1]; source latent `float32 (1,512)` |
| Paste-back | ROI of full frame | BGR uint8; mask warped from 128×128 crop space into the ROI only |
| Swap output | copy of the frame | the captured frame is never modified (Original view in M6) |
| AI masks | crop space | XSeg occlusion and BiSeNet regions from the camera crop, on the swap worker's mask threads while the face is generated; final = shape ∩ occlusion − mouth (D48) |
| Mouth mask | crop space | outer-lip contour (scaled, feathered) cut out of the face blend mask: alpha = face × (1 − mouth), no extra paste (D29) |
| Enhancer | face crop | e.g. `(512,512,3)` RGB float, back to BGR ROI |
| Result | `ProcessedFrame(seq, image, faces, timings, t_capture_ns)` | BGR `uint8 (720,1280,3)` |
| UI | `QImage` | `Format_BGR888` (zero-copy, no cvtColor) |
| Virtual cam | pyvirtualcam | RGB `uint8 (H,W,3)` |
| Recorder | `cv2.VideoWriter` | BGR `uint8` |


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
- `core/models.py` — models dir resolution, `require_files()` → `ModelNotFoundError`,
  `LazyModel[T]` (loads once in a background thread; `get()` never blocks).
- `core/detector.py` — `FaceDetector` (insightface FaceAnalysis, detection only, det_size 320,
  CoreML MLProgram on the Neural Engine), `DetectedFace(bbox, kps, score)` in frame pixels,
  `lazy_face_detector()`. Landmarks run only when the outline mask or the mouth mask needs them.
- `core/face_finder.py` — `FaceFinder`: where to detect (ROI per tracked face, periodic full scan).
- `core/tracker.py` — `FaceTracker` (IoU matching → stable `track_id`, coasting for 2 missed frames),
  `OneEuroFilter` (shared alpha per face, speed in face widths/s), `TrackedFace`.
- `core/align.py` — ArcFace template + Umeyama similarity (`estimate_norm`, `align_face`).
- `core/landmarks.py` — `FaceLandmarker` (2d106det), `face_outline()`, `region_mask()` (D26).
- `core/source_faces.py` — `SourceFace(path, embedding, thumbnail, faces_in_photo)`;
  `FaceEmbedder` (ArcFace w600k_r50, CPU); `load_source_face()` (largest face). Once per photo.
- `core/source_gallery.py` — `SourceGallery`: ordered source faces + selection (M6, D30).
- `core/swapper.py` — `FaceSwapper` (inswapper FP16 on CoreML MLProgram/GPU; `source_latent()` once
  per source; `generate(aligned, latent)`), `paste_back()` (ROI only, precomputed 128×128 soft
  mask, elliptical), `swap_face()`; `Swapper` is the per-model adapter (D24).
- `core/job_pool.py` — `LatestJobPool` (N worker threads, newest job wins).
- `core/swap_models.py` — registry of selectable swap models (`SWAP_MODELS`: inswapper FP16/FP32,
  HyperSwap 256; downloadable ones offered in the UI; M3 Pro reference times for the hints).
- `core/face_masks.py` — AI masks from the camera crop: `Occluder` (XSeg, GPU), `FaceParser`
  (BiSeNet, Neural Engine only) (D48).
- `core/color_match.py` — `match_color()`: LAB mean/std transfer, swapped crop → camera crop (D48).
- `core/model_hub.py` — `PERFORMANCE_MODES`, `ModelHub` (creates + caches LazyModels per choice).
- `core/voice.py` — `PitchShifter` (streaming phase vocoder: pitch + timbre, numpy),
  `VoiceChanger` (mic → shifter → BlackHole, duplex PortAudio stream, listeners for the
  recorder), `preview_voice()` for the Test button (D50).
- `core/rvc.py` — AI voice (D54): numpy mel / F0 helpers, `BaseModels` (ContentVec + RMVPE),
  `Voice` (converted synthesizer + faiss index), `RvcStream` (RVC's real-time algorithm),
  `RvcEffect` (worker thread, fixed delay), `convert_like_live()` for Test.
- `core/rvc_export.py` — `.pth` → ONNX (PyTorch, only in a spawned child process, D57; `third_party/rvc` = vendored
  RVC model code, MIT, with export fixes). `core/voice_library.py` — `models/voices/<id>/`
  (voice.onnx, voice.index, voice.json), import with consent, list/remove.
- `core/ai_voice.py` — `AiVoices` service for the window (base models once, effects, preview,
  add voice) + download specs (ContentVec, RMVPE, the free Tsukuyomi-chan voice);
  `ui/voice_dialog.py` — Add voice… dialog.
- `core/coreml_cache.py` — `with_model_cache()`: a persistent CoreML compile cache per model session
  in ~/Library/Caches/FaceSwap Live/CoreML; every CoreML session must go through it (D56).
- `core/audio_io.py` — the only way to open/close audio streams, list devices and rescan:
  one lock, because PortAudio is not thread-safe; Test clip record/play (D55).
- `core/audio_volume.py` — output volume / mute of a device via CoreAudio (ctypes): the voice
  changer sets BlackHole to 100 % (D52).
- `core/helper_apps.py` — BlackHole / OBS: installed checks, SHA256-pinned downloads,
  `.pkg` install behind the macOS admin prompt, OBS `.dmg` copy, PortAudio rescan (D51);
  `ui/call_setup.py` — Help → Voice and Camera for Calls… (status + Install buttons).
- `core/mouth_mask.py` — mouth mask geometry from the 106 landmarks (`OUTER_LIPS`), `cut_out`
  (pure numpy/OpenCV, unit-tested).
- `core/enhancer.py` — `Enhancer` adapter, `OnnxFaceEnhancer` (GPEN-BFR-256, GFPGAN 1.4; FFHQ
  alignment), `enhance_face()` (blends only inside the swap mask) (D31).
- `core/model_catalog.py` — download manifest, SHA256-verified `install()`, `missing_required()`,
  local inswapper FP16 build; used by the app's download dialog and `scripts/download_models.py`
  (D32).
- `core/pipeline.py` — `Pipeline` (processing thread, SwapJob, publish in order), `Presenter`.
- `output/virtual_cam.py` — `VirtualCamSink` (OBS Virtual Camera via pyvirtualcam, BGR, fixed
  30 fps, `VirtualCamError` with how-to-fix hints); `output/recorder.py` — `Recorder` (PyAV: libx264 + AAC, mic via sounddevice, `RecordingError`). Both match the
  window's small `FrameSink` protocol (start / submit / stop).
- `ui/download_dialog.py` (confirm + progress), `ui/swap_switch.py` (Original | Swapped),
- `ui/main_window.py`, `ui/source_gallery.py` (thumbnail strip), `ui/video_widget.py`,
  `ui/overlay.py`, `ui/bridge.py` — Qt only, no processing logic.
- `utils/fps.py`, `utils/timing.py`, `utils/image.py`.

## Error model
Core raises typed exceptions (`CameraError`, `CameraPermissionError`, `ModelNotFoundError`,
`NoFaceFoundError`, `VirtualCamUnavailableError`). Worker threads catch, log and publish an error
state instead of dying silently; UI shows a human-readable message with the fix.
