# FaceSwap Live

Real-time face swap and voice changer for the MacBook webcam (Apple Silicon). Replaces your face
in the live camera feed with a face from a photo and shows the result in a preview window, sends
it to a virtual camera (FaceTime, Zoom, Google Meet, Discord… via OBS Virtual Camera) and records
it to an mp4 file with microphone sound.

- **Face swap** at 17-28 fps (M3 Pro, by mode): inswapper / HyperSwap on the Neural Engine, face
  enhancer, occlusion and mouth masks, color match.
- **Voice changer for calls** through a virtual microphone (BlackHole): instant pitch / timbre, or
  an **AI voice** (RVC v2 on onnxruntime) with lips kept in sync with the delayed voice.
- **Ready-made app**: a double-clickable `.app` / `.dmg`; models are downloaded on first start,
  after your confirmation.

**How to use it: [user guide](docs/GUIDE.md)** (every function, calls, voices, recipes, problems).

## ⚠️ Responsible use
- Use **only your own face and voice**, or faces and voices of people who have given **explicit
  consent** (or fictional / synthetic voices you are allowed to use).
- Do not use this software to impersonate, deceive, harass or defraud anyone, and never to pose
  as a real public figure. Tell the people you talk to when you are using a swapped face or voice.
- The models are released for **non-commercial research use only** (insightface `buffalo_l`,
  `inswapper_128`, GPEN, HyperSwap); GFPGAN is Apache-2.0 with NVIDIA-licensed parts, XSeg is
  GPL-3.0, BiSeNet MIT. Check each license before use. This repository does not contain any models.

## Requirements
- macOS 13+ on Apple Silicon (developed and measured on an M3 Pro). Intel Macs and
  Windows/Linux are not supported.
- Python 3.11 (newer versions are not supported by insightface)
- [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- 8 GB memory is enough without an enhancer (the app uses ~2.3 GB), 16 GB with one.
- Optional: [OBS Studio](https://obsproject.com/) 30+ for the virtual camera
  (`brew install --cask obs`)

## Install on another Mac (ready-made app)
1. Build the app once on the development Mac: `uv run python scripts/build_app.py` →
   `dist/FaceSwap-Live-<version>.dmg` (~380 MB).
2. Copy the .dmg to the other Mac (AirDrop, USB stick…), open it and drag **FaceSwap Live** to
   **Applications**.
3. First open: the app is not notarized by Apple (that needs a paid Developer ID), so macOS
   says it "may contain malware". Once per Mac, either:
   - try to open it, click **Done**, then System Settings → **Privacy & Security** → scroll to
     *Security* → **Open Anyway** → password → open again → **Open Anyway**; or
   - in Terminal: `xattr -dr com.apple.quarantine "/Applications/FaceSwap Live.app"`.
   (Right-click → Open no longer bypasses this since macOS 15.)
4. Allow the **camera** (and the **microphone** for recordings) when macOS asks.
5. The app lists the models with checkboxes and advice: needed ones are ticked (~690 MB),
   ★ marks the recommended set, extras can be added later (Help → Download Models…). To skip it, copy
   `~/Library/Application Support/FaceSwapLive/models` from a Mac that already has them
   (Help → Show Models Folder).
6. For calls: install OBS Studio on that Mac as well (see Virtual camera below).

Requirements: Apple Silicon, macOS 13+. Logs: Help → Show Log Folder. If model downloads fail,
check the connection from Terminal (HEAD requests only, nothing is downloaded):
`"/Applications/FaceSwap Live.app/Contents/MacOS/FaceSwap Live" --check-downloads`.

## Installation (from source)
```bash
git clone <repo-url> faceswap-live && cd faceswap-live
uv sync                                    # .venv with Python 3.11 and all dependencies
uv run python scripts/check_env.py         # checks that onnxruntime has the CoreML provider
```

### Models
On first start the app lists the missing models with checkboxes (file, source, size, license,
what each is good for; ★ = recommended) and downloads **only the ticked ones after you click
Download**. More later: Help → Download Models…. Every file is verified by SHA256. From a
terminal: `uv run python scripts/download_models.py` (★ models; `all` or names for others).

| Model | Size | Needed for |
|---|---|---|
| insightface `buffalo_l` | 289 MB | face detection, landmarks, recognition (required) |
| HyperSwap 1a 256 | 403 MB | the face swap (default; 256 px, sharper and faster than inswapper) |
| HyperSwap 1b 256 | 403 MB | optional: same model, other training; compare it live with 1a |
| HyperSwap 1c 256 | 403 MB | optional: same model, other training; compare it live with 1a |
| `inswapper_128` | 554 MB | optional older swap model (a faster FP16 copy is built locally) |
| GPEN-BFR-256 | 76 MB | optional face enhancer, offered when you pick it |
| GFPGAN 1.4 | 340 MB | optional, stronger and slower enhancer |
| XSeg | 70 MB | optional "Hands in front" occlusion mask |
| BiSeNet ResNet-18 | 53 MB | optional "Face shape (AI)" mask |

Optional models are offered with "(download N MB)" in their menu and downloaded only after you
confirm.

Models are stored in `models/` (not committed to git).

## Run
```bash
uv run python -m faceswap
```

1. Pick the camera and press **Start**.
2. **Add faces…** — add one or more photos (one clear, frontal face each). Click a thumbnail or
   press **1–9** to switch faces.
3. **Original / Swapped** (key **0**) switches between your real face and the swapped one.
4. Press **?** in the window for all shortcuts and tips.

### Settings in short
| Setting | What it does |
|---|---|
| Mode: **Low latency** | ~17 fps, ~90 ms delay: lips stay in sync with your voice. Use for calls. |
| Mode: **Smooth** | ~21 fps, ~175-270 ms delay: smoother picture, lips lag in calls. |
| Mode: **Light** | Low latency capped at a steady 15 fps: cooler, for MacBook Air / base chips (default there). |
| Model: **HyperSwap 256** (default) | Sharper face (256 px instead of 128) and ~2 fps faster than inswapper; Smooth ~28 fps on an M3 Pro. |
| Mask: **Oval** / Face outline / **Face shape (AI)** | Oval is the safest; the outline follows your jaw line; Face shape (AI) finds your skin, eyes, nose and lips pixel by pixel (hair over the forehead, ears and beard edge stay yours), −1-3 fps. |
| **Hands in front** | A hand, cup or microphone in front of your face stays visible instead of being painted over (~0-2 fps). |
| **Match color** | The swapped face takes your camera face's brightness and white balance: no seam at the neck. Free. |
| **Keep my mouth** | Shows your real mouth: natural speech and teeth. |
| **Sharpen** | Brings back fine detail the swap model softens (eyes, teeth, skin). Free. |
| **Combine** | Photos of the same person in the gallery become one, more accurate face. |
| **Enhance** | Re-renders the face sharper. GPEN ≈ −40 % FPS, GFPGAN ≈ −70 %. Best for recordings. |
| **Overlay** / Show faces | Debug info and face boxes in the preview only (never in the output). |

On the first start (camera off) the app times the face swap on your Mac for a few seconds and
then shows next to every Mode and Enhance option the expected speed, e.g. `~13 fps on this Mac`;
amber with ⚠ means it will be slow (under 10 fps) or needs more memory. Before that it shows
rough requirements (`M Pro+ · 16 GB`). Typical speed:

| Mac | Low latency | Smooth | Light | Enhance |
|---|---|---|---|---|
| M Pro / Max (M1 Pro and newer) | ~17 fps | ~21-24 fps | 15 fps | GPEN ok, GFPGAN for recordings |
| Base chip (MacBook Air, M1-M4) | ~11-14 fps | ~15-18 fps | ≤15 fps | GPEN slow, GFPGAN very slow |

The app uses a dark theme by default; **View → Appearance** switches to Light or Match System.
Settings are saved automatically (`~/Library/Application Support/FaceSwapLive/config.json`).

### Virtual camera (calls)
If OBS Studio is missing, the app offers to download and install it (210 MB) when you tick
**Virtual camera**, then opens it for step 1.

1. Install OBS Studio, open it once and click **Start Virtual Camera**. Allow the extension in
   **System Settings → General → Login Items & Extensions → Camera Extensions**, **restart the
   Mac**, then click **Stop Virtual Camera** and quit OBS (it does not need to run).
2. In FaceSwap Live tick **Virtual camera** and press **Start**; the overlay shows
   `VCam 30 fps OBS Virtual Camera`.
3. In the call app choose the camera **OBS Virtual Camera** (FaceTime: menu bar → **Video**).
   **WhatsApp:** use it in Chrome at web.whatsapp.com (the Mac app shows a black picture).

The virtual camera always sends 30 fps (the newest frame is repeated) without the overlay.

### Voice changer (calls)
1. The free virtual microphone **BlackHole 2ch** is needed. If it is missing, the app offers
   to install it when you tick **Change voice** (or Help → Voice and Camera for Calls…); macOS
   asks for your password. Manual way: `brew install --cask blackhole-2ch`, then restart the Mac.
2. In FaceSwap Live move **Pitch** (higher/lower voice) and **Timbre** (the voice's "size";
   move both to sound like another person). **Test** records 3 seconds and plays them changed.
3. Tick **Change voice** (works without the camera) and keep **Call in: Safari / FaceTime**.
   Switch to **Chrome, Zoom, Discord** only if you call from there and the other side does not
   hear you (in Safari/FaceTime that option gives silence). Pitch, Timbre, Test and Call in are
   active only while Change voice is on. In the call app choose the
   microphone **BlackHole 2ch**.
4. Safari / FaceTime: during the call open **Control Center → Mic Mode → Standard**
   (Voice Isolation does not work with a virtual microphone; once per app).

Adds ~45 ms to the voice (about the video's own delay). Help → **Voice and Camera for Calls…**
shows these steps in the app. Use only your own voice or that of people who agreed.

### AI voice (another person's or a character's voice)
- **Effect** next to Change voice: **Pitch / Timbre** (instant) or **AI: <voice>** (RVC v2).
  The first AI voice asks to download two shared models (ContentVec 378 MB, RMVPE 362 MB, MIT).
  The first start on a Mac prepares the GPU model for ~1-2 minutes (cached, later ~1 s); the call
  gets silence until the voice is ready, never your real voice.
- **Get a free voice (Tsukuyomi-chan)…**: an official free character voice (author's credit is
  shown; no politics or attacks on real people).
- **Add voice…**: pick an RVC v2 `.pth` (or a `.zip`) and its `.index` if there is one (Hugging
  Face: search "RVC v2"); tick that it is your voice, a voice you may use, or that its owner
  agreed. The app converts it in ~10 s.
- **Pitch** moves your voice into the voice's range (male → female voice about +12).
  **Similarity** (voices with an index): closer to the original voice; very high can slur.
- The AI voice reaches the call ~0.5 s after you speak. **Sync lips** (on by default) holds the
  virtual camera back by the same time so lips match. **Test** plays exactly what the call hears.

### Recording
**● Record** (or key **R**) records the output with sound from the default microphone into
`~/Movies/FaceSwap Live/faceswap_<date>_<time>.mp4`; **Recordings** shows the folder, opens it in
Finder or changes it. Picture and sound are placed by capture time, so lips are in sync in the
file in any mode. Video is H.264 (software encoder), audio AAC. While **Change voice** is on,
the changed voice is recorded.

## Troubleshooting
| Problem | Fix |
|---|---|
| Black preview / camera does not open | System Settings → Privacy & Security → **Camera** → enable the app you start from (Terminal, iTerm, PyCharm), restart it. |
| Recording has no sound / "No access to the microphone" | Same place → **Microphone**. |
| "Virtual camera is not available" | Do the OBS steps above. If OBS itself runs its virtual camera, stop it. |
| Call app does not list OBS Virtual Camera | Restart the Mac after approving the extension, then restart the call app. |
| **WhatsApp for Mac** shows a black picture | The WhatsApp app accepts only `420v` cameras and OBS publishes `32BGRA`. Call from **WhatsApp in Chrome** instead: web.whatsapp.com → link the phone → video call → camera **OBS Virtual Camera** (camera icon in the address bar). Works. |
| "No face in view" | Face the camera with even light; the swap pauses while no face is found. |
| Low FPS | Enhance → Off, Mode → Smooth, close other GPU-heavy apps. |

> Don't change the recorder to Apple's hardware encoders (`h264_videotoolbox`, `hvc1`): a hardware
> HEVC test crashed macOS on the development machine (see DECISIONS D40).

## Development
```bash
uv run pytest -q                                    # headless; real-model tests run if models exist
uv run ruff format . && uv run ruff check --fix .
uv run mypy src
uv run python scripts/benchmark.py --seconds 20     # FPS / latency on a synthetic camera
```
Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Decisions:
[docs/DECISIONS.md](docs/DECISIONS.md) · Plan: [docs/PLAN.md](docs/PLAN.md)

## License
FaceSwap Live is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE): free for
personal, research, hobby and other noncommercial use; commercial use is not allowed.
Vendored code keeps its own license: `src/faceswap/third_party/rvc` is MIT
([LICENSE](src/faceswap/third_party/rvc/LICENSE), RVC-Project). The models are not part of this
repository and have their own licenses (see Responsible use above).
