# FaceSwap Live

Real-time face swap for the MacBook webcam (Apple Silicon). Replaces your face in the live camera
feed with a face from a photo and sends the result to a preview window, a virtual camera
(Zoom, Google Meet, Discord via OBS Virtual Camera) or an mp4 file.

> **Status:** early development — see [docs/PLAN.md](docs/PLAN.md).

## ⚠️ Responsible use
- Use **only your own face** or faces of people who have given **explicit consent**.
- Do not use this software to impersonate, deceive, harass or defraud anyone. Tell the people you
  talk to when you are using a swapped face.
- The `inswapper_128` model and the insightface `buffalo_l` models are released for
  **non-commercial research use only**. Check each model's license before use. This project does not
  distribute any models.

## Requirements
- macOS on Apple Silicon (developed on M3 Pro)
- Python 3.11 (newer versions are not supported by insightface)
- [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- Optional: [OBS Studio](https://obsproject.com/) for the virtual camera output

## Installation
```bash
git clone <repo-url> faceswap-live && cd faceswap-live
uv sync                                      # creates .venv with Python 3.11 and all dependencies
uv run python scripts/check_env.py           # checks CoreML provider availability
uv run python scripts/download_models.py     # downloads models into models/ (shows sizes, verifies SHA256)
```

## Run
```bash
uv run python -m faceswap
```

### Camera permission
On first run macOS asks for camera access for the app you launch from (Terminal, iTerm, PyCharm…).
If the preview stays black or the camera can't be opened:
**System Settings → Privacy & Security → Camera →** enable your terminal/IDE, then restart it.

### Virtual camera
1. Install OBS Studio, open it once and click **Start Virtual Camera** (approve the system extension
   when asked), then close OBS.
2. In FaceSwap Live enable **Virtual camera**.
3. In Zoom / Meet / Discord select **OBS Virtual Camera** (restart the app if it is not listed).

## Development
```bash
uv run pytest -q
uv run ruff format . && uv run ruff check --fix .
uv run mypy src
```
Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Decisions: [docs/DECISIONS.md](docs/DECISIONS.md)
