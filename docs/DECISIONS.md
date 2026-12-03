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
