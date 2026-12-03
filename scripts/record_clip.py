"""Record a short raw camera clip for offline tuning (recordings/ is gitignored, never committed).

The clip is replayed through the real pipeline by `scripts/benchmark.py --video` and
`scripts/inspect_clip.py`, so mask/blending changes can be compared on exactly the same frames.

Usage:
    uv run python scripts/record_clip.py [--seconds 10] [--camera N] [--out recordings/clip.mp4]

While recording: turn your head slowly left/right, then quickly, look up/down, talk/smile.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from faceswap.config import AppConfig, default_config_path
from faceswap.core.capture import open_avfoundation

PROJECT_DIR = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--camera", type=int, default=None, help="default: camera from config")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "recordings" / "clip.mp4")
    args = parser.parse_args()

    config = AppConfig.load(default_config_path())
    index = config.camera_index if args.camera is None else args.camera
    cap = open_avfoundation(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.capture_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.capture_height)
    if not cap.isOpened():
        print(f"Cannot open camera {index} (check camera permission).", file=sys.stderr)
        return 1
    for _ in range(15):  # warm-up: exposure / white balance settle
        cap.read()
    ok, frame = cap.read()
    if not ok:
        print("Camera returned no frames.", file=sys.stderr)
        return 1
    h, w = frame.shape[:2]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.out), fourcc, 30.0, (w, h))
    print(f"Recording {args.seconds:.0f}s from camera {index} ({w}x{h}) → {args.out}")
    print("Turn your head left/right (slow, then fast), look up/down, talk.")
    t0 = time.perf_counter()
    frames = 0
    while time.perf_counter() - t0 < args.seconds:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        frames += 1
    writer.release()
    cap.release()
    print(f"Saved {frames} frames ({frames / (time.perf_counter() - t0):.1f} fps).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
