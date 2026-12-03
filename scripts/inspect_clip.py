"""Replay a recorded clip through the real pipeline (synchronously, every frame) for visual tuning.

Writes a side-by-side video  original | swapped | |difference| x3  and PNG frames, so blending
artifacts (edges, flicker at the sides when turning the head) can be inspected frame by frame and
different mask settings compared on identical input.

Usage:
    uv run python scripts/inspect_clip.py recordings/clip.mp4 [--mask outline|oval]
        [--mouth [--mouth-size 130] [--mouth-blur 15]] [--source PHOTO] [--out DIR] [--every 10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from faceswap.config import AppConfig, default_config_path
from faceswap.core.capture import CapturedFrame
from faceswap.core.detector import lazy_face_detector
from faceswap.core.frame_slot import LatestSlot
from faceswap.core.landmarks import lazy_face_landmarker
from faceswap.core.models import default_models_dir
from faceswap.core.pipeline import (
    Pipeline,
    PipelineSettings,
    mouth_feather_from_percent,
    mouth_size_from_percent,
)
from faceswap.core.source_faces import lazy_face_embedder, load_source_face
from faceswap.core.swap_models import lazy_face_swapper

PANEL = (640, 360)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("clip", type=Path)
    parser.add_argument("--mask", choices=["outline", "oval"], default="outline")
    parser.add_argument("--mouth", action="store_true", help="keep the real mouth (M5)")
    parser.add_argument("--mouth-size", type=int, default=130, help="%% of the lip contour")
    parser.add_argument("--mouth-blur", type=int, default=15, help="soft edge, %% of mouth width")
    parser.add_argument("--source", type=Path, default=None, help="default: photo from config")
    parser.add_argument("--out", type=Path, default=None, help="default: <clip>_<mask>/")
    parser.add_argument("--every", type=int, default=10, help="save every N-th frame as PNG")
    args = parser.parse_args()

    config = AppConfig.load(default_config_path())
    source_path = args.source or Path(config.source_path)
    suffix = f"{args.mask}_mouth" if args.mouth else args.mask
    out_dir = args.out or args.clip.with_name(f"{args.clip.stem}_{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)

    models = default_models_dir()
    detector, landmarker = lazy_face_detector(models), lazy_face_landmarker(models)
    swapper, embedder = (
        lazy_face_swapper(models, model_id=config.swap_model),
        lazy_face_embedder(models),
    )
    det, emb = detector.wait(), embedder.wait()
    if det is None or emb is None or swapper.wait() is None or landmarker.wait() is None:
        print("Models failed to load", file=sys.stderr)
        return 1
    source = load_source_face(source_path, det, emb)
    pipeline = Pipeline(
        LatestSlot(),
        LatestSlot(),
        detector=detector,
        landmarker=landmarker,
        swapper=swapper,
        settings=PipelineSettings(
            detect_faces=True,
            swap=True,
            source=source,
            mask_shape=args.mask,
            mouth_mask=args.mouth,
            mouth_size=mouth_size_from_percent(args.mouth_size),
            mouth_feather=mouth_feather_from_percent(args.mouth_blur),
        ),
    )  # not started → process() runs inline, exactly the production stages

    cap = cv2.VideoCapture(str(args.clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(
        str(out_dir / "compare.mp4"),
        cv2.VideoWriter.fourcc(*"mp4v"),
        fps,
        (PANEL[0] * 3, PANEL[1]),
    )
    seq = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        seq += 1
        frame = CapturedFrame(seq, int(seq / fps * 1e9), np.ascontiguousarray(image))
        result = pipeline.process(frame)
        assert result is not None
        diff = cv2.absdiff(result.image, image)
        diff = np.clip(diff.astype(np.uint16) * 3, 0, 255).astype(np.uint8)
        panels = [
            cv2.resize(x, PANEL, interpolation=cv2.INTER_AREA) for x in (image, result.image, diff)
        ]
        for face in result.faces:
            pts = face.kps * (PANEL[0] / image.shape[1])
            for x, y in pts:
                cv2.circle(panels[2], (int(x), int(y)), 2, (0, 255, 0), -1)
        cv2.putText(panels[0], f"#{seq}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        row = np.hstack(panels)
        writer.write(row)
        if seq % args.every == 0:
            cv2.imwrite(str(out_dir / f"frame_{seq:04d}.png"), row)
    writer.release()
    print(f"{seq} frames → {out_dir}/compare.mp4 (+ PNG every {args.every} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
