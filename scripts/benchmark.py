"""Reproducible end-to-end benchmark of the live pipeline (no window).

Runs the real LiveSession (capture thread → pipeline thread) with real models and reports output
fps, capture→result latency and per-stage timings (p50 / p95). By default the "camera" is
synthetic: a face photo moving and rotating on a 1280x720 canvas at 30 fps, so runs are
comparable between commits. `--camera N` uses a real camera instead.

Usage:
    uv run python scripts/benchmark.py [--seconds 20] [--camera N] [--source PHOTO]
        [--ane-worker] [--detector ane|gpu|cpu]
        [--enhancer gpen_bfr_256|gfpgan_1.4 [--enhancer-on gpu|ane]]
        [--model hyperswap_1a_256] [--occlusion] [--parsing] [--color-match]
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from faceswap.core.detector import lazy_face_detector
from faceswap.core.enhancer import ENHANCERS, lazy_face_enhancer
from faceswap.core.face_masks import lazy_face_parser, lazy_occluder
from faceswap.core.landmarks import lazy_face_landmarker
from faceswap.core.models import default_models_dir
from faceswap.core.pipeline import PipelineSettings, ProcessedFrame
from faceswap.core.session import LiveSession
from faceswap.core.source_faces import lazy_face_embedder, load_source_face, read_image
from faceswap.core.swap_models import DEFAULT_SWAP_MODEL, SWAP_MODELS, lazy_face_swapper

WIDTH, HEIGHT, FPS = 1280, 720, 30.0
FACE_PX = 260  # face size on the synthetic canvas (≈ webcam at arm's length)


def sample_photo() -> Path:
    import insightface

    return Path(insightface.__file__).parent / "data" / "images" / "t1.jpg"


class SyntheticCamera:
    """cv2.VideoCapture look-alike: one face patch moving along a Lissajous path, ±10° roll."""

    def __init__(self, patch: np.ndarray[Any, Any], fps: float = FPS) -> None:
        self._patch = patch
        self._period = 1.0 / fps
        self._next = time.perf_counter()
        self._t0 = self._next
        self._canvas = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, Any]:
        self._next += self._period
        delay = self._next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        t = time.perf_counter() - self._t0
        ph, pw = self._patch.shape[:2]
        cx = WIDTH / 2 + 250 * math.sin(2 * math.pi * 0.15 * t)
        cy = HEIGHT / 2 + 80 * math.sin(2 * math.pi * 0.23 * t)
        m = cv2.getRotationMatrix2D((pw / 2, ph / 2), 10 * math.sin(2 * math.pi * 0.3 * t), 1.0)
        m[0, 2] += cx - pw / 2
        m[1, 2] += cy - ph / 2
        frame = cv2.warpAffine(
            self._patch, m, (WIDTH, HEIGHT), dst=self._canvas.copy(),
            borderMode=cv2.BORDER_TRANSPARENT,
        )  # fmt: skip
        return True, frame

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        return {
            cv2.CAP_PROP_FRAME_WIDTH: WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT: HEIGHT,
            cv2.CAP_PROP_FPS: FPS,
        }.get(prop_id, 0.0)

    def release(self) -> None:
        pass


def face_patch(image: np.ndarray[Any, Any], bbox: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Square crop around the face (2.2x its size), scaled so the face is ~FACE_PX wide."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    side = max(x2 - x1, y2 - y1) * 2.2
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    scale = FACE_PX / (x2 - x1)
    m = np.array(
        [[scale, 0, side * scale / 2 - cx * scale], [0, scale, side * scale / 2 - cy * scale]]
    )
    size = int(side * scale)
    return np.asarray(cv2.warpAffine(image, m, (size, size), borderMode=cv2.BORDER_REFLECT))


def pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--seconds", type=float, default=20.0, help="measured duration")
    parser.add_argument("--warmup", type=float, default=3.0, help="unmeasured seconds first")
    parser.add_argument("--camera", type=int, default=None, help="use a real camera index")
    parser.add_argument("--source", type=Path, default=None, help="source face photo")
    parser.add_argument("--no-swap", action="store_true", help="detection only")
    parser.add_argument("--ane-worker", action="store_true", help="2nd swap worker on the ANE")
    parser.add_argument("--detector", choices=["ane", "gpu", "cpu"], default="ane")
    parser.add_argument("--enhancer", choices=[e.id for e in ENHANCERS], default=None)
    parser.add_argument("--enhancer-on", choices=["gpu", "ane"], default="gpu")
    parser.add_argument("--strength", type=float, default=0.7, help="enhancer blend 0..1")
    parser.add_argument("--max-fps", type=float, default=0.0, help="cap (Light mode: 15)")
    parser.add_argument("--model", choices=[m.id for m in SWAP_MODELS], default=DEFAULT_SWAP_MODEL)
    parser.add_argument("--occlusion", action="store_true", help="XSeg occlusion mask")
    parser.add_argument("--occlusion-on", choices=["ane", "gpu", "cpu"], default="gpu")
    parser.add_argument("--parsing", action="store_true", help="BiSeNet face-parsing mask (ANE)")
    parser.add_argument("--color-match", action="store_true", help="LAB color transfer")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    models = default_models_dir()
    detector = lazy_face_detector(models, device=args.detector)
    landmarker = lazy_face_landmarker(models, device=args.detector)
    swapper = lazy_face_swapper(models, model_id=args.model)
    extra = (
        [lazy_face_swapper(models, model_id=args.model, compute_units="CPUAndNeuralEngine")]
        if args.ane_worker
        else []
    )
    units_of = {"ane": "CPUAndNeuralEngine", "gpu": "CPUAndGPU", "cpu": "CPUOnly"}
    occluder = (
        lazy_occluder(models, compute_units=units_of[args.occlusion_on]) if args.occlusion else None
    )
    face_parser = lazy_face_parser(models) if args.parsing else None
    for mask_model in (occluder, face_parser):
        if mask_model is not None and mask_model.wait() is None:
            print(f"{mask_model.name}: {mask_model.error}", file=sys.stderr)
            return 1
    embedder = lazy_face_embedder(models)
    units = "CPUAndNeuralEngine" if args.enhancer_on == "ane" else "CPUAndGPU"
    enhancer = (
        lazy_face_enhancer(models, args.enhancer, compute_units=units) if args.enhancer else None
    )
    print("Loading models…", flush=True)
    if enhancer is not None and enhancer.wait() is None:
        print(f"{enhancer.name}: {enhancer.error}", file=sys.stderr)
        return 1
    det, emb = detector.wait(), embedder.wait()
    landmarker.wait()
    sw = None if args.no_swap else swapper.wait()
    for lazy in extra:
        lazy.wait()
    if det is None or emb is None or (sw is None and not args.no_swap):
        for m in (detector, embedder, swapper):
            if m.error is not None:
                print(f"{m.name}: {m.error}", file=sys.stderr)
        return 1

    photo = sample_photo()
    source = load_source_face(args.source or photo, det, emb)
    if args.camera is None:
        image = read_image(photo)
        target = max(det.detect(image), key=lambda f: float(f.bbox[2] - f.bbox[0]))
        patch = face_patch(image, target.bbox)
        factory: Any = lambda _index: SyntheticCamera(patch)  # noqa: E731
        label = f"synthetic {WIDTH}x{HEIGHT}@{FPS:.0f}"
    else:
        from faceswap.core.capture import open_avfoundation

        factory = open_avfoundation
        label = f"camera {args.camera}"

    results: list[ProcessedFrame] = []
    lock = threading.Lock()
    measuring = threading.Event()

    def on_result(r: ProcessedFrame) -> None:
        if measuring.is_set():
            with lock:
                results.append(r)

    session = LiveSession(
        args.camera or 0,
        width=WIDTH,
        height=HEIGHT,
        on_result=on_result,
        source_factory=factory,
        detector=detector,
        landmarker=landmarker,
        swapper=swapper,
        extra_swappers=extra,
        settings=PipelineSettings(
            detect_faces=True,
            swap=not args.no_swap,
            source=source,
            enhancer=enhancer,
            enhance_parallel=args.enhancer_on == "ane",
            enhance_strength=args.strength,
            max_fps=args.max_fps,
            mask_shape="parsing" if args.parsing else "oval",
            occluder=occluder,
            parser=face_parser,
            color_match=args.color_match,
        ),
    )
    session.start()
    try:
        time.sleep(args.warmup)
        dropped0 = session.pipeline.dropped_frames
        jobs0, stale0 = session.pipeline.dropped_jobs, session.pipeline.stale_results
        measuring.set()
        t0 = time.perf_counter()
        time.sleep(args.seconds)
        measuring.clear()
        elapsed = time.perf_counter() - t0
        dropped = session.pipeline.dropped_frames - dropped0
        dropped_jobs = session.pipeline.dropped_jobs - jobs0
        stale = session.pipeline.stale_results - stale0
        delay = session.pipeline.presenter_delay_ms
    finally:
        session.stop()

    with lock:
        done = list(results)
    if not done:
        print("No frames processed.", file=sys.stderr)
        return 1
    latency = [(r.t_done_ns - r.t_capture_ns) / 1e6 for r in done]
    stages: dict[str, list[float]] = {}
    for r in done:
        for name, ms in r.timings_ms.items():
            stages.setdefault(name, []).append(ms)
    with_face = sum(1 for r in done if r.faces)

    workers = "GPU+ANE" if extra else "GPU"
    enh = f", enhancer {args.enhancer} on {args.enhancer_on}" if args.enhancer else ""
    extras = [
        n
        for n, on in (
            ("occlusion", args.occlusion),
            ("parsing", args.parsing),
            ("color", args.color_match),
        )
        if on
    ]
    print(
        f"\n{label}, {elapsed:.1f}s, {args.model}, swap workers {workers}, "
        f"detector {args.detector}{enh}" + (f", masks: {'+'.join(extras)}" if extras else "")
    )
    print(f"  output fps      {len(done) / elapsed:6.1f}   (dropped {dropped} input frames)")
    print(f"  frames w/ face  {with_face / len(done):6.0%}")
    print(f"  not swapped     {dropped_jobs:6d}   detected frames (workers busy), stale {stale}")
    if delay:
        print(f"  presenter delay {delay:6.1f}   ms")
    print(f"  {'':16}{'p50':>7}{'p95':>8}  ms")
    print(f"  {'latency':16}{pct(latency, 50):7.1f}{pct(latency, 95):8.1f}")
    for name, values in stages.items():
        print(f"  {name:16}{pct(values, 50):7.1f}{pct(values, 95):8.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
