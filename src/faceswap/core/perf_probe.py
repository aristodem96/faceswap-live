"""Measure the swap speed on THIS Mac and estimate FPS per mode / enhancer (DECISIONS D45).

Every Mac measures itself once: a few warm `generate()` calls of the swap model on the GPU and on
the Neural Engine (~1-3 s, while the camera is off). FPS of each mode and enhancer is then derived
from these two numbers with a simple model calibrated on the M3 Pro, where the full pipeline was
measured (scripts/benchmark.py and live):

| M3 Pro reference                          | model                              | real      |
|-------------------------------------------|------------------------------------|-----------|
| swap 54 ms GPU, 120 ms ANE                | measured here                      |           |
| Low latency                               | 1000 / (gpu x 1.08)                | 17.1 fps  |
| Smooth (GPU + ANE workers, detector GPU)  | 0.9 x (1000/(gpu+3) + 1000/ane)    | 21-24 fps |
| + GPEN (own stage on the ANE, ~70 ms)     | min(GPU path, 0.9 x 1000 / gpen)   | 12-13 fps |
| + GFPGAN (on the GPU after the swap)      | 1000 / ((gpu + gfpgan) x 1.08)     | ~6 fps    |
| Light                                     | min(Low latency, 15)               | 15.0 fps  |

Enhancer costs are scaled from the M3 Pro by the measured swap time on the same compute unit.
"""

from __future__ import annotations

import logging
import statistics
import threading
import time
from dataclasses import dataclass

import numpy as np

from faceswap.core.enhancer import find_enhancer
from faceswap.core.model_hub import find_mode
from faceswap.core.swapper import Swapper

logger = logging.getLogger(__name__)

REF_GPU_SWAP_MS = 54.0  # M3 Pro, inswapper FP16
REF_ANE_SWAP_MS = 120.0
OVERHEAD = 1.08  # detect hand-off, align, paste-back around the GPU swap
PARALLEL_EFFICIENCY = 0.9  # two compute units never add up fully
DETECT_ON_GPU_MS = 3.0  # Smooth / GPEN move the detector onto the GPU
CAMERA_FPS = 30.0
SLOW_FPS = 10.0  # below this a hint turns amber


@dataclass(frozen=True, slots=True)
class SwapTimings:
    gpu_ms: float
    ane_ms: float = 0.0  # 0 = not measured (the Neural Engine model failed to load)


def time_generate(
    swapper: Swapper, runs: int = 8, warmup: int = 2, cancel: threading.Event | None = None
) -> float | None:
    """Median ms of `swapper.generate()` on a synthetic face; None if cancelled."""
    rng = np.random.default_rng(0)
    size = swapper.crop_size
    aligned = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    embedding = rng.standard_normal(512).astype(np.float32)
    latent = swapper.source_latent(embedding / np.linalg.norm(embedding))
    samples: list[float] = []
    for i in range(warmup + runs):
        if cancel is not None and cancel.is_set():
            return None
        t0 = time.perf_counter()
        swapper.generate(aligned, latent)
        if i >= warmup:
            samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def estimate_fps(mode_id: str, enhancer_id: str, timings: SwapTimings) -> float:
    """Expected output FPS on this Mac for a mode + enhancer ("off" = none)."""
    gpu = timings.gpu_ms
    ane = timings.ane_ms
    ane_scale = ane / REF_ANE_SWAP_MS if ane > 0 else gpu / REF_GPU_SWAP_MS
    mode = find_mode(mode_id)
    info = find_enhancer(enhancer_id)
    if info is None:
        if mode.id == "smooth" and ane > 0:
            fps = PARALLEL_EFFICIENCY * (1000.0 / (gpu + DETECT_ON_GPU_MS) + 1000.0 / ane)
        else:
            fps = 1000.0 / (gpu * OVERHEAD)
    elif info.neural_engine:  # GPEN: its own stage on the ANE, detector on the GPU
        enhance_ms = info.ref_ms * ane_scale
        gpu_path = 1000.0 / ((gpu + DETECT_ON_GPU_MS) * OVERHEAD)
        fps = min(gpu_path, PARALLEL_EFFICIENCY * 1000.0 / enhance_ms)
    else:  # GFPGAN: right after the swap on the GPU
        enhance_ms = info.ref_ms * gpu / REF_GPU_SWAP_MS
        fps = 1000.0 / ((gpu + enhance_ms) * OVERHEAD)
    fps = min(fps, CAMERA_FPS)
    if mode.max_fps > 0:
        fps = min(fps, mode.max_fps)
    return fps
