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

Per swap model (core.swap_models, D48) the M3 Pro reference times differ: HyperSwap is 41 ms on
the GPU and 61 ms on the ANE but pastes a 256 px crop (+12.5 ms per frame). The Mac's speed is
measured / reference of the SAME model, the formulas use that model's reference times:

| M3 Pro, measured (fps)      | inswapper    | HyperSwap   | model                         |
|-----------------------------|--------------|-------------|-------------------------------|
| Low latency                 | 16.8         | 18.8        | 1000 / (gpu + extra)          |
| Smooth                      | 23.1         | 28.3        | 0.9 x (GPU rate + ANE rate)   |
| + occlusion (XSeg, GPU)     | 14.9 / 19.3  | 18.5 / 27.1 | x 0.92                        |
| + face parsing (ANE)        | 16.8         | 15.8 / 18.2 | ≤ 0.9 x 1000 / (55 ms on ANE) |
| + both masks                | 13.7         | 13.1 / 18.7 | x 0.8 more                    |

(a / b = Low latency / Smooth.) The ANE work of GPEN and of face parsing adds up.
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
from faceswap.core.swap_models import DEFAULT_SWAP_MODEL, find_swap_model
from faceswap.core.swapper import Swapper

logger = logging.getLogger(__name__)

OVERHEAD = 1.08  # GFPGAN: hand-off around the enhancer on the GPU
PARALLEL_EFFICIENCY = 0.9  # two compute units never add up fully
DETECT_ON_GPU_MS = 3.0  # Smooth / GPEN move the detector onto the GPU
CAMERA_FPS = 30.0
SLOW_FPS = 10.0  # below this a hint turns amber
OCCLUSION_FACTOR = 0.92  # XSeg on the GPU next to the swap
PARSING_ANE_MS = 55.0  # BiSeNet + its share of the ANE next to the detector, M3 Pro
BOTH_MASKS_FACTOR = 0.8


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


def estimate_fps(
    mode_id: str,
    enhancer_id: str,
    timings: SwapTimings,
    model_id: str = DEFAULT_SWAP_MODEL,
    *,
    occlusion: bool = False,
    parsing: bool = False,
) -> float:
    """Expected output FPS on this Mac for a swap model + mode + enhancer ("off" = none) + masks;
    `timings` were measured with that swap model."""
    ref = find_swap_model(model_id) or find_swap_model(DEFAULT_SWAP_MODEL)
    assert ref is not None
    gpu = timings.gpu_ms
    ane = timings.ane_ms
    gpu_scale = gpu / ref.ref_gpu_ms
    ane_scale = ane / ref.ref_ane_ms if ane > 0 else gpu_scale
    extra = ref.ref_extra_ms * gpu_scale
    mode = find_mode(mode_id)
    info = find_enhancer(enhancer_id)
    ane_load_ms = PARSING_ANE_MS * ane_scale if parsing else 0.0  # per output frame
    if info is None:
        if mode.id == "smooth" and ane > 0:
            fps = PARALLEL_EFFICIENCY * (
                1000.0 / (gpu + DETECT_ON_GPU_MS + extra) + 1000.0 / (ane + extra)
            )
        else:
            fps = 1000.0 / (gpu + extra)
    elif info.neural_engine:  # GPEN: its own stage on the ANE, detector on the GPU
        ane_load_ms += info.ref_ms * ane_scale
        fps = 1000.0 / (gpu + DETECT_ON_GPU_MS + extra)
    else:  # GFPGAN: right after the swap on the GPU
        enhance_ms = info.ref_ms * gpu_scale
        fps = 1000.0 / (gpu + enhance_ms * OVERHEAD + extra)
    if occlusion:
        fps *= OCCLUSION_FACTOR
    if ane_load_ms > 0:
        fps = min(fps, PARALLEL_EFFICIENCY * 1000.0 / ane_load_ms)
    if occlusion and parsing:
        fps *= BOTH_MASKS_FACTOR
    fps = min(fps, CAMERA_FPS)
    if mode.max_fps > 0:
        fps = min(fps, mode.max_fps)
    return fps
