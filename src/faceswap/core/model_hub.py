"""Which models run where, per user choice: swap model + performance mode (DECISIONS D25).

Measured on M3 Pro, 1 face, synthetic 1280x720@30 (scripts/benchmark.py):

| Mode        | Swap workers          | Detector | Output  | Picture delay |
|-------------|-----------------------|----------|---------|---------------|
| low_latency | GPU                   | ANE      | ~17 fps | ~90 ms        |
| smooth      | GPU + Neural Engine   | GPU      | ~23 fps | ~175 ms       |

The app does not delay audio, so in calls "smooth" desyncs lips by ~175 ms; "low_latency" stays
within the usual lip-sync tolerance. Hence it is a user choice, default low_latency.

The hub caches every LazyModel it creates (CoreML compilation takes seconds), so switching back
and forth is instant after the first time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from faceswap.core.detector import Detector, lazy_face_detector
from faceswap.core.landmarks import Landmarker, lazy_face_landmarker
from faceswap.core.models import LazyModel
from faceswap.core.source_faces import Embedder, lazy_face_embedder
from faceswap.core.swap_models import (
    SwapModelInfo,
    available_swap_models,
    lazy_face_swapper,
    resolve_swap_model,
)
from faceswap.core.swapper import Swapper


@dataclass(frozen=True, slots=True)
class PerformanceMode:
    id: str
    label: str
    description: str
    detector_device: str  # "ane" | "gpu" | "cpu"
    swap_units: tuple[str, ...]  # CoreML MLComputeUnits per generation worker


PERFORMANCE_MODES: tuple[PerformanceMode, ...] = (
    PerformanceMode(
        id="low_latency",
        label="Low latency",
        description="One swap worker on the GPU, detector on the Neural Engine. "
        "~17 fps, ~90 ms delay: lips stay in sync with audio in calls.",
        detector_device="ane",
        swap_units=("CPUAndGPU",),
    ),
    PerformanceMode(
        id="smooth",
        label="Smooth",
        description="Two swap workers (GPU + Neural Engine), detector on the GPU. "
        "~23 fps, but ~175 ms delay: noticeable lip-sync offset in calls.",
        detector_device="gpu",
        swap_units=("CPUAndGPU", "CPUAndNeuralEngine"),
    ),
)
DEFAULT_MODE = PERFORMANCE_MODES[0].id


def find_mode(mode_id: str) -> PerformanceMode:
    return next((m for m in PERFORMANCE_MODES if m.id == mode_id), PERFORMANCE_MODES[0])


class ModelHub:
    """Creates and caches LazyModels. Fixed models (tests) override the corresponding choice."""

    def __init__(
        self,
        models_dir: Path,
        *,
        det_size: int,
        det_thresh: float,
        detector: LazyModel[Detector] | None = None,
        swapper: LazyModel[Swapper] | None = None,
        embedder: LazyModel[Embedder] | None = None,
        landmarker: LazyModel[Landmarker] | None = None,
    ) -> None:
        self.models_dir = models_dir
        self._det_size = det_size
        self._det_thresh = det_thresh
        self._fixed_detector = detector
        self._fixed_swapper = swapper
        self._detectors: dict[str, LazyModel[Detector]] = {}
        self._fixed_landmarker = landmarker
        self._landmarkers: dict[str, LazyModel[Landmarker]] = {}
        self._swappers: dict[tuple[str, str], LazyModel[Swapper]] = {}
        self.embedder = embedder or lazy_face_embedder(models_dir)

    def available_models(self) -> list[SwapModelInfo]:
        return available_swap_models(self.models_dir)

    def detector(self, mode_id: str) -> LazyModel[Detector]:
        if self._fixed_detector is not None:
            return self._fixed_detector
        device = find_mode(mode_id).detector_device
        if device not in self._detectors:
            self._detectors[device] = lazy_face_detector(
                self.models_dir,
                det_size=self._det_size,
                det_thresh=self._det_thresh,
                device=device,
            )
        return self._detectors[device]

    def landmarker(self, mode_id: str) -> LazyModel[Landmarker] | None:
        """Runs on the detector's compute unit. With a fixed (test) detector and no fixed
        landmarker there is none: paste-back then uses the default ellipse mask."""
        if self._fixed_landmarker is not None or self._fixed_detector is not None:
            return self._fixed_landmarker
        device = find_mode(mode_id).detector_device
        if device not in self._landmarkers:
            self._landmarkers[device] = lazy_face_landmarker(self.models_dir, device=device)
        return self._landmarkers[device]

    def swappers(self, model_id: str, mode_id: str) -> list[LazyModel[Swapper]]:
        """[primary, *extra workers] for this model and mode."""
        if self._fixed_swapper is not None:
            return [self._fixed_swapper]
        resolved = resolve_swap_model(model_id, self.models_dir).id
        result = []
        for units in find_mode(mode_id).swap_units:
            key = (resolved, units)
            if key not in self._swappers:
                self._swappers[key] = lazy_face_swapper(
                    self.models_dir, model_id=resolved, compute_units=units
                )
            result.append(self._swappers[key])
        return result
