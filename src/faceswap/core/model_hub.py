"""Which models run where, per user choice: swap model + performance mode (DECISIONS D25).

Measured on M3 Pro, 1 face, synthetic 1280x720@30 (scripts/benchmark.py):

| Mode        | Swap workers          | Detector | Output  | Picture delay |
|-------------|-----------------------|----------|---------|---------------|
| low_latency | GPU                   | ANE      | ~17 fps | ~90 ms        |
| smooth      | GPU + Neural Engine   | GPU      | ~23 fps | ~175 ms       |
| light       | GPU, capped at 15 fps | ANE      | ≤15 fps | ~90 ms        |

"light" (D44) is low_latency capped at 15 fps = exactly every 2nd frame of a 30 fps camera (an
even cadence; 18 fps would alternate 33/66 ms steps and judder). It leaves the GPU idle part of
the time: cooler, no throttling on a fanless MacBook Air, more room for the call app. Base chips
get it by default on the first start.

Enhancer (M7, D31, D35): GPEN runs on the Neural Engine as a separate stage next to the GPU swap,
in both modes. The detector moves to the GPU (+3 ms there) and smooth drops its ANE swap worker,
so the ANE is free for GPEN; both modes then run the same layout (~14 fps, ~215 ms). GFPGAN is too
slow on the ANE and runs on the GPU right after the swap.

The app does not delay audio, so in calls "smooth" desyncs lips by ~175 ms; "low_latency" stays
within the usual lip-sync tolerance. Hence it is a user choice, default low_latency.

The hub caches every LazyModel it creates (CoreML compilation takes seconds), so switching back
and forth is instant after the first time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from faceswap.core.detector import Detector, lazy_face_detector
from faceswap.core.enhancer import (
    ENHANCERS,
    Enhancer,
    EnhancerInfo,
    find_enhancer,
    lazy_face_enhancer,
)
from faceswap.core.face_masks import (
    OCCLUDER_FILE,
    PARSER_FILE,
    Masker,
    lazy_face_parser,
    lazy_occluder,
)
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
from faceswap.core.system_info import TIER_BASE, TIER_PRO, MacInfo, Requirement


@dataclass(frozen=True, slots=True)
class PerformanceMode:
    id: str
    label: str
    description: str
    detector_device: str  # "ane" | "gpu" | "cpu"
    swap_units: tuple[str, ...]  # CoreML MLComputeUnits per generation worker
    enhancer_units: str  # for enhancers that can use the Neural Engine (EnhancerInfo)
    requirement: Requirement
    max_fps: float = 0.0  # 0 = no cap


PERFORMANCE_MODES: tuple[PerformanceMode, ...] = (
    PerformanceMode(
        id="low_latency",
        label="Low latency",
        description="One swap worker on the GPU, detector on the Neural Engine. "
        "~17 fps, ~90 ms delay: lips stay in sync with audio in calls.",
        detector_device="ane",
        swap_units=("CPUAndGPU",),
        enhancer_units="CPUAndNeuralEngine",
        requirement=Requirement(
            TIER_BASE, 8, "M1+ · 8 GB · ~11-17 fps", "Best for calls: lips in sync."
        ),
    ),
    PerformanceMode(
        id="smooth",
        label="Smooth",
        description="Two swap workers (GPU + Neural Engine), detector on the GPU. "
        "~23 fps, but ~175 ms delay: noticeable lip-sync offset in calls. "
        "With GPEN it runs like Low latency (GPEN takes the Neural Engine).",
        detector_device="gpu",
        swap_units=("CPUAndGPU", "CPUAndNeuralEngine"),
        enhancer_units="CPUAndNeuralEngine",  # replaces the ANE swap worker (D35)
        requirement=Requirement(
            TIER_PRO,
            16,
            "M Pro+ · 16 GB · ~20-24 fps",
            "On base chips (MacBook Air) ~15-18 fps; uses both the GPU and the Neural Engine.",
        ),
    ),
    PerformanceMode(
        id="light",
        label="Light",
        description="Like Low latency, capped at an even 15 fps: steady and cool on a MacBook Air, "
        "leaves GPU time for the call app. ~90 ms delay, lips in sync.",
        detector_device="ane",
        swap_units=("CPUAndGPU",),
        enhancer_units="CPUAndNeuralEngine",
        requirement=Requirement(
            TIER_BASE, 8, "M1+ · 8 GB · steady 15 fps", "Made for MacBook Air and base chips."
        ),
        max_fps=15.0,
    ),
)
DEFAULT_MODE = PERFORMANCE_MODES[0].id


def find_mode(mode_id: str) -> PerformanceMode:
    return next((m for m in PERFORMANCE_MODES if m.id == mode_id), PERFORMANCE_MODES[0])


def recommended_mode(mac: MacInfo) -> str:
    """Default mode for a first start: Light on base chips, Low latency otherwise."""
    return "light" if mac.tier == TIER_BASE else DEFAULT_MODE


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
        self._enhancers: dict[tuple[str, str], LazyModel[Enhancer]] = {}
        self._occluder: LazyModel[Masker] | None = None
        self._parser: LazyModel[Masker] | None = None
        self._fixed_embedder = embedder
        self.embedder = embedder or lazy_face_embedder(models_dir)

    def reset(self) -> None:
        """Forget every cached model (e.g. after downloading missing files: a LazyModel that
        failed is never retried). Fixed (test) models stay."""
        self._detectors.clear()
        self._landmarkers.clear()
        self._swappers.clear()
        self._enhancers.clear()
        self._occluder = self._parser = None
        self.embedder = self._fixed_embedder or lazy_face_embedder(self.models_dir)

    def available_models(self) -> list[SwapModelInfo]:
        return available_swap_models(self.models_dir)

    def enhancer_units(self, enhancer_id: str, mode_id: str) -> str | None:
        """Compute units for this enhancer in this mode; None when the enhancer is off/unknown."""
        info = find_enhancer(enhancer_id)
        if info is None:
            return None
        return find_mode(mode_id).enhancer_units if info.neural_engine else "CPUAndGPU"

    def detector_device(self, mode_id: str, enhancer_id: str = "off") -> str:
        """The mode's detector device, moved to the GPU when the enhancer uses the ANE."""
        device = find_mode(mode_id).detector_device
        if device == "ane" and self.enhancer_units(enhancer_id, mode_id) == "CPUAndNeuralEngine":
            return "gpu"
        return device

    def detector(self, mode_id: str, enhancer_id: str = "off") -> LazyModel[Detector]:
        if self._fixed_detector is not None:
            return self._fixed_detector
        device = self.detector_device(mode_id, enhancer_id)
        if device not in self._detectors:
            self._detectors[device] = lazy_face_detector(
                self.models_dir,
                det_size=self._det_size,
                det_thresh=self._det_thresh,
                device=device,
            )
        return self._detectors[device]

    def landmarker(self, mode_id: str, enhancer_id: str = "off") -> LazyModel[Landmarker] | None:
        """Runs on the detector's compute unit. With a fixed (test) detector and no fixed
        landmarker there is none: paste-back then uses the default ellipse mask."""
        if self._fixed_landmarker is not None or self._fixed_detector is not None:
            return self._fixed_landmarker
        device = self.detector_device(mode_id, enhancer_id)
        if device not in self._landmarkers:
            self._landmarkers[device] = lazy_face_landmarker(self.models_dir, device=device)
        return self._landmarkers[device]

    def swap_units(self, mode_id: str, enhancer_id: str = "off") -> tuple[str, ...]:
        """The mode's swap workers, minus the Neural Engine one when the enhancer uses the ANE
        (two models on the ANE take turns: slower than GPEN alone there, D35)."""
        units = find_mode(mode_id).swap_units
        if self.enhancer_units(enhancer_id, mode_id) == "CPUAndNeuralEngine":
            units = tuple(u for u in units if u != "CPUAndNeuralEngine") or units[:1]
        return units

    def swappers(
        self, model_id: str, mode_id: str, enhancer_id: str = "off"
    ) -> list[LazyModel[Swapper]]:
        """[primary, *extra workers] for this model, mode and enhancer."""
        if self._fixed_swapper is not None:
            return [self._fixed_swapper]
        resolved = resolve_swap_model(model_id, self.models_dir).id
        result = []
        for units in self.swap_units(mode_id, enhancer_id):
            key = (resolved, units)
            if key not in self._swappers:
                self._swappers[key] = lazy_face_swapper(
                    self.models_dir, model_id=resolved, compute_units=units
                )
            result.append(self._swappers[key])
        return result

    def available_enhancers(self) -> list[EnhancerInfo]:
        return [e for e in ENHANCERS if e.is_available(self.models_dir)]

    def enhancer(self, enhancer_id: str, mode_id: str) -> LazyModel[Enhancer] | None:
        """Cached enhancer for this mode (one enhance worker). None for "off", unknown ids and
        enhancers whose file is missing."""
        info = find_enhancer(enhancer_id)
        units = self.enhancer_units(enhancer_id, mode_id)
        if info is None or units is None or not info.is_available(self.models_dir):
            return None
        key = (enhancer_id, units)
        if key not in self._enhancers:
            self._enhancers[key] = lazy_face_enhancer(
                self.models_dir, enhancer_id, compute_units=units
            )
        return self._enhancers[key]

    # AI masks (D48): one instance each, shared by all swap workers: XSeg on the GPU, BiSeNet on
    # the Neural Engine (it must not use the GPU). None while the file is missing.

    def occluder(self) -> LazyModel[Masker] | None:
        if not (self.models_dir / OCCLUDER_FILE).is_file():
            return None
        if self._occluder is None:
            self._occluder = lazy_occluder(self.models_dir)
        return self._occluder

    def face_parser(self) -> LazyModel[Masker] | None:
        if not (self.models_dir / PARSER_FILE).is_file():
            return None
        if self._parser is None:
            self._parser = lazy_face_parser(self.models_dir)
        return self._parser
