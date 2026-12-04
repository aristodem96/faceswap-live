"""Face detection: insightface SCRFD (`det_10g` from buffalo_l) behind a small typed API.

insightface's default det_size runs TWO scales (128 + 640) per frame — we always pass one size.

Runs on the Neural Engine (DECISIONS D23): on the GPU it is faster alone (10 ms @640) but has to
wait behind the ~56 ms swap generations sharing the GPU (45 ms p50, 64 ms p95). On the ANE it is
unaffected by the swap: 11 ms @320 full frame, and the pipeline mostly detects in a small ROI around
tracked faces (core.face_finder), where 320 input gives better landmark precision than 640 on the
full frame.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from faceswap.core.errors import ModelLoadError
from faceswap.core.models import LazyModel, import_insightface, require_files
from faceswap.core.ort_options import session_options

logger = logging.getLogger(__name__)

MODEL_PACK = "buffalo_l"  # subdirectory of the models dir (scripts/download_models.py)
DETECTION_MODEL = "det_10g.onnx"
DEFAULT_DET_SIZE = 320
COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndNeuralEngine"}
Provider = str | tuple[str, dict[str, str]]
DEFAULT_PROVIDERS: tuple[Provider, ...] = (
    ("CoreMLExecutionProvider", COREML_OPTIONS),
    "CPUExecutionProvider",
)


@dataclass(frozen=True, slots=True)
class DetectedFace:
    """Coordinates are in pixels of the frame passed to `detect()`."""

    bbox: NDArray[np.float32]  # (4,) x1, y1, x2, y2
    kps: NDArray[np.float32]  # (5, 2) left eye, right eye, nose, left mouth, right mouth
    score: float


class Detector(Protocol):
    def detect(self, image: NDArray[np.uint8]) -> list[DetectedFace]: ...


class FaceDetector:
    """insightface SCRFD (`det_10g.onnx`) loaded directly through `model_zoo` (DECISIONS D42).

    `FaceAnalysis(allowed_modules=["detection"])` first creates CoreML sessions for every model in
    buffalo_l and only then drops the unneeded ones (~1.8 s); loading the one file takes ~0.05 s
    with the same session setup. Falls back to FaceAnalysis if insightface's internals change.
    """

    def __init__(
        self,
        model_dir: Path,
        *,
        det_size: int = DEFAULT_DET_SIZE,
        det_thresh: float = 0.5,
        max_faces: int = 0,
        providers: tuple[Provider, ...] = DEFAULT_PROVIDERS,
    ) -> None:
        if det_size % 32 != 0 or det_size <= 0:
            raise ValueError(f"det_size must be a positive multiple of 32, got {det_size}")
        require_files(model_dir, [DETECTION_MODEL])
        import_insightface()

        t0 = time.perf_counter()
        try:
            self._model = _load_scrfd(model_dir, det_size, det_thresh, providers)
        except Exception as exc:
            raise ModelLoadError(
                f"Cannot initialize face detector from {model_dir}: {exc}"
            ) from exc
        self._max_faces = max_faces
        self.det_size = det_size
        self.providers: list[str] = list(self._model.session.get_providers())
        logger.info(
            "Face detector ready in %.1fs: det_size=%d providers=%s",
            time.perf_counter() - t0,
            det_size,
            self.providers,
        )

    @property
    def provider_label(self) -> str:
        return self.providers[0].removesuffix("ExecutionProvider") if self.providers else "?"

    def detect(self, image: NDArray[np.uint8]) -> list[DetectedFace]:
        bboxes, kpss = self._model.detect(image, max_num=self._max_faces)
        faces: list[DetectedFace] = []
        for i in range(bboxes.shape[0]):
            kps = kpss[i] if kpss is not None else np.zeros((5, 2), np.float32)
            faces.append(
                DetectedFace(
                    bbox=np.asarray(bboxes[i, :4], dtype=np.float32),
                    kps=np.asarray(kps, dtype=np.float32),
                    score=float(bboxes[i, 4]),
                )
            )
        return faces


def _no_spinning_sessions() -> None:
    """insightface builds the detector's sessions itself, copying only some SessionOptions
    fields (config entries are lost), from one factory: point it at ours (no spinning thread
    pools, see ort_options). Internal API: skipped if insightface changes."""
    try:
        from insightface.model_zoo import coreml_cache
    except ImportError:
        return
    if hasattr(coreml_cache, "_new_session_options"):
        coreml_cache._new_session_options = session_options


def _load_scrfd(
    model_dir: Path, det_size: int, det_thresh: float, providers: tuple[Provider, ...]
) -> Any:
    """The detection model only. Uses the same CoreML session setup FaceAnalysis applies (a
    fixed main input size; dynamic SCRFD sessions are unsafe on CoreML, see insightface)."""
    try:
        from insightface import model_zoo
        from insightface.app.face_analysis import _default_coreml_detector_input_size
    except ImportError:  # insightface internals changed: the slower, public way
        from insightface.app import FaceAnalysis

        # Passing an existing directory as `name` disables auto-download (DECISIONS D10).
        app = FaceAnalysis(
            name=str(model_dir), allowed_modules=["detection"], providers=list(providers)
        )
        app.prepare(ctx_id=0, det_size=(det_size, det_size), det_thresh=det_thresh)
        return app.det_model
    _no_spinning_sessions()
    kwargs: dict[str, Any] = {"providers": list(providers)}
    first = providers[0] if providers else ""
    if (first[0] if isinstance(first, tuple) else first) == "CoreMLExecutionProvider":
        kwargs["_coreml_detector_input_size"] = _default_coreml_detector_input_size()
    # An existing file path: get_model never downloads (download=False is the default).
    model = model_zoo.get_model(str(model_dir / DETECTION_MODEL), **kwargs)
    if model is None or getattr(model, "taskname", "") != "detection":
        raise ModelLoadError(f"{DETECTION_MODEL} is not a face detection model")
    model.prepare(0, input_size=(det_size, det_size), det_thresh=det_thresh)
    return model


DETECTOR_DEVICES = ("ane", "gpu", "cpu")


def detector_providers(device: str) -> tuple[Provider, ...]:
    """ "ane" (default; free of the GPU swap), "gpu" (fastest alone, but queues behind swaps),
    "cpu" (when both GPU and Neural Engine generate faces, D25)."""
    if device == "cpu":
        return ("CPUExecutionProvider",)
    units = "CPUAndGPU" if device == "gpu" else "CPUAndNeuralEngine"
    return (
        ("CoreMLExecutionProvider", {**COREML_OPTIONS, "MLComputeUnits": units}),
        "CPUExecutionProvider",
    )


def lazy_face_detector(
    models_dir: Path,
    *,
    det_size: int = DEFAULT_DET_SIZE,
    det_thresh: float = 0.5,
    device: str = "ane",
) -> LazyModel[Detector]:
    """A detector that loads in the background on first request (CoreML init takes seconds).

    `models_dir` is the models ROOT (e.g. <project>/models); the pack subdirectory is added here.
    """
    pack_dir = models_dir / MODEL_PACK

    def load() -> Detector:
        return FaceDetector(
            pack_dir, det_size=det_size, det_thresh=det_thresh, providers=detector_providers(device)
        )

    return LazyModel("face detector", load)
