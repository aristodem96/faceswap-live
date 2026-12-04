"""106-point face landmarks (insightface `2d106det` from buffalo_l) and the face-region mask.

The swap mask follows the real face outline (DECISIONS D26): jaw contour from temple to temple
(points 0-32) plus the eyebrows raised onto the forehead (along chin → brows). A fixed ellipse in
aligned space could not know where the ears are and its feathered edge ran across them
(half-transparent "floating" ears). ~2 ms per face on CoreML. Points 52-71 (mouth) will be used
for the mouth mask (M5).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from faceswap.core.coreml_cache import with_model_cache
from faceswap.core.detector import MODEL_PACK, Provider, detector_providers
from faceswap.core.errors import ModelLoadError
from faceswap.core.models import LazyModel, import_insightface, require_files
from faceswap.core.ort_options import session_options

logger = logging.getLogger(__name__)

LANDMARK_MODEL = "2d106det.onnx"
CONTOUR = slice(0, 33)  # jaw outline; NOT in path order, see JAW_PATH
# 2d106det contour index order along the jaw, left temple → chin → right temple (as seen in the
# image). Point 0 is the chin; 16 is on the jaw side (DECISIONS D27).
JAW_PATH = (1, *range(9, 17), *range(2, 9), 0, *range(24, 17, -1), *range(32, 24, -1), 17)
BROWS = list(range(43, 52)) + list(range(97, 106))
CHIN = 0
FOREHEAD_RAISE = 0.5  # brows are moved up by this fraction of the brow→chin distance

FloatArray = NDArray[np.float32]


class Landmarker(Protocol):
    def landmarks(self, image: NDArray[np.uint8], bbox: FloatArray) -> FloatArray: ...


class FaceLandmarker:
    def __init__(self, pack_dir: Path, *, providers: tuple[Provider, ...]) -> None:
        require_files(pack_dir, [LANDMARK_MODEL])
        import_insightface()
        from insightface.model_zoo import get_model

        t0 = time.perf_counter()
        try:
            # insightface caches CoreML only for the detector: the landmarks need ours (D56).
            path = pack_dir / LANDMARK_MODEL
            self._model = get_model(
                str(path),
                providers=with_model_cache(providers, path),
                sess_options=session_options(),
            )
            self._model.prepare(ctx_id=0)
        except Exception as exc:
            raise ModelLoadError(f"Cannot initialize face landmarks model: {exc}") from exc
        self.providers: list[str] = list(self._model.session.get_providers())
        logger.info(
            "Landmarks model ready in %.1fs, providers=%s", time.perf_counter() - t0, self.providers
        )

    def landmarks(self, image: NDArray[np.uint8], bbox: FloatArray) -> FloatArray:
        """(106, 2) points in image pixels for the face in `bbox`."""
        from insightface.app.common import Face

        pred = self._model.get(image, Face(bbox=np.asarray(bbox, np.float32)))
        return np.asarray(pred[:, :2], dtype=np.float32)


def lazy_face_landmarker(models_dir: Path, *, device: str = "ane") -> LazyModel[Landmarker]:
    pack_dir = models_dir / MODEL_PACK

    def load() -> Landmarker:
        return FaceLandmarker(pack_dir, providers=detector_providers(device))

    return LazyModel("face landmarks", load)


def face_outline(points: NDArray[Any]) -> NDArray[np.float32]:
    """Polygon (frame coords) of the face region: jaw contour + brows raised onto the forehead."""
    pts = np.asarray(points, np.float32)
    brows = pts[BROWS]
    up = brows.mean(axis=0) - pts[CHIN]  # chin → brows: "up" in face orientation
    raised = brows + FOREHEAD_RAISE * up
    return np.concatenate([pts[CONTOUR], raised])


def region_mask(
    outline: NDArray[Any], matrix: NDArray[Any], size: int, feather: float = 0.05
) -> FloatArray:
    """Soft mask in aligned-crop space (size x size) for `outline` given in frame coords.

    Feathered INSIDE the outline only (erode, then blur), so the mask is 0 at the outline itself:
    ears, hair and background just outside it stay untouched.
    """
    pts = np.asarray(outline, np.float64) @ matrix[:, :2].T + matrix[:, 2]
    hull = cv2.convexHull(np.round(pts).astype(np.int32))
    mask = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(mask, hull, 255, lineType=cv2.LINE_AA)
    k = max(int(size * feather) | 1, 3)  # odd kernel, 7 px @128
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # Erosion radius k/2 > 3 sigma: the blur never reaches past the outline.
    soft = cv2.GaussianBlur(inner, (0, 0), k / 6).astype(np.float32) / 255.0
    border = max(round(2 * size / 128), 1)  # inswapper output has a dark 1-2 px frame
    soft[:border], soft[-border:], soft[:, :border], soft[:, -border:] = 0, 0, 0, 0
    return np.asarray(soft, dtype=np.float32)
