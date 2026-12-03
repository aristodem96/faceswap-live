"""Face swap with inswapper_128: align → ONNX → paste back into a ROI only.

We use insightface's alignment (`norm_crop2`) but not `INSwapper.get()`: that recomputes the
source latent every call and pastes back with several full-frame (1280x720) warps, erosions and
blurs. Here the source latent is computed once per source and the soft blend mask is built once
in 128x128 crop space, then warped only into the face's bounding ROI (DECISIONS D18).
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from faceswap.core.errors import ModelLoadError
from faceswap.core.models import LazyModel, require_files

logger = logging.getLogger(__name__)

INSWAPPER_FILE = "inswapper_128.onnx"
CROP_SIZE = 128
# Measured (D18): MLProgram on GPU 66 ms, same output as CPU; NeuralNetwork 91 ms with visible
# FP16 error; CPU EP 732 ms. ANE is not used by the FP32 MLProgram.
COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}

FloatArray = NDArray[np.float32]
Frame = NDArray[np.uint8]


class Swapper(Protocol):
    def source_latent(self, embedding: FloatArray) -> FloatArray: ...
    def swap(self, frame: Frame, kps: FloatArray, latent: FloatArray) -> None: ...


def make_blend_mask(size: int = CROP_SIZE, erode: int = 12, blur: int = 13) -> FloatArray:
    """Soft square mask in crop space: 0 at the border (hides inswapper edge artifacts), 1 inside.

    Equivalent to insightface's paste-back mask (erode ≈ size/10, blur ≈ size/20 in face pixels),
    but computed once instead of per frame at full resolution.
    """
    mask = np.zeros((size, size), np.float32)
    mask[2:-2, 2:-2] = 1.0  # inswapper output has a dark 1-2 px frame
    eroded = cv2.erode(mask, np.ones((erode, erode), np.uint8))
    blurred = cv2.GaussianBlur(eroded, (blur, blur), 0)
    return np.asarray(blurred, dtype=np.float32)


def crop_roi(
    inverse: NDArray[Any], crop_size: int, frame_w: int, frame_h: int
) -> tuple[int, int, int, int] | None:
    """Frame-space bounding box (x0, y0, x1, y1) of the crop square mapped by `inverse`,
    clipped to the frame. None if it lies completely outside."""
    s = float(crop_size)
    corners = np.array([[0, 0], [s, 0], [0, s], [s, s]], np.float64)
    pts = corners @ inverse[:, :2].T + inverse[:, 2]
    x0 = max(math.floor(pts[:, 0].min()) - 1, 0)
    y0 = max(math.floor(pts[:, 1].min()) - 1, 0)
    x1 = min(math.ceil(pts[:, 0].max()) + 1, frame_w)
    y1 = min(math.ceil(pts[:, 1].max()) + 1, frame_h)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def paste_back(frame: Frame, face: Frame, matrix: NDArray[Any], mask: FloatArray) -> None:
    """Blend `face` (crop space, BGR) into `frame` in place, touching only the face ROI.

    `matrix` maps frame → crop (as returned by norm_crop2).
    """
    inverse = cv2.invertAffineTransform(matrix)
    h, w = frame.shape[:2]
    roi_box = crop_roi(inverse, face.shape[0], w, h)
    if roi_box is None:
        return
    x0, y0, x1, y1 = roi_box
    shifted = inverse.copy()
    shifted[0, 2] -= x0
    shifted[1, 2] -= y0
    size = (x1 - x0, y1 - y0)
    face_roi = cv2.warpAffine(face, shifted, size, flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = cv2.warpAffine(mask, shifted, size, flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = alpha[..., None]
    roi = frame[y0:y1, x0:x1]
    blended = alpha * face_roi.astype(np.float32) + (1.0 - alpha) * roi.astype(np.float32)
    roi[:] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)


class FaceSwapper:
    def __init__(
        self, model_path: Path, *, providers: list[str | tuple[str, dict[str, str]]] | None = None
    ) -> None:
        require_files(model_path.parent, [model_path.name])
        import onnx
        import onnxruntime as ort
        from onnx import numpy_helper

        t0 = time.perf_counter()
        try:
            # The last initializer is "emap": maps an ArcFace embedding to the swap latent.
            graph = onnx.load(str(model_path)).graph
            self._emap: FloatArray = numpy_helper.to_array(graph.initializer[-1]).astype(np.float32)
            del graph
            options = ort.SessionOptions()
            options.log_severity_level = 3
            if providers is None:
                providers = [("CoreMLExecutionProvider", COREML_OPTIONS), "CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(model_path), options, providers=providers)
        except Exception as exc:
            raise ModelLoadError(
                f"Cannot initialize face swapper from {model_path}: {exc}"
            ) from exc
        inputs = self._session.get_inputs()
        self._target_name = inputs[0].name
        self._source_name = inputs[1].name
        self._mask = make_blend_mask()
        self.providers: list[str] = list(self._session.get_providers())
        logger.info(
            "Face swapper ready in %.1fs, providers=%s", time.perf_counter() - t0, self.providers
        )

    def source_latent(self, embedding: FloatArray) -> FloatArray:
        """Normalized ArcFace embedding (512,) → model input latent (1, 512). Once per source."""
        latent = embedding.reshape(1, -1).astype(np.float32) @ self._emap
        latent /= np.linalg.norm(latent)
        return latent.astype(np.float32)

    def swap(self, frame: Frame, kps: FloatArray, latent: FloatArray) -> None:
        """Replace the face with landmarks `kps` in `frame` (modified in place)."""
        from insightface.utils.face_align import norm_crop2

        aligned, matrix = norm_crop2(frame, kps, CROP_SIZE)
        blob = cv2.dnn.blobFromImage(
            aligned, 1.0 / 255.0, (CROP_SIZE, CROP_SIZE), (0.0, 0.0, 0.0), swapRB=True
        )
        pred = self._session.run(None, {self._target_name: blob, self._source_name: latent})[0]
        # (1, 3, 128, 128) RGB [0, 1] → (128, 128, 3) BGR uint8
        face = np.clip(pred[0].transpose(1, 2, 0)[..., ::-1] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        paste_back(frame, np.ascontiguousarray(face), matrix, self._mask)


def lazy_face_swapper(models_dir: Path) -> LazyModel[Swapper]:
    path = models_dir / INSWAPPER_FILE

    def load() -> Swapper:
        return FaceSwapper(path)

    return LazyModel("face swapper", load)
