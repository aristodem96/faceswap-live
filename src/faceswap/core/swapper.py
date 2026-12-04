"""Face swap models behind one adapter interface (`Swapper`, DECISIONS D24), plus paste-back.

A swap is three steps; only `generate` is model-heavy:

    swapper.align(frame, kps)        → aligned crop (model's size/template) + frame→crop matrix
    swapper.generate(crop, latent)   → swapped crop (the ONNX call, ~56 ms for inswapper FP16)
    paste_back(frame, face, matrix)  → blend into the frame ROI with a soft elliptical mask

Each model has its own crop size, alignment template, input normalization and source
representation (`source_latent`), so all of that lives in the adapter; the pipeline, masks and
paste-back only see crops + matrices. Implemented: inswapper_128 (`InswapperSwapper`) and
FaceFusion's HyperSwap 1a 256 (`HyperSwapSwapper`, D48).

We don't use insightface's `INSwapper.get()`: it recomputes the source latent per call and pastes
back with several full-frame (1280x720) warps/erosions/blurs. Here the latent is computed once per
source and a soft 128x128 blend mask is built once and warped into the face ROI only (D18).
"""

from __future__ import annotations

import logging
import math
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from faceswap.core.align import align_face
from faceswap.core.coreml_cache import with_model_cache
from faceswap.core.errors import ModelLoadError
from faceswap.core.models import require_files
from faceswap.core.ort_options import coreml_options, session_options

logger = logging.getLogger(__name__)

INSWAPPER_FILE = "inswapper_128.onnx"
INSWAPPER_FP16_FILE = "inswapper_128_fp16.onnx"  # built locally by scripts/convert_fp16.py
EMAP_INITIALIZER = "buff2fs"  # unused-in-graph initializer: ArcFace embedding → swap latent
CROP_SIZE = 128
HYPERSWAP_FILE = "hyperswap_1a_256.onnx"
HYPERSWAP_SIZE = 256
# Measured (D18, D20): MLProgram on GPU — FP32 66 ms, FP16 56 ms (same quality); NeuralNetwork
# 91 ms; Neural Engine 120 ms (FP16) / 298 ms (FP32); CPU EP 732 ms.
COREML_OPTIONS = coreml_options("CPUAndGPU")

FloatArray = NDArray[np.float32]
Provider = str | tuple[str, dict[str, str]]
Frame = NDArray[np.uint8]


Matrix = NDArray[np.float64]


class Swapper(Protocol):
    """Adapter for one face-swap model. `generate` must be safe to call from several threads."""

    @property
    def name(self) -> str: ...
    @property
    def crop_size(self) -> int: ...
    def align(self, frame: Frame, kps: FloatArray) -> tuple[Frame, Matrix]: ...
    def source_latent(self, embedding: FloatArray) -> FloatArray: ...
    def generate(self, aligned: Frame, latent: FloatArray) -> Frame: ...


@lru_cache(maxsize=8)
def face_mask(size: int) -> FloatArray:
    """Soft elliptical mask in aligned-crop space (ArcFace-style template), computed once per size.

    Covers brows to chin and cheek to cheek; hair, ears and background around the face stay from
    the camera frame. A square mask (M3) pasted the model's re-rendered background/hair corners
    too, which showed up as visible square edges (DECISIONS D24).
    """
    s = size / 128.0
    mask = np.zeros((size, size), np.float32)
    center = (round(64 * s), round(74 * s))
    axes = (round(38 * s), round(50 * s))  # + blur ≈ cheek to cheek, ears stay outside
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
    soft = np.clip(np.asarray(cv2.GaussianBlur(mask, (0, 0), 4 * s), np.float32), 0.0, 1.0)
    border = max(round(2 * s), 1)  # inswapper output has a dark 1-2 px frame
    soft[:border], soft[-border:], soft[:, :border], soft[:, -border:] = 0, 0, 0, 0
    soft.setflags(write=False)
    return soft


@lru_cache(maxsize=8)
def forehead_limit(size: int) -> FloatArray:
    """Upper bound for the outline mask (DECISIONS D37): a large soft ellipse in crop space.

    The outline's forehead (brows raised along chin → brows) is a wide flat polygon edge; it ran
    into the hair and, with the head turned, past the far temple onto the background. The ellipse
    has its top a bit above the oval mask's (y=18 vs 24 @128) and is wider than the jaw lower
    down, so in practice it trims only the forehead corners; one smooth curve, no seams.
    """
    s = size / 128.0
    limit = np.zeros((size, size), np.float32)
    center = (round(64 * s), round(80 * s))
    axes = (round(46 * s), round(62 * s))
    cv2.ellipse(limit, center, axes, 0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
    soft = np.clip(np.asarray(cv2.GaussianBlur(limit, (0, 0), 3 * s), np.float32), 0.0, 1.0)
    soft.setflags(write=False)
    return soft


# oval: face_mask (default, D34); outline: 106-landmark face contour (D26) capped by
# forehead_limit (D37); parsing: BiSeNet face regions (core.face_masks, D48), the oval until that
# model is ready. The M3 square mask was removed: its soft edge always runs across the ears
# (half-transparent ears), see DECISIONS D28.
MASK_SHAPES = ("oval", "outline", "parsing")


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


def paste_back(
    frame: Frame, face: Frame, matrix: NDArray[Any], mask: FloatArray | None = None
) -> None:
    """Blend `face` (crop space, BGR) into `frame` in place, touching only the face ROI.

    `matrix` maps frame → crop (as returned by `Swapper.align`).
    """
    if mask is None:
        mask = face_mask(face.shape[0])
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
    # Cubic: the model's 256 px face is usually scaled up a little; sharper than linear at the
    # same cost (0.18 vs 0.17 ms; Lanczos 3 ms). The mask stays linear (smooth anyway).
    face_roi = cv2.warpAffine(face, shifted, size, flags=cv2.INTER_CUBIC, borderValue=0)
    alpha = cv2.warpAffine(mask, shifted, size, flags=cv2.INTER_LINEAR, borderValue=0)
    roi = frame[y0:y1, x0:x1]
    # alpha * face + (1 - alpha) * camera in one OpenCV pass (rounded, uint8): ~3x faster than
    # the float32 numpy blend of the whole ROI.
    roi[:] = cv2.blendLinear(face_roi, roi, alpha, 1.0 - alpha)


SHARPEN_SIGMA_AT_256 = 1.0  # unsharp-mask radius: fine detail (eyes, lashes, teeth, skin)


def sharpen(face: Frame, amount: float) -> Frame:
    """Unsharp mask on a swapped crop: face + amount * (face - blurred). ~0.15 ms at 256 px.
    The swap models' output is slightly soft; this brings back fine detail without the cost of
    an enhancer model."""
    if amount <= 0:
        return face
    blurred = cv2.GaussianBlur(face, (0, 0), SHARPEN_SIGMA_AT_256 * face.shape[0] / 256)
    return np.asarray(cv2.addWeighted(face, 1.0 + amount, blurred, -amount, 0), dtype=np.uint8)


def swap_face(swapper: Swapper, frame: Frame, kps: FloatArray, latent: FloatArray) -> None:
    """Synchronous align → generate → paste for one face (frame modified in place)."""
    aligned, matrix = swapper.align(frame, kps)
    paste_back(frame, swapper.generate(aligned, latent), matrix)


def load_emap(model_path: Path) -> FloatArray:
    import onnx
    from onnx import numpy_helper

    for init in onnx.load(str(model_path)).graph.initializer:
        if init.name == EMAP_INITIALIZER:
            return np.asarray(numpy_helper.to_array(init), dtype=np.float32)
    raise ModelLoadError(f"{model_path.name}: initializer {EMAP_INITIALIZER!r} (emap) not found")


class InswapperSwapper:
    """inswapper_128 (insightface): 128x128 crop, ArcFace template shifted +8 px, RGB [0, 1] input,
    source = ArcFace embedding projected by the model's emap (`buff2fs`) and normalized."""

    crop_size = CROP_SIZE

    def __init__(
        self,
        model_path: Path,
        *,
        providers: list[Provider] | None = None,
    ) -> None:
        require_files(model_path.parent, [model_path.name])
        import onnxruntime as ort

        t0 = time.perf_counter()
        try:
            self._emap = load_emap(model_path)
            options = session_options()
            if providers is None:
                providers = [("CoreMLExecutionProvider", COREML_OPTIONS), "CPUExecutionProvider"]
            providers = with_model_cache(providers, model_path)
            self._session = ort.InferenceSession(str(model_path), options, providers=providers)
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(
                f"Cannot initialize face swapper from {model_path}: {exc}"
            ) from exc
        inputs = self._session.get_inputs()
        self._target_name = inputs[0].name
        self._source_name = inputs[1].name
        self.name = model_path.name
        self.providers: list[str] = list(self._session.get_providers())
        logger.info(
            "Face swapper %s ready in %.1fs, providers=%s",
            self.name,
            time.perf_counter() - t0,
            self.providers,
        )

    def align(self, frame: Frame, kps: FloatArray) -> tuple[Frame, Matrix]:
        return align_face(frame, kps, CROP_SIZE)

    def source_latent(self, embedding: FloatArray) -> FloatArray:
        """Normalized ArcFace embedding (512,) → model input latent (1, 512). Once per source."""
        latent = embedding.reshape(1, -1).astype(np.float32) @ self._emap
        latent /= np.linalg.norm(latent)
        return latent.astype(np.float32)

    def generate(self, aligned: Frame, latent: FloatArray) -> Frame:
        """Aligned 128x128 BGR crop → swapped 128x128 BGR crop. Thread-safe (ORT run())."""
        blob = cv2.dnn.blobFromImage(
            aligned, 1.0 / 255.0, (CROP_SIZE, CROP_SIZE), (0.0, 0.0, 0.0), swapRB=True
        )
        pred = self._session.run(None, {self._target_name: blob, self._source_name: latent})[0]
        # (1, 3, 128, 128) RGB [0, 1] → (128, 128, 3) BGR uint8
        face = np.clip(pred[0].transpose(1, 2, 0)[..., ::-1] * 255.0 + 0.5, 0, 255)
        return np.ascontiguousarray(face, dtype=np.uint8)


def _create_session(model_path: Path, providers: list[Provider] | None) -> Any:
    import onnxruntime as ort

    options = session_options()
    if providers is None:
        providers = [("CoreMLExecutionProvider", COREML_OPTIONS), "CPUExecutionProvider"]
    providers = with_model_cache(providers, model_path)
    return ort.InferenceSession(str(model_path), options, providers=providers)


class HyperSwapSwapper:
    """FaceFusion HyperSwap 1a (D48): 256x256 crop with the same ArcFace template as inswapper
    (shifted +8 px @128, scaled x2), RGB input in [-1, 1], source = the normalized ArcFace
    embedding as is (no emap). Outputs the swapped face in [-1, 1] plus its own face mask (unused:
    the app's masks follow the camera face). M3 Pro: 41 ms on the GPU, 61 ms on the ANE."""

    crop_size = HYPERSWAP_SIZE

    def __init__(self, model_path: Path, *, providers: list[Provider] | None = None) -> None:
        require_files(model_path.parent, [model_path.name])
        t0 = time.perf_counter()
        try:
            self._session = _create_session(model_path, providers)
        except Exception as exc:
            raise ModelLoadError(
                f"Cannot initialize face swapper from {model_path}: {exc}"
            ) from exc
        names = {i.name for i in self._session.get_inputs()}
        if names != {"source", "target"}:
            raise ModelLoadError(f"{model_path.name}: unexpected inputs {sorted(names)}")
        self._output_name = self._session.get_outputs()[0].name
        self.name = model_path.name
        self.providers: list[str] = list(self._session.get_providers())
        logger.info(
            "Face swapper %s ready in %.1fs, providers=%s",
            self.name,
            time.perf_counter() - t0,
            self.providers,
        )

    def align(self, frame: Frame, kps: FloatArray) -> tuple[Frame, Matrix]:
        return align_face(frame, kps, HYPERSWAP_SIZE)

    def source_latent(self, embedding: FloatArray) -> FloatArray:
        latent = embedding.reshape(1, -1).astype(np.float32)
        return np.asarray(latent / np.linalg.norm(latent), dtype=np.float32)

    def generate(self, aligned: Frame, latent: FloatArray) -> Frame:
        """Aligned 256x256 BGR crop → swapped 256x256 BGR crop. Thread-safe (ORT run())."""
        # blobFromImage: (x - 127.5) / 127.5 = (x / 255 - 0.5) / 0.5
        blob = cv2.dnn.blobFromImage(
            aligned, 1.0 / 127.5, (HYPERSWAP_SIZE, HYPERSWAP_SIZE), (127.5,) * 3, swapRB=True
        )
        pred = self._session.run([self._output_name], {"source": latent, "target": blob})[0]
        face = np.clip(pred[0].transpose(1, 2, 0)[..., ::-1] * 127.5 + 128.0, 0, 255)
        return np.ascontiguousarray(face, dtype=np.uint8)
