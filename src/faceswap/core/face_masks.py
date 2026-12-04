"""AI face masks (M13, DECISIONS D48), computed from the camera's aligned face crop.

- Occlusion (XSeg): the visible face. Hands, a cup or a microphone in front of the face stay in
  front of the swapped face instead of being painted over.
- Face parsing (BiSeNet): per-pixel classes; the mask is skin + brows + eyes + glasses + nose +
  mouth + lips. Follows the real face outline: hair over the forehead, ears, neck and beard edge
  stay the user's.

Both take the same aligned crop the swap model gets (any size; resized to the model's input) and
return a soft 0..1 mask of the crop size. Pre/post-processing follows FaceFusion's face_masker
(the source of both ONNX exports): XSeg NHWC BGR / 255; BiSeNet NCHW RGB with ImageNet mean/std;
the hard mask is blurred and its outer half cut: (blur(m).clip(0.5, 1) - 0.5) * 2.

Placement (measured on the M3 Pro, full pipeline): XSeg on the GPU next to the swap (23 ms alone;
costs ~0-2 fps there vs ~4 fps on the ANE, which the detector also uses), BiSeNet on the Neural
Engine (36 ms). Both run on the swap worker's mask threads while the face is generated (see
core.pipeline). BiSeNet aborts the process while CoreML compiles it for the GPU
(MPSGraph assertion, macOS 27), so the GPU must never be used for it. Both ONNX files have a
dynamic batch dimension; it is fixed to 1 with a free-dimension override (dynamic shapes are
~1.5x slower on CoreML).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from faceswap.core.coreml_cache import with_model_cache
from faceswap.core.errors import ModelLoadError
from faceswap.core.models import LazyModel, require_files
from faceswap.core.ort_options import session_options
from faceswap.core.swapper import FloatArray, Frame, Provider

logger = logging.getLogger(__name__)

OCCLUDER_FILE = "xseg_1.onnx"
PARSER_FILE = "bisenet_resnet_18.onnx"
OCCLUDER_SIZE = 256
PARSER_SIZE = 512
# Names of the dynamic batch dimension in the ONNX graphs (fixed to 1).
OCCLUDER_BATCH_DIM = "unk__1495"
PARSER_BATCH_DIM = "batch_size"
OCCLUDER_UNITS = "CPUAndGPU"
PARSER_UNITS = "CPUAndNeuralEngine"
# BiSeNet (CelebAMask-HQ) classes kept in the mask: skin, left/right brow, left/right eye,
# glasses, nose, mouth, upper lip, lower lip. Not: ears, earrings, neck, necklace, clothes, hair,
# hat, background.
FACE_REGIONS = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
BLUR_SIGMA_256 = 5.0  # FaceFusion's mask blur at a 256 px crop; scaled with the crop size


class Masker(Protocol):
    """Aligned BGR crop (size x size) → soft mask (size x size, float32 0..1). Thread-safe."""

    name: str

    def mask(self, crop: Frame) -> FloatArray: ...


def soften(mask: FloatArray, size: int) -> FloatArray:
    """Model-size hard-ish mask → crop-size soft mask, edge pulled inside the region."""
    if mask.shape[0] != size:
        mask = np.asarray(cv2.resize(mask, (size, size), interpolation=cv2.INTER_LINEAR))
    sigma = BLUR_SIGMA_256 * size / 256.0
    blurred = cv2.GaussianBlur(np.clip(mask, 0.0, 1.0), (0, 0), sigma)
    return np.asarray((np.clip(blurred, 0.5, 1.0) - 0.5) * 2.0, dtype=np.float32)


def _session(model_path: Path, batch_dim: str, providers: list[Provider]):  # type: ignore[no-untyped-def]
    import onnxruntime as ort

    options = session_options()
    options.add_free_dimension_override_by_name(batch_dim, 1)
    providers = with_model_cache(providers, model_path, fixed_dims={batch_dim: 1})
    try:
        return ort.InferenceSession(str(model_path), options, providers=providers)
    except Exception as exc:
        raise ModelLoadError(f"Cannot initialize {model_path.name}: {exc}") from exc


class Occluder:
    """XSeg occlusion mask: 1 = face visible, 0 = something in front of it (or background)."""

    def __init__(self, model_path: Path, *, providers: list[Provider]) -> None:
        require_files(model_path.parent, [model_path.name])
        t0 = time.perf_counter()
        self._session = _session(model_path, OCCLUDER_BATCH_DIM, providers)
        self._input = self._session.get_inputs()[0].name
        self._output = self._session.get_outputs()[0].name
        self.name = model_path.name
        self.providers: list[str] = list(self._session.get_providers())
        logger.info("Occlusion mask %s ready in %.1fs", self.name, time.perf_counter() - t0)

    def mask(self, crop: Frame) -> FloatArray:
        size = crop.shape[0]
        image = crop if size == OCCLUDER_SIZE else cv2.resize(crop, (OCCLUDER_SIZE,) * 2)
        blob = image[None].astype(np.float32) * np.float32(1.0 / 255.0)  # NHWC, BGR
        out = self._session.run([self._output], {self._input: blob})[0]
        return soften(np.asarray(out[0, :, :, 0], np.float32), size)


class FaceParser:
    """BiSeNet face parsing → mask of the face regions (FACE_REGIONS)."""

    def __init__(self, model_path: Path, *, providers: list[Provider]) -> None:
        require_files(model_path.parent, [model_path.name])
        t0 = time.perf_counter()
        self._session = _session(model_path, PARSER_BATCH_DIM, providers)
        self._input = self._session.get_inputs()[0].name
        self._output = self._session.get_outputs()[0].name  # the other two are aux heads
        self.name = model_path.name
        self.providers: list[str] = list(self._session.get_providers())
        logger.info("Face parser %s ready in %.1fs", self.name, time.perf_counter() - t0)

    def labels(self, crop: Frame) -> np.ndarray:
        """Per-pixel class ids (PARSER_SIZE x PARSER_SIZE, uint8)."""
        mean = tuple(255.0 * m for m in IMAGENET_MEAN)
        blob = cv2.dnn.blobFromImage(
            crop, 1.0 / 255.0, (PARSER_SIZE, PARSER_SIZE), mean, swapRB=True
        )
        # blobFromImage: (x - mean) / 255; then / std per channel
        blob = np.asarray(blob, np.float32) / IMAGENET_STD
        logits = self._session.run([self._output], {self._input: blob})[0][0]
        return np.asarray(logits.argmax(axis=0), dtype=np.uint8)

    def mask(self, crop: Frame) -> FloatArray:
        region = np.isin(self.labels(crop), FACE_REGIONS).astype(np.float32)
        return soften(region, crop.shape[0])


def _providers(compute_units: str) -> list[Provider]:
    return [
        ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": compute_units}),
        "CPUExecutionProvider",
    ]


def lazy_occluder(models_dir: Path, *, compute_units: str = OCCLUDER_UNITS) -> LazyModel[Masker]:
    providers = _providers(compute_units)
    return LazyModel(
        "occlusion mask", lambda: Occluder(models_dir / OCCLUDER_FILE, providers=providers)
    )


def lazy_face_parser(models_dir: Path, *, compute_units: str = PARSER_UNITS) -> LazyModel[Masker]:
    if compute_units == "CPUAndGPU":
        raise ValueError("BiSeNet crashes CoreML on the GPU; use the Neural Engine or CPU")
    providers = _providers(compute_units)
    return LazyModel(
        "face parser", lambda: FaceParser(models_dir / PARSER_FILE, providers=providers)
    )
