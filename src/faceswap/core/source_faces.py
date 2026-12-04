"""Source faces: a photo → (largest) face → normalized ArcFace embedding. Done once per photo."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from faceswap.core.align import align_face
from faceswap.core.detector import MODEL_PACK, DetectedFace, Detector
from faceswap.core.errors import ImageReadError, ModelLoadError, NoFaceFoundError
from faceswap.core.face_finder import ROI_SCALE, roi_box, shifted
from faceswap.core.models import LazyModel, import_insightface, require_files
from faceswap.core.ort_options import session_options
from faceswap.core.tracker import IOU_MATCH, iou

logger = logging.getLogger(__name__)

RECOGNITION_MODEL = "w600k_r50.onnx"
THUMBNAIL_SIZE = 96


@dataclass(frozen=True, eq=False, slots=True)
class SourceFace:
    """eq=False: identity semantics (numpy fields don't support ==)."""

    path: Path
    embedding: NDArray[np.float32]  # (512,), L2-normalized
    thumbnail: NDArray[np.uint8]  # (96, 96, 3) BGR
    faces_in_photo: int


class Embedder(Protocol):
    def embed(self, image: NDArray[np.uint8], kps: NDArray[np.float32]) -> NDArray[np.float32]: ...


class FaceEmbedder:
    """ArcFace (w600k_r50) on CPU: runs once per photo, so a CoreML compile isn't worth it."""

    def __init__(self, pack_dir: Path) -> None:
        require_files(pack_dir, [RECOGNITION_MODEL])
        import onnxruntime as ort

        import_insightface()
        from insightface.model_zoo.arcface_onnx import ArcFaceONNX

        path = pack_dir / RECOGNITION_MODEL
        try:
            options = session_options()
            session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            self._model = ArcFaceONNX(model_file=str(path), session=session)
        except Exception as exc:
            raise ModelLoadError(f"Cannot initialize face recognizer from {path}: {exc}") from exc

    def embed(self, image: NDArray[np.uint8], kps: NDArray[np.float32]) -> NDArray[np.float32]:
        aligned, _ = align_face(image, kps, self._model.input_size[0])
        feat = self._model.get_feat(aligned).astype(np.float32).ravel()
        result: NDArray[np.float32] = feat / np.linalg.norm(feat)
        return result


def lazy_face_embedder(models_dir: Path) -> LazyModel[Embedder]:
    pack_dir = models_dir / MODEL_PACK

    def load() -> Embedder:
        return FaceEmbedder(pack_dir)

    return LazyModel("face recognizer", load)


def _largest(faces: list[DetectedFace]) -> DetectedFace:
    return max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))


def make_thumbnail(image: NDArray[np.uint8], face: DetectedFace) -> NDArray[np.uint8]:
    """Square crop around the face (+25% margin), resized to THUMBNAIL_SIZE."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in face.bbox)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * 0.625
    a, b = max(int(cx - half), 0), max(int(cy - half), 0)
    c, d = min(int(cx + half), w), min(int(cy + half), h)
    crop = image[b:d, a:c] if d > b and c > a else image
    thumb = cv2.resize(crop, (THUMBNAIL_SIZE, THUMBNAIL_SIZE), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(thumb, dtype=np.uint8)


def refine_in_roi(image: NDArray[np.uint8], face: DetectedFace, detector: Detector) -> DetectedFace:
    """Re-detect inside a ROI around `face`: the small detector input (320) then covers just the
    face, so landmarks — and the identity embedding — are more precise than from the full photo."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = roi_box(face, w, h, ROI_SCALE)
    found = [shifted(f, x0, y0) for f in detector.detect(image[y0:y1, x0:x1])]
    if not found:
        return face
    best = max(found, key=lambda f: iou(f.bbox, face.bbox))
    return best if iou(best.bbox, face.bbox) >= IOU_MATCH else face


def read_image(path: Path) -> NDArray[np.uint8]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageReadError(f"Cannot read image {path}. Supported formats: JPG, PNG, BMP, WEBP.")
    return np.asarray(image, dtype=np.uint8)


def load_source_face(path: Path, detector: Detector, embedder: Embedder) -> SourceFace:
    """Blocking (~0.1 s with loaded models): call from a background thread."""
    image = read_image(path)
    faces = detector.detect(image)
    if not faces:
        raise NoFaceFoundError(
            f"No face found in {path.name}. Use a clear, frontal, well-lit photo of one face."
        )
    face = refine_in_roi(image, _largest(faces), detector)
    embedding = embedder.embed(image, face.kps)
    logger.info("Source face loaded from %s (%d face(s) in photo)", path, len(faces))
    return SourceFace(
        path=path,
        embedding=embedding,
        thumbnail=make_thumbnail(image, face),
        faces_in_photo=len(faces),
    )
