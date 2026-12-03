from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from faceswap.core.detector import FaceDetector
from faceswap.core.models import default_models_dir
from faceswap.core.source_faces import FaceEmbedder, load_source_face
from faceswap.core.swapper import FaceSwapper, crop_roi, make_blend_mask, paste_back


def test_blend_mask_is_soft_and_zero_at_border() -> None:
    mask = make_blend_mask()
    assert mask.shape == (128, 128) and mask.dtype == np.float32
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    assert mask[64, 64] == pytest.approx(1.0, abs=1e-3)
    assert mask[0, :].max() == 0.0 and mask[:, 0].max() == 0.0
    assert 0.0 < mask[64, 8] < 1.0  # feathered edge


def similarity(scale: float, tx: float, ty: float) -> np.ndarray:
    """frame -> crop matrix of a crop that covers frame region starting at (tx, ty)."""
    return np.array([[scale, 0, -tx * scale], [0, scale, -ty * scale]], np.float64)


def test_crop_roi_inside_and_clipped() -> None:
    inverse = cv2.invertAffineTransform(similarity(0.5, 100, 50))  # crop covers 256x256 px
    assert crop_roi(inverse, 128, 1280, 720) == (99, 49, 357, 307)
    inverse = cv2.invertAffineTransform(similarity(0.5, -100, -100))  # partly outside
    assert crop_roi(inverse, 128, 1280, 720) == (0, 0, 157, 157)
    inverse = cv2.invertAffineTransform(similarity(0.5, 5000, 5000))  # fully outside
    assert crop_roi(inverse, 128, 1280, 720) is None


def test_paste_back_only_touches_roi() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    face = np.full((128, 128, 3), 200, np.uint8)
    paste_back(frame, face, similarity(0.5, 100, 50), make_blend_mask())
    changed = frame.sum(axis=2) > 0
    ys, xs = np.nonzero(changed)
    assert xs.min() >= 99 and xs.max() < 357 and ys.min() >= 49 and ys.max() < 307
    assert frame[50 + 128, 100 + 128].tolist() == [200, 200, 200]  # center fully replaced
    assert frame[0, 0].tolist() == [0, 0, 0]


def test_paste_back_partially_outside_frame_does_not_crash() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    face = np.full((128, 128, 3), 200, np.uint8)
    paste_back(frame, face, similarity(0.5, -100, 600), make_blend_mask())
    paste_back(frame, face, similarity(0.5, 9000, 9000), make_blend_mask())
    assert frame[719, 20].sum() > 0


SAMPLE = None


@pytest.fixture(scope="module")
def sample_path() -> Path:
    import insightface

    return Path(insightface.__file__).parent / "data" / "images" / "t1.jpg"


@pytest.mark.models
def test_real_swap_changes_identity(sample_path: Path) -> None:
    models = default_models_dir()
    detector = FaceDetector(models / "buffalo_l")
    embedder = FaceEmbedder(models / "buffalo_l")
    swapper = FaceSwapper(models / "inswapper_128.onnx")
    source = load_source_face(sample_path, detector, embedder)

    frame = cv2.resize(cv2.imread(str(sample_path)), (1280, 720))
    faces = detector.detect(frame)
    target = min(faces, key=lambda f: float(f.kps[:, 0].mean()))  # left-most face
    before = float(embedder.embed(frame, target.kps) @ source.embedding)

    out = frame.copy()
    swapper.swap(out, target.kps, swapper.source_latent(source.embedding))
    after = float(embedder.embed(out, target.kps) @ source.embedding)
    assert before < 0.3 < 0.7 < after, (before, after)

    changed = np.abs(out.astype(int) - frame.astype(int)).sum(axis=2) > 0
    ys, xs = np.nonzero(changed)
    x1, y1, x2, y2 = target.bbox
    pad = (x2 - x1) * 0.6
    assert xs.min() > x1 - pad and xs.max() < x2 + pad
    assert ys.min() > y1 - pad and ys.max() < y2 + pad
    assert swapper.providers[0] == "CoreMLExecutionProvider"
