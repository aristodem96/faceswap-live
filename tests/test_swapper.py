from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from faceswap.core.align import template
from faceswap.core.detector import FaceDetector, detector_providers
from faceswap.core.landmarks import FaceLandmarker, face_outline, region_mask
from faceswap.core.models import default_models_dir
from faceswap.core.source_faces import FaceEmbedder, load_source_face
from faceswap.core.swap_models import resolve_swap_model
from faceswap.core.swapper import (
    InswapperSwapper,
    crop_roi,
    face_mask,
    forehead_limit,
    paste_back,
    swap_face,
)


def test_face_mask_is_soft_elliptical_and_zero_at_border() -> None:
    mask = face_mask(128)
    assert mask.shape == (128, 128) and mask.dtype == np.float32
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    for x, y in template(128):  # eyes, nose, mouth corners fully covered
        assert mask[round(y), round(x)] == pytest.approx(1.0, abs=1e-2)
    assert mask[0, :].max() == 0.0 and mask[:, 0].max() == 0.0
    assert mask[4, 4] == 0.0 and mask[4, 123] == 0.0  # corners (hair/background) untouched
    assert 0.0 < mask[74, 18] < 1.0  # feathered cheek edge
    assert face_mask(128) is mask  # computed once
    assert face_mask(256).shape == (256, 256)


def test_forehead_limit_trims_only_forehead_corners() -> None:
    limit = forehead_limit(128)
    assert limit.shape == (128, 128) and limit.dtype == np.float32
    assert forehead_limit(128) is limit  # computed once
    for x, y in template(128):  # eyes, nose, mouth corners: no limit
        assert limit[round(y), round(x)] == pytest.approx(1.0, abs=1e-3)
    assert (limit >= face_mask(128) - 1e-3).all()  # never tighter than the oval mask
    assert limit[8, 10] == 0.0 and limit[8, 117] == 0.0  # forehead corners (hair) removed
    assert limit[120, 64] > 0.99  # chin is left to the outline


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
    paste_back(frame, face, similarity(0.5, 100, 50))
    changed = frame.sum(axis=2) > 0
    ys, xs = np.nonzero(changed)
    assert xs.min() >= 99 and xs.max() < 357 and ys.min() >= 49 and ys.max() < 307
    assert frame[50 + 148, 100 + 128].tolist() == [200, 200, 200]  # face center fully replaced
    assert frame[0, 0].tolist() == [0, 0, 0]


def test_paste_back_partially_outside_frame_does_not_crash() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    face = np.full((128, 128, 3), 200, np.uint8)
    paste_back(frame, face, similarity(0.5, -100, 600))
    paste_back(frame, face, similarity(0.5, 9000, 9000))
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
    swapper = InswapperSwapper(models / resolve_swap_model("inswapper_128_fp16", models).file)
    source = load_source_face(sample_path, detector, embedder)

    frame = cv2.resize(cv2.imread(str(sample_path)), (1280, 720))
    faces = detector.detect(frame)
    target = min(faces, key=lambda f: float(f.kps[:, 0].mean()))  # left-most face
    before = float(embedder.embed(frame, target.kps) @ source.embedding)

    latent = swapper.source_latent(source.embedding)
    out = frame.copy()
    swap_face(swapper, out, target.kps, latent)  # default ellipse mask (landmarks not loaded)
    assert float(embedder.embed(out, target.kps) @ source.embedding) > 0.5

    # Production path: mask from the 106-point face outline (D26).
    landmarker = FaceLandmarker(models / "buffalo_l", providers=detector_providers("gpu"))
    crop, matrix = swapper.align(frame, target.kps)
    mask = region_mask(face_outline(landmarker.landmarks(frame, target.bbox)), matrix, 128)
    out = frame.copy()
    paste_back(out, swapper.generate(crop, latent), matrix, mask)
    after = float(embedder.embed(out, target.kps) @ source.embedding)
    assert before < 0.3 < 0.6 < after, (before, after)

    changed = np.abs(out.astype(int) - frame.astype(int)).sum(axis=2) > 0
    ys, xs = np.nonzero(changed)
    x1, y1, x2, y2 = target.bbox
    pad = (x2 - x1) * 0.6
    assert xs.min() > x1 - pad and xs.max() < x2 + pad
    assert ys.min() > y1 - pad and ys.max() < y2 + pad
    assert swapper.providers[0] == "CoreMLExecutionProvider"


class EchoSession:
    """Returns the target blob as the swapped face (and records the feed)."""

    def __init__(self) -> None:
        self.feed: dict[str, np.ndarray] = {}

    def run(self, names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feed = feed
        return [feed["target"]]


def fake_hyperswap() -> object:
    from faceswap.core.swapper import HyperSwapSwapper

    swapper = object.__new__(HyperSwapSwapper)
    swapper._session = EchoSession()  # type: ignore[attr-defined]
    swapper._output_name = "output"  # type: ignore[attr-defined]
    return swapper


def test_hyperswap_template_matches_facefusion_arcface_128() -> None:
    arcface_128 = np.array(
        [
            [0.36167656, 0.40387734],
            [0.63696719, 0.40235469],
            [0.50019687, 0.56044219],
            [0.38710391, 0.72160547],
            [0.61507734, 0.72034453],
        ]
    )
    assert np.allclose(template(256), arcface_128 * 256, atol=1e-3)


def test_hyperswap_input_is_rgb_minus1_to_1_and_output_round_trips() -> None:
    swapper: Any = fake_hyperswap()
    rng = np.random.default_rng(0)
    crop = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    embedding = rng.standard_normal(512).astype(np.float32) * 3
    latent = swapper.source_latent(embedding)
    assert latent.shape == (1, 512) and np.linalg.norm(latent) == pytest.approx(1.0, abs=1e-5)
    out = swapper.generate(crop, latent)
    target = swapper._session.feed["target"]
    assert target.shape == (1, 3, 256, 256) and target.min() >= -1.0 and target.max() <= 1.0
    assert target[0, 0, 0, 0] == pytest.approx(crop[0, 0, 2] / 127.5 - 1.0, abs=1e-5)  # R
    assert out.dtype == np.uint8 and np.abs(out.astype(int) - crop.astype(int)).max() <= 1


@pytest.mark.models
def test_real_hyperswap_changes_identity(sample_path: Path) -> None:
    from faceswap.core.swapper import HYPERSWAP_FILE, HyperSwapSwapper

    models = default_models_dir()
    if not (models / HYPERSWAP_FILE).is_file():
        pytest.skip("HyperSwap not downloaded")
    detector = FaceDetector(models / "buffalo_l")
    embedder = FaceEmbedder(models / "buffalo_l")
    swapper = HyperSwapSwapper(models / HYPERSWAP_FILE)
    source = load_source_face(sample_path, detector, embedder)
    frame = cv2.resize(cv2.imread(str(sample_path)), (1280, 720))
    target = min(detector.detect(frame), key=lambda f: float(f.kps[:, 0].mean()))
    before = float(embedder.embed(frame, target.kps) @ source.embedding)
    out = frame.copy()
    swap_face(swapper, out, target.kps, swapper.source_latent(source.embedding))
    after = float(embedder.embed(out, target.kps) @ source.embedding)
    assert before < 0.3 < 0.5 < after, (before, after)
    assert swapper.crop_size == 256


def test_sharpen_adds_detail_and_zero_is_a_no_op() -> None:
    from faceswap.core.swapper import sharpen

    face = np.full((256, 256, 3), 100, np.uint8)
    face[:, 128:] = 160  # an edge
    assert sharpen(face, 0.0) is face
    out = sharpen(face, 0.5)
    assert out.dtype == np.uint8 and out.shape == face.shape
    assert out[0, 127, 0] < 100 < 160 < out[0, 128, 0]  # overshoot on both sides of the edge
    assert out[0, 10, 0] == 100 and out[0, 250, 0] == 160  # flat areas unchanged
