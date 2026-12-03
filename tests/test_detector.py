from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from faceswap.core.detector import FaceDetector, lazy_face_detector
from faceswap.core.errors import ModelNotFoundError
from faceswap.core.models import default_models_dir, resolve_models_dir


def test_missing_model_raises_without_downloading(tmp_path: Path) -> None:
    with pytest.raises(ModelNotFoundError, match=r"det_10g\.onnx"):
        FaceDetector(tmp_path)
    assert list(tmp_path.iterdir()) == []  # nothing was downloaded


def test_det_size_must_be_multiple_of_32(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        FaceDetector(tmp_path, det_size=600)


@pytest.fixture(scope="module")
def detector() -> FaceDetector:
    return FaceDetector(default_models_dir() / "buffalo_l")


@pytest.fixture(scope="module")
def group_frame() -> np.ndarray:
    # Sample group photo bundled with the insightface package (not a user photo).
    import insightface

    path = Path(insightface.__file__).parent / "data" / "images" / "t1.jpg"
    image = cv2.imread(str(path))
    assert image is not None
    return cv2.resize(image, (1280, 720))


@pytest.mark.models
def test_detects_faces_in_sample_photo(detector: FaceDetector, group_frame: np.ndarray) -> None:
    faces = detector.detect(group_frame)
    assert len(faces) == 6
    h, w = group_frame.shape[:2]
    for face in faces:
        x1, y1, x2, y2 = face.bbox
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert face.kps.shape == (5, 2) and face.kps.dtype == np.float32
        # Landmarks lie (roughly) inside the box.
        assert np.all(face.kps[:, 0] > x1 - 5) and np.all(face.kps[:, 0] < x2 + 5)
        assert np.all(face.kps[:, 1] > y1 - 5) and np.all(face.kps[:, 1] < y2 + 5)
        assert 0.5 <= face.score <= 1.0
    assert detector.providers[0] == "CoreMLExecutionProvider"


@pytest.mark.models
def test_no_faces_in_blank_frame(detector: FaceDetector) -> None:
    assert detector.detect(np.zeros((720, 1280, 3), np.uint8)) == []


def test_lazy_detector_with_empty_models_root_reports_missing_file(tmp_path: Path) -> None:
    lazy = lazy_face_detector(tmp_path)
    assert lazy.wait(5.0) is None
    assert isinstance(lazy.error, ModelNotFoundError)
    assert "buffalo_l" in str(lazy.error)


@pytest.mark.models
def test_app_default_wiring_finds_detector() -> None:
    """Same call the main window makes with a default config (regression: wrong models dir)."""
    lazy = lazy_face_detector(resolve_models_dir(""))
    assert lazy.wait(60.0) is not None, lazy.error
