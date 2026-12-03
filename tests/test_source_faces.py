from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from faceswap.core.errors import ImageReadError, NoFaceFoundError
from faceswap.core.source_faces import THUMBNAIL_SIZE, load_source_face
from tests.fakes import FakeDetector, FakeEmbedder


class NoFaces:
    def detect(self, image: np.ndarray) -> list[object]:
        return []


def write_image(tmp_path: Path) -> Path:
    path = tmp_path / "photo.png"
    cv2.imwrite(str(path), np.full((300, 400, 3), 128, np.uint8))
    return path


def test_load_source_face_with_fakes(tmp_path: Path) -> None:
    source = load_source_face(write_image(tmp_path), FakeDetector(), FakeEmbedder())
    assert source.embedding.shape == (512,)
    assert np.linalg.norm(source.embedding) == pytest.approx(1.0)
    assert source.thumbnail.shape == (THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)
    assert source.faces_in_photo == 1


def test_no_face_raises(tmp_path: Path) -> None:
    with pytest.raises(NoFaceFoundError, match="No face found"):
        load_source_face(write_image(tmp_path), NoFaces(), FakeEmbedder())


def test_unreadable_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "not_an_image.jpg"
    bad.write_bytes(b"definitely not a jpeg")
    with pytest.raises(ImageReadError):
        load_source_face(bad, FakeDetector(), FakeEmbedder())
    with pytest.raises(ImageReadError):
        load_source_face(tmp_path / "missing.png", FakeDetector(), FakeEmbedder())
