from __future__ import annotations

import cv2
import numpy as np

from faceswap.core.color_match import match_color
from faceswap.core.swapper import face_mask


def lab_mean(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[region > 0.5].mean(axis=0)


def test_swapped_face_takes_the_camera_colors() -> None:
    rng = np.random.default_rng(0)
    face = np.clip(rng.normal((90, 110, 200), 12, (128, 128, 3)), 0, 255).astype(np.uint8)
    target = np.clip(rng.normal((60, 140, 160), 12, (128, 128, 3)), 0, 255).astype(np.uint8)
    region = face_mask(128)
    out = match_color(face, target, region)
    assert out.shape == face.shape and out.dtype == np.uint8
    assert np.abs(lab_mean(out, region) - lab_mean(target, region)).max() < 2.0
    assert np.abs(lab_mean(face, region) - lab_mean(target, region)).max() > 10.0


def test_contrast_change_is_limited_and_empty_region_is_a_no_op() -> None:
    face = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    flat = np.full((64, 64, 3), 128, np.uint8)  # no contrast at all in the camera crop
    out = match_color(face, flat, np.ones((64, 64), np.float32))
    assert out.std() > 0.5 * face.std() * 0.5  # not flattened to one color
    empty = np.zeros((64, 64), np.float32)
    assert match_color(face, flat, empty) is face
