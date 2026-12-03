from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from faceswap.core.enhancer import (
    ENHANCERS,
    FFHQ_TEMPLATE,
    enhance_face,
    ffhq_matrix,
    find_enhancer,
    mask_to_crop,
)

KPS = np.array([[300, 300], [380, 300], [340, 350], [310, 390], [370, 390]], np.float32)


class WhiteEnhancer:
    name = "white"

    def __init__(self, size: int = 256) -> None:
        self.size = size
        self.calls = 0

    def enhance(self, crop: np.ndarray) -> np.ndarray:
        assert crop.shape == (self.size, self.size, 3) and crop.dtype == np.uint8
        self.calls += 1
        return np.full_like(crop, 255)


def test_ffhq_matrix_maps_landmarks_close_to_template() -> None:
    m = ffhq_matrix(KPS, 512)
    mapped = KPS @ m[:, :2].T + m[:, 2]
    assert np.abs(mapped - FFHQ_TEMPLATE * 512).max() < 25  # similarity fit, not exact


def test_mask_to_crop_composes_matrices() -> None:
    # Swap crop: frame scaled by 0.5 (no shift); enhancer crop: frame scaled by 1, shift -100.
    swap = np.array([[0.5, 0, 0], [0, 0.5, 0]], np.float64)
    enh = np.array([[1.0, 0, -100], [0, 1.0, -100]], np.float64)
    mask = np.zeros((128, 128), np.float32)
    mask[60:68, 60:68] = 1.0  # frame 120..136 → enhancer crop 20..36
    out = mask_to_crop(mask, swap, enh, 256)
    assert out.shape == (256, 256) and out.dtype == np.float32
    assert out[28, 28] == pytest.approx(1.0) and out[100, 100] == 0.0


def test_enhance_face_only_inside_mask_with_strength() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    swap_matrix = np.array([[0.5, 0, -140 * 0.5], [0, 0.5, -200 * 0.5]], np.float64)
    mask = np.zeros((128, 128), np.float32)
    mask[40:100, 40:90] = 1.0  # frame x 220..320, y 280..400
    enhancer = WhiteEnhancer()
    enhance_face(enhancer, frame, KPS, mask, swap_matrix, strength=0.5)
    assert enhancer.calls == 1
    assert 120 <= frame[340, 270].mean() <= 135  # half-blended white inside the mask
    assert frame[340, 400].max() == 0 and frame[100, 100].max() == 0  # outside untouched


def test_registry() -> None:
    assert find_enhancer("gpen_bfr_256") is ENHANCERS[0]
    assert find_enhancer("nope") is None
    assert all(e.file.endswith(".onnx") for e in ENHANCERS)


@pytest.mark.models
def test_real_enhancers_run(tmp_path: Path) -> None:
    from faceswap.core.enhancer import OnnxFaceEnhancer
    from faceswap.core.models import default_models_dir

    models = default_models_dir()
    for info in ENHANCERS:
        if not info.is_available(models):
            pytest.skip(f"{info.file} not downloaded")
        enhancer = OnnxFaceEnhancer(models / info.file)
        crop = np.full((enhancer.size, enhancer.size, 3), 128, np.uint8)
        out = enhancer.enhance(crop)
        assert out.shape == crop.shape and out.dtype == np.uint8
