from __future__ import annotations

import warnings

import numpy as np
import pytest

from faceswap.core.align import align_face, estimate_norm, umeyama_similarity

KPS = np.array(
    [[520.3, 300.1], [610.8, 296.4], [566.0, 352.7], [530.2, 405.9], [603.5, 401.2]], np.float32
)


def test_umeyama_recovers_exact_similarity() -> None:
    angle, scale, tx, ty = 0.3, 1.7, 12.0, -5.0
    c, s = np.cos(angle) * scale, np.sin(angle) * scale
    m = np.array([[c, -s, tx], [s, c, ty]])
    dst = KPS @ m[:, :2].T + m[:, 2]
    np.testing.assert_allclose(umeyama_similarity(KPS, dst), m, atol=1e-9)


@pytest.mark.parametrize("size", [112, 128])
def test_estimate_norm_matches_insightface(size: int) -> None:
    from insightface.utils import face_align

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # skimage estimate() deprecation
        expected = face_align.estimate_norm(KPS, size)
    # insightface keeps the template in float32 → ~1e-5 px differences.
    np.testing.assert_allclose(estimate_norm(KPS, size), expected, rtol=0, atol=1e-4)


def test_align_face_maps_kps_onto_template() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    crop, matrix = align_face(frame, KPS, 128)
    assert crop.shape == (128, 128, 3) and crop.dtype == np.uint8
    mapped = KPS @ matrix[:, :2].T + matrix[:, 2]
    assert np.all((mapped > 20) & (mapped < 110))


def test_template_rejects_bad_size() -> None:
    with pytest.raises(ValueError):
        estimate_norm(KPS, 100)
