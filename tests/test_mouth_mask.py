from __future__ import annotations

import numpy as np

from faceswap.core.mouth_mask import OUTER_LIPS, cut_out, mouth_mask, mouth_polygon


def lips_points(cx: float = 64, cy: float = 90, rx: float = 20, ry: float = 8) -> np.ndarray:
    """106 points; outer lips on an ellipse (in contour path order), the rest far away."""
    pts = np.full((106, 2), 5.0, np.float32)
    a = np.linspace(np.pi, -np.pi, len(OUTER_LIPS), endpoint=False)
    pts[list(OUTER_LIPS), 0] = cx + rx * np.cos(a)
    pts[list(OUTER_LIPS), 1] = cy - ry * np.sin(a)
    return pts


IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], np.float64)


def test_outer_lips_are_distinct_mouth_points() -> None:
    assert len(set(OUTER_LIPS)) == len(OUTER_LIPS) == 12
    assert all(52 <= i <= 71 for i in OUTER_LIPS)


def test_polygon_scales_around_center() -> None:
    pts = lips_points()
    poly = mouth_polygon(pts, 2.0)
    np.testing.assert_allclose(poly.mean(axis=0), [64, 90], atol=1e-3)
    assert np.ptp(poly[:, 0]) == np.float32(2.0) * np.ptp(pts[list(OUTER_LIPS), 0])


def test_mask_covers_mouth_only() -> None:
    mask = mouth_mask(lips_points(), IDENTITY, 128, size=1.0, feather=0.0)
    assert mask.shape == (128, 128) and mask.dtype == np.float32
    assert mask[90, 64] == 1.0
    assert mask[60, 64] == 0.0 and mask[90, 100] == 0.0  # nose area, cheek
    assert mask.min() >= 0.0 and mask.max() <= 1.0


def test_size_and_feather_grow_the_mask() -> None:
    pts = lips_points()
    base = mouth_mask(pts, IDENTITY, 128, size=1.0, feather=0.0)
    bigger = mouth_mask(pts, IDENTITY, 128, size=1.5, feather=0.0)
    soft = mouth_mask(pts, IDENTITY, 128, size=1.0, feather=0.3)
    assert bigger.sum() > base.sum() * 2
    assert base[90, 90] == 0.0 < soft[90, 90] < 0.5  # soft edge reaches outside the lips
    assert soft[90, 64] > 0.9
    default = mouth_mask(pts, IDENTITY, 128, size=1.0)  # default feather
    assert default[90, 64] > 0.99  # the center stays fully the original mouth


def test_mask_follows_matrix() -> None:
    # frame → crop: scale 0.5 and shift; lips at (128, 180) in the frame land at (64, 90).
    matrix = np.array([[0.5, 0, 0], [0, 0.5, 0]], np.float64)
    mask = mouth_mask(lips_points(128, 180, 40, 16), matrix, 128, size=1.0, feather=0.0)
    assert mask[90, 64] == 1.0 and mask[30, 30] == 0.0


def test_cut_out() -> None:
    face = np.ones((4, 4), np.float32)
    mouth = np.zeros((4, 4), np.float32)
    mouth[1, 1], mouth[2, 2] = 1.0, 0.25
    out = cut_out(face, mouth)
    assert out[1, 1] == 0.0 and out[2, 2] == 0.75 and out[0, 0] == 1.0
    assert out.dtype == np.float32
