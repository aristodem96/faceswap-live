"""Eyes mask (D60): soft ellipses on both eyes in crop space, nothing elsewhere."""

from __future__ import annotations

import numpy as np

from faceswap.core.eyes_mask import EYES, eye_ellipse, eyes_mask


def landmarks_with_eyes(left: tuple[float, float], right: tuple[float, float]) -> np.ndarray:
    """106 points far away, except two horizontal eyes (20 px wide, 6 px tall) at the centers."""
    pts = np.full((106, 2), 500.0, np.float32)
    ring = np.array(
        [[np.cos(a) * 10, np.sin(a) * 3] for a in np.linspace(0, 2 * np.pi, 10, endpoint=False)]
    )
    for indices, center in zip(EYES, (left, right), strict=True):
        pts[list(indices)] = ring + center
    return pts


def test_eye_ellipse_covers_lids_and_follows_the_tilt() -> None:
    ring = np.array(
        [[np.cos(a) * 10, np.sin(a) * 3] for a in np.linspace(0, 2 * np.pi, 10, endpoint=False)]
    )
    center, (w, h), angle = eye_ellipse(ring + 50)
    assert np.allclose(center, 50, atol=0.5) and abs(angle) < 1
    assert w > 20 and h >= 0.6 * 20  # wider than the eye, tall enough for lids
    tilted = ring @ np.array([[np.cos(0.3), np.sin(0.3)], [-np.sin(0.3), np.cos(0.3)]])
    assert abs(eye_ellipse(tilted + 50)[2] - np.degrees(0.3)) < 3


def test_eyes_mask_is_one_on_the_eyes_and_zero_elsewhere() -> None:
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mask = eyes_mask(landmarks_with_eyes((80, 100), (170, 100)), identity, 256)
    assert mask.shape == (256, 256) and mask.dtype == np.float32
    assert mask[100, 80] > 0.95 and mask[100, 170] > 0.95
    assert mask[100, 125] < 0.05 and mask[180, 128] < 0.05  # between the eyes, the mouth area
