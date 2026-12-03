from __future__ import annotations

import cv2
import numpy as np

from faceswap.core.landmarks import BROWS, CHIN, CONTOUR, JAW_PATH, face_outline, region_mask


def synthetic_points() -> np.ndarray:
    """106 points: a U-shaped jaw of a frontal face centered at x=200, brows at y=160.

    Jaw points are laid out in the real 2d106det index order (JAW_PATH), chin = point 0.
    """
    pts = np.full((106, 2), 200.0, np.float32)
    angles = np.linspace(np.pi, 0, 33)  # left temple → chin → right temple
    path = list(JAW_PATH)
    pts[path, 0] = 200 + 80 * np.cos(angles)
    pts[path, 1] = 170 + 100 * np.sin(angles)
    pts[BROWS, 0] = np.linspace(140, 260, len(BROWS))
    pts[BROWS, 1] = 160
    return pts


def test_outline_raises_brows_towards_forehead() -> None:
    pts = synthetic_points()
    outline = face_outline(pts)
    assert outline.shape == (33 + len(BROWS), 2)
    assert outline[33:, 1].max() < 160  # above the brows
    assert pts[CHIN, 1] == outline[:33, 1].max()


def test_jaw_path_covers_contour_once() -> None:
    assert sorted(JAW_PATH) == list(range(33))
    assert JAW_PATH[16] == CHIN


def test_forehead_is_raised_straight_up_for_frontal_face() -> None:
    # Regression: "up" was measured from a jaw-side point (16), so the forehead was pushed
    # sideways and the mask covered background next to the head (visible shimmer when turning).
    pts = synthetic_points()
    raised = face_outline(pts)[33:]
    assert abs(float(raised[:, 0].mean() - pts[BROWS, 0].mean())) < 1.0
    assert (
        raised[:, 0].min() >= pts[CONTOUR, 0].min() and raised[:, 0].max() <= pts[CONTOUR, 0].max()
    )


def test_region_mask_is_zero_on_and_outside_the_outline() -> None:
    pts = synthetic_points()
    outline = face_outline(pts)
    # Identity-like matrix: crop = frame region (72..328) scaled 0.5 → 128x128.
    matrix = np.array([[0.5, 0, -72 * 0.5], [0, 0.5, -72 * 0.5]], np.float64)
    mask = region_mask(outline, matrix, 128)
    assert mask.shape == (128, 128) and mask.dtype == np.float32
    assert mask[64, 64] > 0.99  # face center fully swapped
    hull = cv2.convexHull(np.round(outline @ matrix[:, :2].T + matrix[:, 2]).astype(np.int32))
    outside = np.ones((128, 128), np.uint8)
    cv2.fillConvexPoly(outside, hull, 0)
    assert mask[outside.astype(bool)].max() < 0.02  # ears/hair/background untouched
