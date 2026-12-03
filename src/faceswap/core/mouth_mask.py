"""Mouth mask (M5): keep the user's real mouth (lips, teeth, tongue) on top of the swapped face.

inswapper renders the mouth interior poorly (blurred teeth, a "rubber" mouth while talking). The
mask is the outer lip contour of the 106-point landmarks, scaled around its center and feathered,
in aligned-crop space. It is cut out of the face blend mask: alpha = face * (1 - mouth), so the
original frame shows through there with no extra paste pass (DECISIONS D29).

2d106det mouth indices (checked on real frames): corners 52 (image-left) and 61 (image-right);
outer upper lip 64-63-71-67-68, outer lower lip 55-56-53-59-58; the rest (54, 57, 60, 62, 65, 66,
69, 70) is the inner lip line.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]

# Outer lip contour in path order: left corner → upper lip → right corner → lower lip.
OUTER_LIPS = (52, 64, 63, 71, 67, 68, 61, 58, 59, 53, 56, 55)

DEFAULT_SIZE = 1.3  # contour scale around its center: 1.0 = exactly the lips
DEFAULT_FEATHER = 0.15  # soft edge width as a fraction of the mouth width
SIZE_RANGE = (1.0, 2.5)
FEATHER_RANGE = (0.0, 0.5)


def mouth_polygon(points: NDArray[Any], size: float = DEFAULT_SIZE) -> FloatArray:
    """Outer lip contour (frame coords) scaled by `size` around its centroid."""
    lips = np.asarray(points, np.float32)[list(OUTER_LIPS)]
    center = lips.mean(axis=0)
    return np.asarray(center + (lips - center) * np.float32(size), dtype=np.float32)


def mouth_mask(
    points: NDArray[Any],
    matrix: NDArray[Any],
    crop_size: int,
    *,
    size: float = DEFAULT_SIZE,
    feather: float = DEFAULT_FEATHER,
) -> FloatArray:
    """Soft mouth mask (crop_size x crop_size, 0..1) in aligned-crop space.

    `points` are the 106 landmarks in frame coords, `matrix` maps frame → crop. The feather is
    centered on the scaled contour (half inside, half outside).
    """
    poly = mouth_polygon(points, size).astype(np.float64) @ matrix[:, :2].T + matrix[:, 2]
    mask = np.zeros((crop_size, crop_size), np.float32)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
    width = float(np.ptp(poly[:, 0]))
    sigma = feather * width / 3.0  # ~ the whole transition spans `feather * width`
    soft = cv2.GaussianBlur(mask, (0, 0), sigma) if sigma > 0.3 else mask
    return np.asarray(np.clip(soft, 0.0, 1.0), dtype=np.float32)


def cut_out(face_alpha: NDArray[Any], mouth: NDArray[Any]) -> FloatArray:
    """Face blend mask with the mouth removed: the original frame shows through the mouth."""
    return np.asarray(face_alpha * (1.0 - mouth), dtype=np.float32)
