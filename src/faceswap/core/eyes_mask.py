"""Eyes mask (M16, DECISIONS D60): keep the user's real eyes on top of the swapped face.

The swap models redraw the eyes from the source photo: the gaze can drift from where the user
really looks and blinks look soft. With this mask the camera's own eyes (with lids and lashes)
show through, like the mouth mask does for the mouth (Deep-Live-Cam has an eyes mask too).

2d106det eye indices (checked on a photo of 6 faces against the detector's eye points):
33-42 = the eye on the image's left, 87-96 = the eye on the image's right (10 points each:
the lid contour plus the iris center). Each eye becomes a soft ellipse along the eye's axis,
taller than the open eye so the lids and lashes are included.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]

EYES = (tuple(range(33, 43)), tuple(range(87, 97)))
WIDTH_SCALE = 1.35  # ellipse length / eye corner-to-corner width
MIN_HEIGHT = 0.6  # ellipse height ≥ this fraction of the eye width (lids + lashes, half-closed)
HEIGHT_SCALE = 1.8  # or the open eye's height times this, whichever is larger
FEATHER = 0.15  # soft edge, fraction of the eye width


def eye_ellipse(points: NDArray[Any]) -> tuple[tuple[float, float], tuple[float, float], float]:
    """(center, (full width, full height), angle in degrees) of one eye's mask, in the
    coordinates of `points` (that eye's landmarks)."""
    pts = np.asarray(points, np.float64)
    left, right = pts[np.argmin(pts[:, 0])], pts[np.argmax(pts[:, 0])]
    angle = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))
    center = pts.mean(axis=0)
    # Width and height measured along / across the eye's own axis (a tilted head).
    axis = (right - left) / max(float(np.linalg.norm(right - left)), 1e-6)
    normal = np.array([-axis[1], axis[0]])
    width = float(np.ptp((pts - center) @ axis))
    height = float(np.ptp((pts - center) @ normal))
    size = (width * WIDTH_SCALE, max(height * HEIGHT_SCALE, width * MIN_HEIGHT))
    return (float(center[0]), float(center[1])), size, angle


def eyes_mask(points: NDArray[Any], matrix: NDArray[Any], crop_size: int) -> FloatArray:
    """Soft mask of both eyes (crop_size x crop_size, 0..1) in aligned-crop space.

    `points` are the 106 landmarks in frame coords, `matrix` maps frame → crop."""
    pts = np.asarray(points, np.float64) @ matrix[:, :2].T + matrix[:, 2]
    mask = np.zeros((crop_size, crop_size), np.float32)
    widths = []
    for indices in EYES:
        center, size, angle = eye_ellipse(pts[list(indices)])
        cv2.ellipse(mask, (center, size, angle), 1.0, -1, lineType=cv2.LINE_AA)
        widths.append(size[0] / WIDTH_SCALE)
    sigma = FEATHER * float(np.mean(widths)) / 3.0
    soft = cv2.GaussianBlur(mask, (0, 0), sigma) if sigma > 0.3 else mask
    return np.asarray(np.clip(soft, 0.0, 1.0), dtype=np.float32)
