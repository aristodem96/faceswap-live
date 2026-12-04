"""Color / lighting match (M13, DECISIONS D48): the swapped face takes the camera face's colors.

The swap model re-renders the face from the source identity, so its overall brightness, white
balance and contrast can drift from the camera's (a slightly pink or grey face on a warm-lit
neck). Reinhard color transfer in LAB fixes that: per channel, the swapped crop's mean/std inside
the inner face are moved to the camera crop's. ~0.5 ms per 256 px crop.
"""

from __future__ import annotations

import cv2
import numpy as np

from faceswap.core.swapper import FloatArray, Frame

MIN_PIXELS = 64
# Contrast changes are limited: a std ratio far from 1 means the two regions are not comparable
# (e.g. a hand covers the camera face), not a lighting difference.
STD_RATIO_RANGE = (0.6, 1.6)


def match_color(face: Frame, target: Frame, region: FloatArray) -> Frame:
    """`face` recolored so that, inside `region` (> 0.5), its LAB mean/std match `target`'s.

    `face` and `target` are aligned crops of the same size (swapped and camera), BGR uint8.
    Statistics and the per-channel transform run in OpenCV on uint8 LAB (~0.5 ms; the numpy
    float version took ~4 ms per face, every frame).
    """
    inside = (region > 0.5).astype(np.uint8)
    if cv2.countNonZero(inside) < MIN_PIXELS:
        return face
    lab_face = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    mean_src, std_src = cv2.meanStdDev(lab_face, mask=inside)
    mean_dst, std_dst = cv2.meanStdDev(cv2.cvtColor(target, cv2.COLOR_BGR2LAB), mask=inside)
    ratio = np.clip(std_dst[:, 0] / np.maximum(std_src[:, 0], 1e-3), *STD_RATIO_RANGE)
    # lab' = (lab - mean_src) * ratio + mean_dst, as one affine map; uint8 output saturates.
    affine = np.zeros((3, 4), np.float64)
    affine[:, :3] = np.diag(ratio)
    affine[:, 3] = mean_dst[:, 0] - mean_src[:, 0] * ratio
    lab = cv2.transform(lab_face, affine)
    return np.ascontiguousarray(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), dtype=np.uint8)
