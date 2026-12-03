"""Color / lighting match (M13, DECISIONS D48): the swapped face takes the camera face's colors.

The swap model re-renders the face from the source identity, so its overall brightness, white
balance and contrast can drift from the camera's (a slightly pink or grey face on a warm-lit
neck). Reinhard color transfer in LAB fixes that: per channel, the swapped crop's mean/std inside
the inner face are moved to the camera crop's. ~1 ms per 256 px crop.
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
    """
    inside = region > 0.5
    if int(inside.sum()) < MIN_PIXELS:
        return face
    lab_face = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_target = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    src, dst = lab_face[inside], lab_target[inside]
    mean_src, std_src = src.mean(axis=0), src.std(axis=0)
    mean_dst, std_dst = dst.mean(axis=0), dst.std(axis=0)
    ratio = np.clip(std_dst / np.maximum(std_src, 1e-3), *STD_RATIO_RANGE)
    lab = (lab_face - mean_src) * ratio + mean_dst
    out = np.clip(lab + 0.5, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(out, cv2.COLOR_LAB2BGR), dtype=np.uint8)
