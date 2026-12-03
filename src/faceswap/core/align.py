"""Face alignment to the ArcFace template (5 landmarks → similarity transform).

Same math as insightface's `face_align.estimate_norm` (scikit-image `SimilarityTransform`, i.e.
Umeyama least squares), reimplemented in numpy: no scikit-image deprecation warning, no
per-frame skimage object overhead (DECISIONS D21).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

# ArcFace 112x112 template: left eye, right eye, nose, left mouth corner, right mouth corner.
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def umeyama_similarity(src: NDArray[Any], dst: NDArray[Any]) -> NDArray[np.float64]:
    """2x3 similarity (rotation + uniform scale + translation) mapping src → dst (least squares)."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = src.shape[0]
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - mu_src, dst - mu_dst
    cov = dst_c.T @ src_c / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(cov) < 0:
        d[-1] = -1.0
    rotation = u @ np.diag(d) @ vt
    var_src = float((src_c**2).sum() / n)
    scale = float((s * d).sum() / var_src) if var_src > 0 else 1.0
    translation = mu_dst - scale * rotation @ mu_src
    matrix: NDArray[np.float64] = np.hstack([scale * rotation, translation[:, None]])
    return matrix


def template(image_size: int) -> NDArray[np.float64]:
    """ArcFace template scaled for `image_size` (112-multiples as-is, 128-multiples shifted +8)."""
    if image_size % 112 == 0:
        return ARCFACE_DST * (image_size / 112.0)
    if image_size % 128 == 0:
        ratio = image_size / 128.0
        dst = ARCFACE_DST * ratio
        dst[:, 0] += 8.0 * ratio
        return dst
    raise ValueError(f"image_size must be a multiple of 112 or 128, got {image_size}")


def estimate_norm(kps: NDArray[Any], image_size: int) -> NDArray[np.float64]:
    """frame → aligned-crop matrix for 5 landmarks."""
    return umeyama_similarity(kps, template(image_size))


def align_face(
    image: NDArray[np.uint8], kps: NDArray[Any], image_size: int
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Aligned square crop + the frame → crop matrix."""
    matrix = estimate_norm(kps, image_size)
    crop = cv2.warpAffine(image, matrix, (image_size, image_size), borderValue=0.0)
    return np.asarray(crop, dtype=np.uint8), matrix
