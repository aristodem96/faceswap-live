"""Where to run the detector each frame (DECISIONS D23).

- Tracked faces: detect only inside a square ROI around the face's last (smoothed) box,
  `ROI_SCALE` times its size. The detector letterboxes its input to det_size (320), so the face
  gets more input pixels than in a full-frame pass → steadier landmarks, ~same cost (one ANE run).
- Full frame: when nothing is tracked, and every `full_scan_interval` frames to pick up new faces.
  Full-frame faces that overlap a tracked face are dropped (the ROI result is more precise).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from faceswap.core.detector import DetectedFace, Detector
from faceswap.core.tracker import IOU_MATCH, FaceTracker, TrackedFace, iou

ROI_SCALE = 1.8  # measured: 1.6-2.0 all give ~1.4-1.9 px landmark diff vs 640 full frame
FULL_SCAN_INTERVAL = 10  # frames (~0.33 s at 30 fps): delay before a NEW face gets swapped


def roi_box(face: DetectedFace, frame_w: int, frame_h: int, scale: float) -> tuple[int, ...]:
    """(x0, y0, x1, y1) square around the face box, clipped to the frame."""
    x1, y1, x2, y2 = (float(v) for v in face.bbox)
    half = max(x2 - x1, y2 - y1) * scale / 2
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (
        max(int(cx - half), 0),
        max(int(cy - half), 0),
        min(int(cx + half + 1), frame_w),
        min(int(cy + half + 1), frame_h),
    )


def shifted(face: DetectedFace, dx: float, dy: float) -> DetectedFace:
    offset = np.array([dx, dy], np.float32)
    return DetectedFace(
        bbox=face.bbox + np.tile(offset, 2), kps=face.kps + offset, score=face.score
    )


class FaceFinder:
    """Detection strategy + tracking. Not thread-safe: owned by the pipeline thread."""

    def __init__(
        self,
        tracker: FaceTracker | None = None,
        *,
        roi_scale: float = ROI_SCALE,
        full_scan_interval: int = FULL_SCAN_INTERVAL,
    ) -> None:
        self.tracker = tracker or FaceTracker()
        self._roi_scale = roi_scale
        self._interval = max(full_scan_interval, 1)
        self._faces: tuple[TrackedFace, ...] = ()
        self._since_full_scan = 0

    def reset(self) -> None:
        self.tracker.reset()
        self._faces = ()
        self._since_full_scan = 0

    def find(
        self, detector: Detector, image: NDArray[np.uint8], t_s: float
    ) -> tuple[TrackedFace, ...]:
        h, w = image.shape[:2]
        detections: list[DetectedFace] = []
        for face in self._faces:
            x0, y0, x1, y1 = roi_box(face, w, h, self._roi_scale)
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            found = detector.detect(image[y0:y1, x0:x1])
            if not found:
                continue
            # Several faces in the ROI (people close together): take the one at this track.
            candidates = [shifted(f, x0, y0) for f in found]
            best = max(candidates, key=lambda f: iou(f.bbox, face.bbox))
            if iou(best.bbox, face.bbox) >= IOU_MATCH and not any(
                iou(best.bbox, d.bbox) >= IOU_MATCH for d in detections
            ):
                detections.append(best)

        self._since_full_scan += 1
        if not self._faces or self._since_full_scan >= self._interval:
            self._since_full_scan = 0
            known = [f.bbox for f in self._faces] + [d.bbox for d in detections]
            for det in detector.detect(image):
                if all(iou(det.bbox, box) < IOU_MATCH for box in known):
                    detections.append(det)

        self._faces = self.tracker.update(detections, t_s)
        return self._faces
