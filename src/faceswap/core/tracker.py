"""Face tracking across frames: stable track ids + landmark smoothing.

- Ids: detections are matched to existing tracks by bbox IoU (greedy, best first). The async swap
  worker (M4) keys its results by track id, so a swapped face is never pasted onto another face.
- Smoothing: a One Euro filter (Casiez et al., CHI 2012) on all 5 landmarks + bbox. Detector
  landmarks jitter by 1-2 px; pasted faces amplify that into visible shimmer. One Euro smooths
  hard when the face is still and follows quickly when it moves (cutoff grows with speed).
  One shared alpha per face keeps the landmark constellation rigid (no shape distortion), and
  speed is measured in face widths per second, so tuning doesn't depend on distance to camera.
- A track missed by the detector is kept ("coasting") for a few frames with its last landmarks,
  so a single missed detection doesn't flash the real face.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from faceswap.core.detector import DetectedFace

FloatArray = NDArray[np.float32]

MIN_CUTOFF_HZ = 1.0  # cutoff when still: lower = smoother, more lag
BETA = 5.0  # cutoff increase per (face width / s) of speed: higher = less lag when moving
D_CUTOFF_HZ = 1.0  # smoothing of the speed estimate itself
IOU_MATCH = 0.3
MAX_COAST_FRAMES = 2


@dataclass(frozen=True, slots=True)
class TrackedFace(DetectedFace):
    track_id: int = 0
    missed: int = 0  # consecutive frames without a matching detection (coasting)


def iou(a: NDArray[np.floating], b: NDArray[np.floating]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    area_a = float((a[2] - a[0]) * (a[3] - a[1]))
    area_b = float((b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _alpha(cutoff_hz: float, dt_s: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt_s)


class OneEuroFilter:
    """One Euro filter over a fixed-shape point array with one shared alpha per update."""

    def __init__(
        self,
        min_cutoff_hz: float = MIN_CUTOFF_HZ,
        beta: float = BETA,
        d_cutoff_hz: float = D_CUTOFF_HZ,
    ) -> None:
        self.min_cutoff_hz = min_cutoff_hz
        self.beta = beta
        self.d_cutoff_hz = d_cutoff_hz
        self._x: NDArray[np.float64] | None = None
        self._speed = 0.0
        self._t_s = 0.0

    def __call__(self, x: NDArray[np.floating], t_s: float, scale: float = 1.0) -> FloatArray:
        """Filter points `x` observed at time `t_s`; speed is divided by `scale` (face width)."""
        x64 = np.asarray(x, np.float64)
        if self._x is None or t_s <= self._t_s:
            if self._x is None:
                self._x = x64.copy()
            self._t_s = max(self._t_s, t_s)
            return self._x.astype(np.float32)
        dt = t_s - self._t_s
        # Max per-point speed (in scale units / s), itself low-pass filtered.
        raw_speed = float(np.linalg.norm((x64 - self._x).reshape(-1, 2), axis=1).max()) / dt
        raw_speed /= max(scale, 1e-6)
        self._speed += _alpha(self.d_cutoff_hz, dt) * (raw_speed - self._speed)
        a = _alpha(self.min_cutoff_hz + self.beta * self._speed, dt)
        self._x = self._x + a * (x64 - self._x)
        self._t_s = t_s
        return self._x.astype(np.float32)


class _Track:
    __slots__ = ("face", "filter", "id", "missed")

    def __init__(self, track_id: int, face: TrackedFace, smoothing: OneEuroFilter) -> None:
        self.id = track_id
        self.face = face
        self.filter = smoothing
        self.missed = 0


class FaceTracker:
    """Not thread-safe: owned by the pipeline thread."""

    def __init__(
        self,
        *,
        smoothing: bool = True,
        iou_match: float = IOU_MATCH,
        max_coast_frames: int = MAX_COAST_FRAMES,
    ) -> None:
        self.smoothing = smoothing
        self._iou_match = iou_match
        self._max_coast = max_coast_frames
        self._tracks: list[_Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()

    def update(self, detections: list[DetectedFace], t_s: float) -> tuple[TrackedFace, ...]:
        """Match `detections` (one frame, captured at `t_s` seconds) to tracks; return the
        current faces (matched, new and coasting), ordered by track id."""
        pairs = sorted(
            (
                (iou(track.face.bbox, det.bbox), ti, di)
                for ti, track in enumerate(self._tracks)
                for di, det in enumerate(detections)
            ),
            reverse=True,
        )
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for overlap, ti, di in pairs:
            if overlap < self._iou_match:
                break
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            track = self._tracks[ti]
            track.missed = 0
            track.face = self._make(track, detections[di], t_s)

        survivors: list[_Track] = []
        for ti, track in enumerate(self._tracks):
            if ti not in used_tracks:
                track.missed += 1
                if track.missed > self._max_coast:
                    continue
                track.face = _with_missed(track.face, track.missed)
            survivors.append(track)
        for di, det in enumerate(detections):
            if di not in used_dets:
                track = _Track(self._next_id, _tracked(det, self._next_id), OneEuroFilter())
                self._next_id += 1
                track.face = self._make(track, det, t_s)
                survivors.append(track)
        survivors.sort(key=lambda tr: tr.id)
        self._tracks = survivors
        return tuple(track.face for track in survivors)

    def _make(self, track: _Track, det: DetectedFace, t_s: float) -> TrackedFace:
        if not self.smoothing:
            return _tracked(det, track.id)
        width = float(det.bbox[2] - det.bbox[0])
        points = np.concatenate([det.kps.reshape(-1), det.bbox]).astype(np.float64)
        smooth = track.filter(points, t_s, scale=width)
        return TrackedFace(
            bbox=smooth[10:14].copy(),
            kps=smooth[:10].reshape(5, 2).copy(),
            score=det.score,
            track_id=track.id,
        )


def _tracked(det: DetectedFace, track_id: int) -> TrackedFace:
    return TrackedFace(bbox=det.bbox, kps=det.kps, score=det.score, track_id=track_id)


def _with_missed(face: TrackedFace, missed: int) -> TrackedFace:
    return TrackedFace(
        bbox=face.bbox, kps=face.kps, score=face.score, track_id=face.track_id, missed=missed
    )
