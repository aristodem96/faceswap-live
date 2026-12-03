from __future__ import annotations

import numpy as np

from faceswap.core.detector import DetectedFace
from faceswap.core.tracker import FaceTracker, OneEuroFilter, iou

# ~240 px wide face: typical webcam size at 720p (smoothing is tuned in face widths).
BASE_KPS = np.array([[120, 150], [240, 150], [180, 210], [135, 270], [225, 270]], np.float32)


def face(dx: float = 0.0, dy: float = 0.0, score: float = 0.9) -> DetectedFace:
    shift = np.array([dx, dy], np.float32)
    bbox = np.array([60 + dx, 60 + dy, 300 + dx, 330 + dy], np.float32)
    return DetectedFace(bbox=bbox, kps=BASE_KPS + shift, score=score)


def test_iou() -> None:
    a = np.array([0, 0, 10, 10], np.float32)
    assert iou(a, a) == 1.0
    assert iou(a, np.array([20, 20, 30, 30], np.float32)) == 0.0
    assert abs(iou(a, np.array([5, 0, 15, 10], np.float32)) - 1 / 3) < 1e-6


def test_ids_are_stable_while_faces_move() -> None:
    tracker = FaceTracker(smoothing=False)
    first = tracker.update([face(0), face(900)], 0.0)
    assert [f.track_id for f in first] == [1, 2]
    # Detector order changes, faces move a bit: ids follow the faces, not the list order.
    second = tracker.update([face(905, 3), face(6, 2)], 0.033)
    by_id = {f.track_id: f for f in second}
    assert set(by_id) == {1, 2}
    assert by_id[1].bbox[0] < 500 < by_id[2].bbox[0]


def test_new_face_gets_new_id_and_lost_face_coasts_then_disappears() -> None:
    tracker = FaceTracker(smoothing=False, max_coast_frames=2)
    tracker.update([face(0)], 0.0)
    out = tracker.update([], 0.033)
    assert [(f.track_id, f.missed) for f in out] == [(1, 1)]
    out = tracker.update([], 0.066)
    assert [(f.track_id, f.missed) for f in out] == [(1, 2)]
    assert tracker.update([], 0.1) == ()
    assert [f.track_id for f in tracker.update([face(0)], 0.133)] == [2]


def test_reset_forgets_tracks() -> None:
    tracker = FaceTracker()
    tracker.update([face(0)], 0.0)
    tracker.reset()
    assert [f.track_id for f in tracker.update([face(0)], 0.033)] == [2]


def test_smoothing_reduces_jitter_of_still_face() -> None:
    rng = np.random.default_rng(0)
    raw, smooth = [], []
    tracker = FaceTracker(smoothing=True)
    for i in range(90):
        noise = rng.normal(0.0, 1.5, 2)
        out = tracker.update([face(*noise)], i / 30)
        raw.append(noise[0])
        smooth.append(float(out[0].kps[2, 0] - BASE_KPS[2, 0]))
    assert np.std(smooth[30:]) < 0.5 * np.std(raw[30:])


def test_smoothing_follows_fast_motion_with_small_lag() -> None:
    tracker = FaceTracker(smoothing=True)
    speed = 600.0  # px/s ≈ 2.5 face widths per second: a quick head movement
    for i in range(30):
        out = tracker.update([face(speed * i / 30)], i / 30)
    lag = speed * 29 / 30 - float(out[0].kps[2, 0] - BASE_KPS[2, 0])
    assert 0 <= lag < 10.0, lag  # < half of one frame's motion (20 px), i.e. < 17 ms


def test_one_euro_keeps_shape_rigid() -> None:
    f = OneEuroFilter()
    pts = BASE_KPS.astype(np.float64)
    f(pts, 0.0, scale=240)
    out = f(pts + np.array([30.0, 0.0]), 1 / 30, scale=240)
    offsets = out - BASE_KPS
    np.testing.assert_allclose(
        offsets, np.broadcast_to(offsets[0], offsets.shape), atol=1e-4
    )  # same shift for every point
