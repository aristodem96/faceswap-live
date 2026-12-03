from __future__ import annotations

import numpy as np

from faceswap.core.face_finder import FaceFinder
from tests.fakes import BlobDetector, draw_face


def frame_with(*positions: tuple[int, int]) -> np.ndarray:
    image = np.zeros((480, 640, 3), np.uint8)
    for x, y in positions:
        draw_face(image, x, y)
    return image


def test_first_frame_scans_full_frame_then_only_rois() -> None:
    det = BlobDetector()
    finder = FaceFinder(full_scan_interval=100)
    faces = finder.find(det, frame_with((100, 100)), 0.0)
    assert len(faces) == 1 and det.input_shapes == [(480, 640)]
    det.input_shapes.clear()
    for i in range(1, 5):
        faces = finder.find(det, frame_with((100 + 5 * i, 100)), i / 30)
    assert all(shape[0] < 480 for shape in det.input_shapes)  # ROI only
    assert len(faces) == 1 and faces[0].track_id == 1


def test_roi_coordinates_are_mapped_back_to_the_frame() -> None:
    finder = FaceFinder(full_scan_interval=100)
    finder.tracker.smoothing = False
    det = BlobDetector()
    finder.find(det, frame_with((200, 150)), 0.0)
    faces = finder.find(det, frame_with((210, 155)), 1 / 30)
    np.testing.assert_allclose(faces[0].bbox, [210, 155, 270, 215])


def test_new_face_is_found_by_periodic_full_scan() -> None:
    det = BlobDetector()
    finder = FaceFinder(full_scan_interval=3)
    finder.find(det, frame_with((100, 100)), 0.0)
    counts = [len(finder.find(det, frame_with((100, 100), (400, 300)), i / 30)) for i in (1, 2, 3)]
    assert counts == [1, 1, 2]
    ids = {f.track_id for f in finder.find(det, frame_with((100, 100), (400, 300)), 0.2)}
    assert ids == {1, 2}  # no duplicate track for the ROI-detected face


def test_lost_face_is_dropped_and_full_scan_resumes() -> None:
    det = BlobDetector()
    finder = FaceFinder(full_scan_interval=100)
    finder.find(det, frame_with((100, 100)), 0.0)
    for i in range(1, 4):
        finder.find(det, frame_with(), i / 30)  # coasts 2 frames, then dropped
    det.input_shapes.clear()
    faces = finder.find(det, frame_with((300, 200)), 0.2)
    assert (480, 640) in det.input_shapes and [f.track_id for f in faces] == [2]
