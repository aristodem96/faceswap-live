from __future__ import annotations

import threading

import cv2
import pytest

from faceswap.core import cameras
from faceswap.core.cameras import (
    CameraDevice,
    camera_names_in_opencv_order,
    list_cameras,
    probe_cameras,
)
from faceswap.core.capture import CameraCapture, CapturedFrame, CaptureFormat
from faceswap.core.errors import CameraError
from faceswap.core.frame_slot import LatestSlot
from faceswap.core.permissions import CameraAccess, camera_access
from faceswap.core.pipeline import ProcessedFrame
from faceswap.core.session import LiveSession
from tests.fakes import FakeCamera, wait_until


def test_capture_publishes_frames_and_releases_camera() -> None:
    cam = FakeCamera()
    slot: LatestSlot[CapturedFrame] = LatestSlot()
    started: list[CaptureFormat] = []
    capture = CameraCapture(
        0, slot, width=1280, height=720, source_factory=lambda _i: cam, on_started=started.append
    )
    capture.start()
    assert wait_until(lambda: slot.seq >= 5)
    capture.stop()
    assert not capture.is_running
    assert cam.released.is_set()
    assert started == [CaptureFormat(width=64, height=48, fps=200.0)]
    assert cam.props[cv2.CAP_PROP_FRAME_WIDTH] == 1280
    latest = slot.latest()
    assert latest is not None
    seq, frame = latest
    assert frame.seq == seq
    assert frame.image.shape == (48, 64, 3)
    assert int(frame.image[0, 0, 0]) == frame.seq % 256


def test_capture_reports_error_when_camera_cannot_open() -> None:
    cam = FakeCamera(opened=False)
    errors: list[CameraError] = []
    capture = CameraCapture(3, LatestSlot(), source_factory=lambda _i: cam, on_error=errors.append)
    capture.start()
    assert wait_until(lambda: not capture.is_running)
    assert len(errors) == 1
    assert "Cannot open camera 3" in str(errors[0])
    assert "Privacy & Security" in str(errors[0])
    assert cam.released.is_set()


def test_capture_reports_error_when_frames_stop() -> None:
    cam = FakeCamera(fail_after=3)
    errors: list[CameraError] = []
    capture = CameraCapture(
        0, LatestSlot(), source_factory=lambda _i: cam, frame_timeout_s=0.1, on_error=errors.append
    )
    capture.start()
    assert wait_until(lambda: not capture.is_running)
    assert len(errors) == 1
    assert "stopped delivering frames" in str(errors[0])


def test_session_end_to_end_with_slow_consumer() -> None:
    cam = FakeCamera(fps=500)
    results: list[ProcessedFrame] = []
    got_result = threading.Event()

    def on_result(r: ProcessedFrame) -> None:
        results.append(r)
        got_result.set()

    session = LiveSession(0, on_result=on_result, source_factory=lambda _i: cam)
    session.start()
    assert got_result.wait(3.0)
    assert wait_until(lambda: len(results) >= 10)
    session.stop()
    session.stop()  # idempotent
    assert cam.released.is_set()
    assert not session.capture.is_running
    assert not session.pipeline.is_running

    seqs = [r.seq for r in results]
    assert seqs == sorted(set(seqs)), "results must be strictly increasing (no duplicates)"
    latest = session.latest_result()
    assert latest is not None and latest.seq == seqs[-1]
    assert all(r.t_done_ns >= r.t_capture_ns for r in results)
    stats = session.stats()
    assert stats.capture_format == CaptureFormat(64, 48, 500.0)


def test_probe_cameras_stops_at_first_missing_index() -> None:
    cams = {0: FakeCamera(640, 480), 1: FakeCamera(1920, 1080)}

    def factory(i: int) -> FakeCamera:
        return cams.get(i, FakeCamera(opened=False))

    devices = probe_cameras(source_factory=factory, names=["Built-in"])
    assert [(d.index, d.name, d.width, d.height) for d in devices] == [
        (0, "Built-in", 640, 480),
        (1, "Camera 1", 1920, 1080),
    ]
    assert all(c.released.is_set() for c in cams.values())


def test_list_cameras_uses_system_profiler_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cameras, "system_camera_names", lambda: ["FaceTime HD", ""])
    assert list_cameras() == [CameraDevice(0, "FaceTime HD"), CameraDevice(1, "Camera 1")]
    assert CameraDevice(0, "X").label == "0: X"
    assert CameraDevice(0, "X", 1280, 720).label == "0: X (1280x720)"


def test_camera_access_returns_valid_status() -> None:
    # Real system call; any concrete value is fine, it must just not crash.
    assert isinstance(camera_access(), CameraAccess)


# Real output shape from the dev machine (system_profiler order != OpenCV order).
SYSTEM_PROFILER_JSON = """{
  "SPCameraDataType" : [
    {"_name" : "FaceTime HD", "spcamera_unique-id" : "1FD4B3A2-236E-492B-8CE5-255DD288CE50"},
    {"_name" : "iPhone", "spcamera_unique-id" : "13425481-86C4-4C78-A9AA-573900000001"}
  ]
}"""


def test_names_sorted_by_unique_id_like_opencv() -> None:
    assert camera_names_in_opencv_order(SYSTEM_PROFILER_JSON) == ["iPhone", "FaceTime HD"]


def test_names_without_unique_id_are_unreliable() -> None:
    data = '{"SPCameraDataType": [{"_name": "A", "spcamera_unique-id": "2"}, {"_name": "B"}]}'
    assert camera_names_in_opencv_order(data) == []


def test_names_empty_output() -> None:
    assert camera_names_in_opencv_order("{}") == []
