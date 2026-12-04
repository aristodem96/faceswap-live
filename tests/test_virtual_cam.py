from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import pytest

from faceswap.output.virtual_cam import VirtualCamError, VirtualCamSink, open_obs_camera


class FakeVirtualCamera:
    device = "Fake Virtual Camera"

    def __init__(self, width: int, height: int, fps: float, fail_after: int | None = None) -> None:
        self.size = (width, height)
        self.fps = fps
        self.sent: list[np.ndarray] = []
        self.closed = False
        self.fail_after = fail_after
        self.tick = threading.Event()

    def send(self, frame: np.ndarray) -> None:
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            raise RuntimeError("extension gone")
        assert frame.shape == (self.size[1], self.size[0], 3) and frame.dtype == np.uint8
        self.sent.append(frame)

    def sleep_until_next_frame(self) -> None:
        time.sleep(1 / self.fps)

    def close(self) -> None:
        self.closed = True


def wait_for(predicate: Any, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def make_sink(**kw: Any) -> tuple[VirtualCamSink, list[FakeVirtualCamera]]:
    cams: list[FakeVirtualCamera] = []

    def factory(w: int, h: int, fps: float) -> FakeVirtualCamera:
        cams.append(FakeVirtualCamera(w, h, fps, **kw))
        return cams[-1]

    return VirtualCamSink(64, 48, 200.0, camera_factory=factory), cams


def test_sends_black_until_first_frame_then_repeats_latest() -> None:
    sink, cams = make_sink()
    sink.start()
    cam = cams[0]
    assert cam.size == (64, 48) and sink.device == "Fake Virtual Camera"
    assert wait_for(lambda: len(cam.sent) >= 2)
    assert cam.sent[0].max() == 0  # black before any processed frame
    sink.submit(np.full((48, 64, 3), 200, np.uint8))
    assert wait_for(lambda: cam.sent[-1].max() == 200)
    n = len(cam.sent)
    assert wait_for(lambda: len(cam.sent) >= n + 3)  # no new frames: the last one is re-sent
    assert all(f.max() == 200 for f in cam.sent[n:])
    sink.stop()
    assert cam.closed and not sink.is_running
    sink.stop()  # idempotent
    sink.submit(np.zeros((48, 64, 3), np.uint8))  # after stop: ignored, no error


def test_resizes_frames_of_another_size() -> None:
    sink, cams = make_sink()
    sink.start()
    sink.submit(np.full((96, 128, 3), 77, np.uint8))
    assert wait_for(lambda: bool(cams[0].sent) and cams[0].sent[-1].max() == 77)
    sink.stop()


def test_send_failure_stops_thread_and_reports() -> None:
    sink, cams = make_sink(fail_after=2)
    sink.start()
    assert wait_for(lambda: not sink.is_running)
    assert sink.error == "extension gone"
    sink.stop()
    assert cams[0].closed


def test_missing_obs_becomes_virtual_cam_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import pyvirtualcam

    def missing(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("'obs' backend: OBS Virtual Camera is not installed in your system.")

    monkeypatch.setattr(pyvirtualcam, "Camera", missing)
    with pytest.raises(VirtualCamError, match="Install OBS Studio"):
        open_obs_camera(1280, 720, 30.0)


def test_busy_camera_mentions_stopping_obs(monkeypatch: pytest.MonkeyPatch) -> None:
    import pyvirtualcam

    def busy(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("'obs' backend: virtual camera output could not be started")

    monkeypatch.setattr(pyvirtualcam, "Camera", busy)
    with pytest.raises(VirtualCamError, match="Stop Virtual Camera"):
        open_obs_camera(1280, 720, 30.0)


def test_lip_sync_holds_each_frame_back_by_delay_s() -> None:
    sink, cams = make_sink()
    sink.delay_s = 0.3
    sink.start()
    cam = cams[0]
    red = np.zeros((48, 64, 3), np.uint8)
    red[..., 2] = 255
    submitted = time.monotonic()
    sink.submit(red)
    assert wait_for(lambda: any(f[0, 0, 2] == 255 for f in cam.sent), timeout_s=2.0)
    first_red = next(i for i, f in enumerate(cam.sent) if f[0, 0, 2] == 255)
    waited = time.monotonic() - submitted
    assert waited >= 0.29  # the picture came out only after the voice's delay
    assert all(not f.any() for f in cam.sent[:first_red])  # black (the older picture) before
    sink.delay_s = 0.0  # off: new frames go out right away
    blue = np.zeros((48, 64, 3), np.uint8)
    blue[..., 0] = 255
    t = time.monotonic()
    sink.submit(blue)
    assert wait_for(lambda: cam.sent[-1][0, 0, 0] == 255, timeout_s=1.0)
    assert time.monotonic() - t < 0.2
    sink.stop()
