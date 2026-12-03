"""Headless UI tests (Qt offscreen platform) with a fake camera — no hardware needed."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from faceswap.config import AppConfig
from faceswap.core.cameras import CameraDevice
from faceswap.core.capture import CaptureFormat
from faceswap.core.detector import Detector
from faceswap.core.errors import ModelNotFoundError
from faceswap.core.models import LazyModel
from faceswap.core.permissions import CameraAccess
from faceswap.core.pipeline import ProcessedFrame
from faceswap.core.session import LiveSession, SessionStats
from faceswap.ui.main_window import MainWindow
from faceswap.ui.overlay import format_overlay
from tests.fakes import FakeCamera, FakeDetector, FakeEmbedder, FakeSwapper


@pytest.fixture(scope="module")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    yield app


def process_until(app: QApplication, predicate: Callable[[], bool], timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def make_window(
    cam: FakeCamera,
    devices: list[CameraDevice] | None = None,
    access: CameraAccess = CameraAccess.AUTHORIZED,
    access_after_request: CameraAccess = CameraAccess.AUTHORIZED,
    requests: list[int] | None = None,
    detector: LazyModel[Detector] | None = None,
    swapper: LazyModel[Any] | None = None,
) -> MainWindow:
    def request() -> CameraAccess:
        if requests is not None:
            requests.append(1)
        return access_after_request

    if devices is None:
        devices = [CameraDevice(0, "Fake", cam.width, cam.height)]

    def factory(index: int, **kwargs: Any) -> LiveSession:
        return LiveSession(index, source_factory=lambda _i: cam, **kwargs)

    return MainWindow(
        AppConfig(),
        probe=lambda: devices,
        session_factory=factory,
        access_check=lambda: access,
        access_request=request,
        detector=detector or LazyModel("det", FakeDetector),
        swapper=swapper or LazyModel("sw", FakeSwapper),
        embedder=LazyModel("emb", FakeEmbedder),
    )


def test_start_shows_frames_then_stop(qapp: QApplication) -> None:
    cam = FakeCamera(fps=100)
    window = make_window(cam)
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    assert window.camera_combo.count() == 1

    window.start_session()
    assert window.is_running
    assert process_until(qapp, lambda: window.video._image is not None)
    assert process_until(qapp, lambda: any("Camera" in line for line in window.video._overlay))

    window.stop_session()
    assert not window.is_running
    assert cam.released.is_set()
    assert window.video._image is None
    window.close()


def test_no_cameras_disables_start(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    window = make_window(FakeCamera(), devices=[])
    assert process_until(qapp, lambda: bool(shown))
    assert not window.start_button.isEnabled()
    window.close()


def test_camera_error_stops_session_and_shows_message(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    window = make_window(FakeCamera(opened=False))
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    assert process_until(qapp, lambda: bool(shown))
    assert "Cannot open camera" in shown[0]
    assert not window.is_running
    assert window.start_button.text() == "Start"
    window.close()


def test_format_overlay() -> None:
    import numpy as np

    stats = SessionStats(30.0, 29.5, 3, CaptureFormat(1280, 720, 30.0))
    result = ProcessedFrame(
        seq=1,
        t_capture_ns=0,
        t_done_ns=0,
        image=np.zeros((2, 2, 3), np.uint8),
        timings_ms={"detect": 8.25},
        status="Loading face detector…",
    )
    lines = format_overlay(stats, 29.9, 41.2, result)
    assert lines[0].startswith("Camera") and "1280x720" in lines[0]
    assert "dropped 3" in lines[1]
    assert "41.2 ms" in lines[3]
    assert "detect" in lines[4] and "8.2" in lines[4]
    assert lines[5] == "Faces    0"
    assert lines[6] == "Loading face detector…"


def test_denied_permission_shows_hint_and_skips_probe(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    window = make_window(FakeCamera(), access=CameraAccess.DENIED)
    assert process_until(qapp, lambda: bool(shown))
    assert "Privacy & Security" in shown[0]
    assert window.camera_combo.count() == 0
    assert not window.start_button.isEnabled()
    assert window.refresh_button.isEnabled()  # user can retry after granting access
    window.close()


def test_undetermined_permission_requests_then_probes(qapp: QApplication) -> None:
    requests: list[int] = []
    window = make_window(FakeCamera(), access=CameraAccess.NOT_DETERMINED, requests=requests)
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    assert requests == [1]
    assert window.camera_combo.count() == 1
    window.close()


def test_faces_reach_the_preview(qapp: QApplication) -> None:
    window = make_window(FakeCamera(fps=100))
    window.detector.wait(2.0)
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    assert process_until(qapp, lambda: len(window.video._faces) == 1)
    window.grab()  # forces a real paint incl. face drawing (offscreen)
    window.boxes_checkbox.setChecked(False)
    assert process_until(qapp, lambda: window.video._faces == ())
    window.stop_session()
    window.close()


def test_detector_error_is_not_fatal(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))

    def broken() -> Detector:
        raise ModelNotFoundError("Missing model file(s): det_10g.onnx")

    window = make_window(FakeCamera(fps=100), detector=LazyModel("det", broken))
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    assert process_until(qapp, lambda: bool(shown))
    assert "det_10g.onnx" in shown[0]
    assert window.is_running, "camera keeps running without detection"
    assert not window.boxes_checkbox.isChecked()
    assert not window.boxes_checkbox.isEnabled()
    assert window.config.show_face_boxes, "error must not overwrite the saved preference"
    window.stop_session()
    window.close()


def write_photo(tmp_path: Any) -> Any:
    import cv2
    import numpy as np

    path = tmp_path / "me.png"
    cv2.imwrite(str(path), np.full((300, 400, 3), 128, np.uint8))
    return path


def test_load_source_and_swap(qapp: QApplication, tmp_path: Any) -> None:
    window = make_window(FakeCamera(fps=100))
    window.boxes_checkbox.setChecked(False)
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    window.load_source(write_photo(tmp_path))
    assert process_until(qapp, lambda: window._source is not None)
    assert window.source_label.text() == "me.png"
    assert window.config.source_path.endswith("me.png")
    assert not window.source_thumb.pixmap().isNull()
    # Swapped frames contain the fake swapper's white square.
    assert process_until(
        qapp, lambda: window.video._frame is not None and window.video._frame.max() == 255
    )
    window.swap_checkbox.setChecked(False)
    assert process_until(
        qapp, lambda: window.video._frame is not None and window.video._frame.max() < 255
    )
    window.stop_session()
    window.close()


def test_source_without_face_shows_message(
    qapp: QApplication, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    class NoFaces:
        def detect(self, image: Any) -> list[Any]:
            return []

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    window = make_window(FakeCamera(), detector=LazyModel("det", NoFaces))
    window.load_source(write_photo(tmp_path))
    assert process_until(qapp, lambda: bool(shown))
    assert "No face found" in shown[0]
    assert window._source is None
    assert window.load_face_button.isEnabled()
    window.close()


def test_missing_swapper_disables_swap_only(
    qapp: QApplication, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))

    def broken() -> Any:
        raise ModelNotFoundError("Missing model file(s): inswapper_128.onnx")

    window = make_window(FakeCamera(fps=100), swapper=LazyModel("sw", broken))
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    window.load_source(write_photo(tmp_path))
    assert process_until(qapp, lambda: bool(shown))
    assert "inswapper_128.onnx" in shown[0]
    assert window.is_running
    assert not window.swap_checkbox.isEnabled()
    assert window.boxes_checkbox.isEnabled()
    assert window.config.swap_enabled
    window.stop_session()
    window.close()


def test_mode_change_while_running_restarts_session(qapp: QApplication) -> None:
    cam = FakeCamera(fps=100)
    window = make_window(cam)
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    first_session = window._session
    smooth = window.mode_combo.findData("smooth")
    window.mode_combo.setCurrentIndex(smooth)
    assert window.config.performance_mode == "smooth"
    assert window.is_running and window._session is not first_session
    assert process_until(qapp, lambda: window.video._image is not None)
    window.stop_session()
    window.close()


def test_mask_choice_is_saved_in_config(qapp: QApplication) -> None:
    window = make_window(FakeCamera())
    window.mask_combo.setCurrentIndex(window.mask_combo.findData("oval"))
    assert window.config.mask_shape == "oval"
    assert window._pipeline_settings().mask_shape == "oval"
    window.close()


def test_mouth_controls_update_config_and_settings(qapp: QApplication) -> None:
    window = make_window(FakeCamera())
    assert not window.mouth_checkbox.isChecked()
    assert not window.mouth_size_slider.isEnabled()  # sliders follow the checkbox
    window.mouth_checkbox.setChecked(True)
    window.mouth_size_slider.setValue(180)
    window.mouth_blur_slider.setValue(30)
    assert window.mouth_size_slider.isEnabled() and window.mouth_size_value.text() == "180%"
    assert (window.config.mouth_mask, window.config.mouth_mask_size) == (True, 180)
    assert window.config.mouth_mask_blur == 30
    settings = window._pipeline_settings()
    assert settings.mouth_mask and settings.mouth_size == 1.8 and settings.mouth_feather == 0.3
    window.close()
