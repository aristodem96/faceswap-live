"""Headless UI tests (Qt offscreen platform) with a fake camera — no hardware needed."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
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


@pytest.fixture(autouse=True)
def no_modal_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real modal QMessageBox would block a headless run forever; tests that check messages
    patch `warning` themselves (later patches win)."""
    from PySide6.QtWidgets import QMessageBox

    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: QMessageBox.StandardButton.Ok)


def process_until(app: QApplication, predicate: Callable[[], bool], timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def fake_helpers(blackhole: bool = True, obs: bool = True, **kw: Any) -> Any:
    """Helper apps (BlackHole, OBS) as installed, never touching the real system."""
    from faceswap.core.helper_apps import HelperApps

    return HelperApps(
        blackhole_installed=kw.pop("blackhole_installed", lambda: blackhole),
        obs_installed=kw.pop("obs_installed", lambda: obs),
        installer=kw.pop("installer", lambda *a, **k: None),
        refresh_audio=kw.pop("refresh_audio", lambda: True),
        open_obs=kw.pop("open_obs", lambda: None),
    )


class FakeEffect:
    latency = 24_000  # 0.5 s at 48 kHz

    def __init__(self, voice_id: str, semitones: float, similarity: float) -> None:
        self.voice_id, self.semitones, self.similarity = voice_id, semitones, similarity
        self.closed = False

    def process(self, block: Any) -> Any:
        return block

    def close(self) -> None:
        self.closed = True


class FakeAiVoices:
    """core.ai_voice.AiVoices without models: voices are VoiceInfo rows, effects are fakes."""

    def __init__(
        self, voices: Any = (), missing: Any = (), models_dir: Path = Path("/nonexistent")
    ) -> None:
        self.models_dir = models_dir
        self._voices = list(voices)
        self.missing = list(missing)
        self.created: list[FakeEffect] = []
        self.added: list[Any] = []
        self.fail = ""
        self.gate: threading.Event | None = None  # set: create_effect waits for it

    def missing_base(self) -> list[Any]:
        return list(self.missing)

    def voices(self) -> list[Any]:
        return list(self._voices)

    def tsukuyomi_installed(self) -> bool:
        return any(v.id == "tsukuyomi-chan" for v in self._voices)

    def create_effect(
        self, voice_id: str, semitones: float, similarity: float, progress: Any = None
    ) -> FakeEffect:
        from faceswap.core.ai_voice import LoadProgress

        if progress is not None:
            progress(LoadProgress(0.0, 0.75, "Preparing the AI voice", 0.2))
        if self.gate is not None:
            self.gate.wait(10)
        if self.fail:
            raise RuntimeError(self.fail)
        self.created.append(FakeEffect(voice_id, semitones, similarity))
        return self.created[-1]

    def add_voice(self, model: Path, name: str, **kw: Any) -> Any:
        from faceswap.core.voice_library import VoiceInfo

        self.added.append((model, name, kw))
        info = VoiceInfo(id=name.lower(), name=name, sample_rate=40000)
        self._voices.append(info)
        return info


def make_window(
    cam: FakeCamera,
    devices: list[CameraDevice] | None = None,
    access: CameraAccess = CameraAccess.AUTHORIZED,
    access_after_request: CameraAccess = CameraAccess.AUTHORIZED,
    requests: list[int] | None = None,
    detector: LazyModel[Detector] | None = None,
    swapper: LazyModel[Any] | None = None,
    config: AppConfig | None = None,
    vcam_factory: Callable[[int, int], Any] | None = None,
    recorder_factory: Callable[..., Any] | None = None,
    voice_factory: Callable[[str], Any] | None = None,
    helpers: Any = None,
    mac: Any = None,
    ai_voices: Any = None,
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
        config or AppConfig(),
        probe=lambda: devices,
        session_factory=factory,
        access_check=lambda: access,
        access_request=request,
        detector=detector or LazyModel("det", FakeDetector),
        swapper=swapper or LazyModel("sw", FakeSwapper),
        embedder=LazyModel("emb", FakeEmbedder),
        **({"vcam_factory": vcam_factory} if vcam_factory is not None else {}),
        **({"recorder_factory": recorder_factory} if recorder_factory is not None else {}),
        **({"voice_factory": voice_factory} if voice_factory is not None else {}),
        helpers=helpers or fake_helpers(),
        mac=mac,
        ai_voices=ai_voices or FakeAiVoices(),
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


def write_photo(tmp_path: Any, name: str = "me.png") -> Any:
    import cv2
    import numpy as np

    path = tmp_path / name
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
    assert window.gallery_widget.count() == 1 and window.config.source_paths == [
        str(tmp_path / "me.png")
    ]
    # Swapped frames contain the fake swapper's white square.
    assert process_until(
        qapp, lambda: window.video._frame is not None and window.video._frame.max() == 255
    )
    window.swap_button.original_button.click()
    assert not window.config.swap_enabled and window.swap_button.original_button.isChecked()
    assert not window.swap_button.swapped_button.isChecked()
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
    assert not window.swap_button.isEnabled()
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


def load_faces(qapp: QApplication, window: MainWindow, paths: list[Any]) -> None:
    window.load_sources(paths)
    assert process_until(qapp, lambda: len(window.gallery) == len(paths))


def test_gallery_select_remove_and_hotkeys(qapp: QApplication, tmp_path: Any) -> None:
    window = make_window(FakeCamera())
    paths = [write_photo(tmp_path, f"{name}.png") for name in ("a", "b", "c")]
    load_faces(qapp, window, paths)
    # The fake embedder gives every photo the same face: "Combine" merges them (D59).
    assert window.source_label.text() == "c.png + 2 more of this person"
    window.combine_checkbox.setChecked(False)  # the rest checks the gallery itself
    # A user load selects each added face → the last one.
    assert window._source is not None and window._source.path == paths[2]
    assert window.gallery_widget.count() == 3 and window.source_label.text() == "c.png"
    assert window.config.source_paths == [str(p) for p in paths]

    window.gallery_widget.face_selected.emit(0)  # click
    assert window.config.source_path == str(paths[0])
    assert window._pipeline_settings().source is window.gallery.items[0]

    window.swap_button.setChecked(False)
    window._on_source_hotkey(1)  # key "2": select + swap on
    assert window._source is window.gallery.items[1] and window.swap_button.isChecked()
    window._on_source_hotkey(7)  # no 8th face: nothing changes
    assert window.gallery.selected_index == 1

    window._toggle_swap()  # key "0"
    assert not window.config.swap_enabled and window.swap_button.original_button.isChecked()
    window._toggle_swap()
    assert window.config.swap_enabled

    window.remove_source(1)  # selected b → c
    assert [s.path.name for s in window.gallery.items] == ["a.png", "c.png"]
    assert window.source_label.text() == "c.png" and window.config.source_path == str(paths[2])
    window._on_remove_clicked()
    window._on_remove_clicked()
    assert window._source is None and window.config.source_paths == []
    assert not window.remove_face_button.isEnabled()
    assert window.source_label.text() == "No face loaded"
    window.close()


def test_saved_gallery_is_restored_with_selection(qapp: QApplication, tmp_path: Any) -> None:
    paths = [write_photo(tmp_path, f"{name}.png") for name in ("a", "b", "c")]
    config = AppConfig(
        source_paths=[str(p) for p in paths] + [str(tmp_path / "deleted.png")],
        source_path=str(paths[1]),
    )
    window = make_window(FakeCamera(), config=config)
    assert process_until(qapp, lambda: len(window.gallery) == 3)
    assert window._source is not None and window._source.path == paths[1]
    assert window.config.source_paths == [str(p) for p in paths]  # missing file dropped
    window.close()


def test_old_config_with_single_source_is_migrated(qapp: QApplication, tmp_path: Any) -> None:
    path = write_photo(tmp_path)
    window = make_window(FakeCamera(), config=AppConfig(source_path=str(path)))
    assert process_until(qapp, lambda: window._source is not None)
    assert window.config.source_paths == [str(path)]
    window.close()


def test_swap_switch_segments(qapp: QApplication) -> None:
    from faceswap.ui.swap_switch import SwapSwitch

    switch = SwapSwitch(True)
    seen: list[bool] = []
    switch.toggled.connect(seen.append)
    switch.swapped_button.click()  # clicking the active half keeps it active, no signal
    assert switch.isChecked() and switch.swapped_button.isChecked() and seen == []
    switch.original_button.click()
    assert not switch.isChecked() and switch.original_button.isChecked()
    assert not switch.swapped_button.isChecked() and seen == [False]
    switch.toggle()
    assert switch.isChecked() and seen == [False, True]


def test_download_dialog_success_failure_and_cancel(
    qapp: QApplication, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    from faceswap.core.model_catalog import MANIFEST, DownloadCancelled, DownloadError
    from faceswap.ui.download_dialog import download_models

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    spec = MANIFEST["gpen_bfr_256"]

    def ok(specs: Any, models_dir: Any, progress: Any, cancel: Any) -> None:
        progress(spec, spec.size // 2, spec.size)
        (models_dir / spec.filename).write_bytes(b"x")

    assert download_models(None, [spec], tmp_path, installer=ok)
    assert (tmp_path / spec.filename).exists() and shown == []

    def broken(*_a: Any) -> None:
        raise DownloadError("network down")

    assert not download_models(None, [spec], tmp_path, installer=broken)
    assert shown == ["network down"]

    def cancelled(*_a: Any) -> None:
        raise DownloadCancelled("cancelled")

    assert not download_models(None, [spec], tmp_path, installer=cancelled)
    assert shown == ["network down"]  # cancelling is not an error


def test_enhancer_not_downloaded_asks_first(
    qapp: QApplication, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import faceswap.ui.main_window as mw

    asked: list[str] = []
    monkeypatch.setattr(mw, "confirm_download", lambda _p, specs, _r: asked.append(specs[0].name))
    window = make_window(FakeCamera(), config=AppConfig(models_dir=str(tmp_path)))
    index = window.enhance_combo.findData("gpen_bfr_256")
    assert "download" in window.enhance_combo.itemText(index)
    assert not window.enhance_slider.isEnabled()  # enhancer off

    window.enhance_combo.setCurrentIndex(index)  # declined (confirm returns None)
    assert asked == ["gpen_bfr_256"] and window.config.enhancer == "off"
    assert window.enhance_combo.currentData() == "off"
    assert window._pipeline_settings().enhancer is None

    downloads: list[str] = []

    def fake_download(_p: Any, specs: Any, models_dir: Any) -> bool:
        downloads.append(specs[0].name)
        (models_dir / specs[0].filename).write_bytes(b"not a real model")
        return True

    monkeypatch.setattr(mw, "confirm_download", lambda *_a: True)
    monkeypatch.setattr(mw, "download_models", fake_download)
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *a, **k: None)  # fake file fails
    window.enhance_combo.setCurrentIndex(index)
    assert downloads == ["gpen_bfr_256"] and window.config.enhancer == "gpen_bfr_256"
    assert window.enhance_combo.currentData() == "gpen_bfr_256"
    assert "download" not in window.enhance_combo.currentText()
    assert window.enhance_slider.isEnabled()
    lazy = window._pipeline_settings().enhancer
    assert lazy is not None
    # Let the (failing) background load finish here, not during a later test.
    assert lazy.wait(10) is None
    process_until(qapp, lambda: False, 0.05)
    window.close()
    window.enhance_slider.setValue(40)
    assert window._pipeline_settings().enhance_strength == 0.4
    window.close()


class FakeSink:
    def __init__(self, width: int, height: int, fail: bool = False) -> None:
        self.size = (width, height)
        self.fail = fail
        self.device = "Fake Virtual Camera"
        self.error: str | None = None
        self.frames_sent = 0
        self.frames: list[Any] = []
        self.started = self.stopped = False
        self.delay_s = 0.0

    def start(self) -> None:
        from faceswap.output.virtual_cam import VirtualCamError

        if self.fail:
            raise VirtualCamError("Virtual camera is not available. Install OBS")
        self.started = True

    def submit(self, frame: Any) -> None:
        self.frames.append(frame)

    def stop(self) -> None:
        self.stopped = True


def test_virtual_camera_gets_frames_while_running(qapp: QApplication) -> None:
    sinks: list[FakeSink] = []

    def factory(w: int, h: int) -> FakeSink:
        sinks.append(FakeSink(w, h))
        return sinks[-1]

    window = make_window(FakeCamera(fps=100), vcam_factory=factory)
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.vcam_checkbox.setChecked(True)  # not running yet: nothing opened
    assert sinks == [] and window.config.virtual_camera
    window.start_session()
    assert len(sinks) == 1 and sinks[0].started and sinks[0].size == (1280, 720)
    assert process_until(qapp, lambda: len(sinks[0].frames) > 2)
    assert process_until(qapp, lambda: any("VCam" in line for line in window.video._overlay))
    window.vcam_checkbox.setChecked(False)  # off while running
    assert sinks[0].stopped
    window.vcam_checkbox.setChecked(True)  # on again while running: a new sink
    assert len(sinks) == 2 and sinks[1].started
    window.stop_session()
    assert sinks[1].stopped
    window.close()


def test_virtual_camera_missing_obs_shows_message_and_unchecks(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    window = make_window(
        FakeCamera(fps=100),
        config=AppConfig(virtual_camera=True),
        vcam_factory=lambda w, h: FakeSink(w, h, fail=True),
    )
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    assert window.is_running  # the camera keeps working
    assert any("OBS" in text for text in shown)
    assert not window.vcam_checkbox.isChecked() and not window.config.virtual_camera
    window.stop_session()
    window.close()


class FakeRecorder:
    def __init__(self, path: Any, width: int, height: int, audio: bool, fail: bool = False) -> None:
        self.path, self.size, self.audio, self.fail = path, (width, height), audio, fail
        self.error: str | None = None
        self.dropped_frames = 0
        self.frames: list[int] = []
        self.started = self.stopped = False

    @property
    def elapsed_s(self) -> float:
        return 1.5

    def start(self) -> None:
        from faceswap.output.recorder import RecordingError

        if self.fail:
            raise RecordingError("No access to the microphone.")
        self.started = True

    def submit_frame(self, image: Any, t_capture_ns: int) -> None:
        self.frames.append(t_capture_ns)

    def stop(self) -> Any:
        from faceswap.output.recorder import RecordingStats

        self.stopped = True
        return RecordingStats(self.path, 1.5, len(self.frames), 0, 0)


def test_record_button_records_while_running(qapp: QApplication, tmp_path: Any) -> None:
    recorders: list[FakeRecorder] = []

    def factory(path: Any, w: int, h: int, audio: bool) -> FakeRecorder:
        recorders.append(FakeRecorder(path, w, h, audio))
        return recorders[-1]

    config = AppConfig(recordings_dir=str(tmp_path))
    window = make_window(FakeCamera(fps=100), config=config, recorder_factory=factory)
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    assert not window.record_button.isEnabled()  # camera not running
    window.start_session()
    assert window.record_button.isEnabled()
    assert process_until(qapp, lambda: window.video._image is not None)
    window.record_button.click()
    rec = recorders[0]
    assert rec.started and rec.audio and rec.path.parent == tmp_path
    assert rec.path.name.startswith("faceswap_") and rec.path.suffix == ".mp4"
    assert window.record_button.property("recording") and window.record_button.text() == "00:01"
    assert process_until(qapp, lambda: len(rec.frames) > 2)
    assert process_until(qapp, lambda: any("Rec" in line for line in window.video._overlay))
    window.stop_session()  # Stop also finishes the recording
    assert rec.stopped and window.record_button.text() == "Record"
    assert not window.record_button.property("recording")
    assert not window.record_button.isEnabled()
    assert "Saved" in window.statusBar().currentMessage()
    window.close()


def test_record_start_failure_shows_message(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    window = make_window(
        FakeCamera(fps=100), recorder_factory=lambda p, w, h, a: FakeRecorder(p, w, h, a, True)
    )
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    window.toggle_recording()
    assert shown and "microphone" in shown[0]
    assert window._recorder is None and window.record_button.text() == "Record"
    assert window.is_running  # the camera keeps working
    window.stop_session()
    window.close()


def test_recordings_button_opens_folder_in_finder(
    qapp: QApplication, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import faceswap.ui.main_window as mw

    opened: list[str] = []
    monkeypatch.setattr(
        mw.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile())
    )
    folder = tmp_path / "rec"
    window = make_window(FakeCamera(), config=AppConfig(recordings_dir=str(folder)))
    texts = [a.text() for a in window.recordings_menu.actions() if not a.isSeparator()]
    assert texts == [f"Saved to {folder}", "Show in Finder", "Change folder…"]
    window.recordings_menu.actions()[2].trigger()  # Show in Finder
    assert opened == [str(folder)] and folder.is_dir()  # created if missing
    # With recordings: Finder shows the newest one selected (old ones are easy to mix up).
    revealed: list[Path] = []
    monkeypatch.setattr(mw, "reveal_in_finder", revealed.append)
    old, new = (
        folder / "faceswap_2026-12-04_01-34-48.mp4",
        folder / "faceswap_2026-12-04_02-05-00.mp4",
    )
    for i, path in enumerate((new, old)):  # the older name is written last…
        path.write_bytes(b"x")
        os.utime(path, (1000 + i, 1000 + i))
    os.utime(new, (5000, 5000))  # …but the newest by time wins
    window.recordings_menu.actions()[2].trigger()
    assert revealed == [new] and len(opened) == 1
    window.close()


def test_recording_error_stops_and_reports(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    recorders: list[FakeRecorder] = []

    def factory(path: Any, w: int, h: int, audio: bool) -> FakeRecorder:
        recorders.append(FakeRecorder(path, w, h, audio))
        return recorders[-1]

    window = make_window(FakeCamera(fps=100), recorder_factory=factory)
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    window.toggle_recording()
    recorders[0].error = "No space left on device"
    assert process_until(qapp, lambda: window._recorder is None, 2.0)  # timer noticed it
    assert recorders[0].stopped and any("No space left" in text for text in shown)
    window.stop_session()
    window.close()


def test_help_and_record_hotkey(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    texts: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: texts.append(a[2]))
    recorders: list[FakeRecorder] = []

    def factory(path: Any, w: int, h: int, audio: bool) -> FakeRecorder:
        recorders.append(FakeRecorder(path, w, h, audio))
        return recorders[-1]

    window = make_window(FakeCamera(fps=100), recorder_factory=factory)
    window.help_button.click()
    assert texts and "R" in texts[0] and "0" in texts[0]
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window._record_hotkey()  # camera not running: nothing happens
    assert recorders == []
    window.start_session()
    window._record_hotkey()
    assert recorders and recorders[0].started
    window._record_hotkey()
    assert recorders[0].stopped
    window.stop_session()
    window.close()


def test_dark_theme_is_default_and_switchable(qapp: QApplication) -> None:
    from faceswap.ui.theme import is_dark

    config = AppConfig()
    assert config.theme == "dark"
    window = make_window(FakeCamera(), config=config)
    try:
        assert is_dark(config.theme)
        assert window.theme_actions["dark"].isChecked()
        assert "QMainWindow" in window.styleSheet()
        assert window.accent_line.dark

        window.theme_actions["light"].trigger()
        assert config.theme == "light"
        assert not is_dark(config.theme)
        assert window.theme_actions["light"].isChecked()
        assert not window.theme_actions["dark"].isChecked()
        assert not window.accent_line.dark
        assert "#2e7d4f" in window.styleSheet()  # green Start in the light theme

        window.theme_actions["dark"].trigger()
        assert config.theme == "dark" and is_dark(config.theme)
        assert window.accent_line.dark
    finally:
        window.close()
        window.deleteLater()


def test_unknown_theme_falls_back_to_dark(qapp: QApplication) -> None:
    from faceswap.ui.theme import is_dark

    window = make_window(FakeCamera(), config=AppConfig(theme="neon"))
    try:
        assert is_dark("neon")
        assert window.accent_line.dark
        assert window.theme_actions["dark"].isChecked()
    finally:
        window.close()
        window.deleteLater()


def test_requirement_hints_warn_on_a_base_chip(qapp: QApplication) -> None:
    from PySide6.QtCore import Qt

    from faceswap.core.system_info import TIER_BASE, MacInfo

    config = AppConfig(performance_mode="smooth")
    window = make_window(FakeCamera(), config=config, mac=MacInfo("Apple M4", 16, TIER_BASE))
    try:
        assert window.mode_hint.text().startswith("⚠")
        assert "may be slow" in window.mode_hint.toolTip()
        window.mode_combo.setCurrentIndex(window.mode_combo.findData("light"))
        assert window.mode_hint.text() == "M1+ · 8 GB · steady 15 fps"
        assert window.enhance_hint.text() == ""  # enhancer off
        from faceswap.ui.hint_delegate import HINT_ROLE, HINT_WARN_ROLE

        smooth = window.mode_combo.findData("smooth")
        assert window.mode_combo.itemData(smooth, HINT_ROLE).startswith("⚠")
        assert window.mode_combo.itemData(smooth, HINT_WARN_ROLE) is True
        gfpgan = window.enhance_combo.findData("gfpgan_1.4")
        assert "M Max+" in window.enhance_combo.itemData(gfpgan, HINT_ROLE)
        assert window.mode_combo.itemText(smooth) == "Smooth"  # closed combo: name only
        assert "Apple M4 · 16 GB" in window.mode_combo.itemData(
            window.mode_combo.findData("light"), Qt.ItemDataRole.ToolTipRole
        )
    finally:
        window.close()


def test_light_mode_caps_fps_without_restart(qapp: QApplication) -> None:
    window = make_window(FakeCamera(fps=100))
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    session = window._session
    window.mode_combo.setCurrentIndex(window.mode_combo.findData("light"))
    assert window._session is session  # same models: settings update only
    assert window._pipeline_settings().max_fps == 15.0
    window.stop_session()
    window.close()


def test_measured_speed_replaces_rough_hints(qapp: QApplication) -> None:
    from faceswap.core.system_info import TIER_PRO, MacInfo

    mac = MacInfo("Apple M3 Pro", 36, TIER_PRO)
    window = make_window(FakeCamera(), mac=mac)
    try:
        assert window.mode_hint.text() == "M1+ · 8 GB · ~11-17 fps"  # nothing measured yet
        window._self_measure = True  # the fake swapper stands in for the real one
        window.maybe_measure_speed()
        assert process_until(qapp, lambda: window.config.perf_gpu_swap_ms > 0)
        assert window.config.perf_chip == "Apple M3 Pro"
        assert window.config.perf_model == window.config.swap_model
        assert window.mode_hint.text().endswith("fps on this Mac")
        assert "Measured on this Mac" in window.mode_hint.toolTip()

        # Realistic numbers (inswapper FP16): GFPGAN is slow here, GPEN fine.
        window.config.swap_model = "inswapper_128_fp16"
        window._on_perf_measured("inswapper_128_fp16", 54.0, 120.0)
        from faceswap.ui.hint_delegate import HINT_ROLE, HINT_WARN_ROLE

        combo = window.enhance_combo
        gfpgan = combo.findData("gfpgan_1.4")
        assert combo.itemData(gfpgan, HINT_ROLE) == "⚠ ~5 fps on this Mac"
        assert combo.itemData(gfpgan, HINT_WARN_ROLE) is True
        assert combo.itemData(combo.findData("gpen_bfr_256"), HINT_ROLE) == "~13 fps on this Mac"
        assert combo.itemData(combo.findData("off"), HINT_ROLE) == "~17 fps on this Mac"

        # The config was copied to another Mac: back to rough hints until it measures itself.
        window.mac = MacInfo("Apple M4", 16, TIER_PRO - 1)
        window._update_requirement_hints()
        assert window.mode_hint.text() == "M1+ · 8 GB · ~11-17 fps"
    finally:
        window.close()


def test_starting_the_camera_cancels_the_measurement(qapp: QApplication) -> None:
    window = make_window(FakeCamera(fps=100))
    try:
        assert process_until(qapp, lambda: window.start_button.isEnabled())
        window.start_session()
        window._self_measure = True
        window.maybe_measure_speed()  # camera on: nothing is measured
        assert not window._measuring
        window.stop_session()
    finally:
        window.close()


def test_ai_mask_options_offer_download_when_missing(qapp: QApplication, tmp_path: Any) -> None:
    config = AppConfig(models_dir=str(tmp_path), occlusion_mask=True, mask_shape="parsing")
    window = make_window(FakeCamera(), config=config)
    parsing = window.mask_combo.findData("parsing")
    assert "download" in window.mask_combo.itemText(parsing)
    assert window.mask_combo.currentData() == "oval"  # the saved AI shape is not there yet
    assert not window.occlusion_checkbox.isChecked()
    window.occlusion_checkbox.setChecked(True)  # fakes: no download offered → stays off
    assert not window.occlusion_checkbox.isChecked() and window._occluder_model() is None
    window.close()


def test_ai_mask_and_color_options_update_settings(qapp: QApplication, tmp_path: Any) -> None:
    from faceswap.core.face_masks import OCCLUDER_FILE, PARSER_FILE

    (tmp_path / OCCLUDER_FILE).write_bytes(b"x")
    (tmp_path / PARSER_FILE).write_bytes(b"x")
    window = make_window(FakeCamera(), config=AppConfig(models_dir=str(tmp_path)))
    window.mask_combo.setCurrentIndex(window.mask_combo.findData("parsing"))
    window.occlusion_checkbox.setChecked(True)
    window.color_checkbox.setChecked(True)
    assert window.config.mask_shape == "parsing" and window.config.occlusion_mask
    assert window.config.color_match
    settings = window._pipeline_settings()
    assert settings.parser is not None and settings.occluder is not None and settings.color_match
    window.color_checkbox.setChecked(False)
    window.occlusion_checkbox.setChecked(False)
    settings = window._pipeline_settings()
    assert settings.occluder is None and not settings.color_match
    window.close()


def test_model_chooser_downloads_only_ticked_models(qapp: QApplication, tmp_path: Any) -> None:
    from faceswap.core.model_catalog import download_choices
    from faceswap.ui.download_dialog import ModelChooser

    dialog = ModelChooser(None, download_choices(tmp_path), tmp_path, "Pick models")
    names = [s.name for s in dialog.selected()]
    assert names == ["buffalo_l", "hyperswap_1a_256"]
    assert not dialog.boxes["buffalo_l"].isEnabled()  # required: can't be unticked
    assert dialog.download_button.isEnabled() and "691 MB" in dialog.download_button.text()

    dialog.boxes["hyperswap_1a_256"].setChecked(False)  # no swap model left
    assert not dialog.download_button.isEnabled() and dialog.problem.text()
    dialog.boxes["inswapper_128"].setChecked(True)
    assert dialog.download_button.isEnabled()

    dialog.tick_recommended()
    names = [s.name for s in dialog.selected()]
    assert {"hyperswap_1a_256", "xseg_1", "inswapper_128"} <= set(names)
    assert "gfpgan_1.4" not in names
    dialog.close()


def test_help_download_refreshes_menus(
    qapp: QApplication, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import faceswap.ui.main_window as mw
    from faceswap.core.model_catalog import MANIFEST

    window = make_window(FakeCamera(), config=AppConfig(models_dir=str(tmp_path)))
    parsing = window.mask_combo.findData("parsing")
    assert "download" in window.mask_combo.itemText(parsing)

    def fake_download(_p: Any, specs: Any, models_dir: Any) -> bool:
        for spec in specs:
            (models_dir / spec.filename).write_bytes(b"x")
        return True

    monkeypatch.setattr(mw, "choose_downloads", lambda *_a: [MANIFEST["bisenet_resnet_18"]])
    monkeypatch.setattr(mw, "download_models", fake_download)
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *a, **k: None)
    window.download_models_dialog()
    assert "download" not in window.mask_combo.itemText(window.mask_combo.findData("parsing"))
    monkeypatch.setattr(mw, "choose_downloads", lambda *_a: None)  # "Not now"
    window.download_models_dialog()
    window.close()


class FakeVoice:
    sample_rate = 48_000

    def __init__(self, output: str, fail: bool = False) -> None:
        self.output, self.fail = output, fail
        self.semitones = self.timbre = 0.0
        self.stereo_mode = ""
        self.level = 0.0
        self.running = False
        self.listeners: list[Any] = []
        self.muted = False
        self.effect: Any = None
        self.effects: list[Any] = []

    @property
    def latency_s(self) -> float:
        return self.effect.latency / self.sample_rate if self.effect is not None else 0.0

    def set_effect(self, effect: Any) -> None:
        if self.effect is not None and self.effect is not effect:
            self.effect.close()
        self.effect = effect
        self.effects.append(effect)

    @property
    def is_running(self) -> bool:
        return self.running

    def start(self) -> None:
        from faceswap.core.voice import VoiceError

        if self.fail:
            raise VoiceError("No virtual microphone found. Install BlackHole 2ch")
        self.running = True

    def stop(self) -> None:
        self.running = False
        self.set_effect(None)

    def add_listener(self, listener: Any) -> None:
        self.listeners.append(listener)

    def remove_listener(self, listener: Any) -> None:
        self.listeners.remove(listener)


def test_voice_changer_follows_checkbox_and_sliders(qapp: QApplication) -> None:
    voices: list[FakeVoice] = []

    def factory(output: str) -> FakeVoice:
        voices.append(FakeVoice(output))
        return voices[-1]

    config = AppConfig(voice_pitch=-4, voice_timbre=2)
    window = make_window(FakeCamera(fps=100), config=config, voice_factory=factory)
    assert window.pitch_value.text() == "-4" and window.timbre_value.text() == "+2"
    assert not window.pitch_slider.isEnabled() and not window.voice_target_combo.isEnabled()
    assert not window.voice_model_combo.isEnabled() and not window.lip_sync_checkbox.isEnabled()
    window.voice_checkbox.setChecked(True)  # works without the camera
    voice = voices[0]
    assert voice.running and (voice.semitones, voice.timbre) == (-4, 2)
    assert window.pitch_slider.isEnabled() and window.voice_target_combo.isEnabled()
    assert window.voice_model_combo.isEnabled()
    assert not window.lip_sync_checkbox.isEnabled()  # Pitch / Timbre: no delay to sync
    assert voice.stereo_mode == "mac_apps"
    window.voice_target_combo.setCurrentIndex(window.voice_target_combo.findData("same"))
    assert voice.stereo_mode == "same" and window.config.voice_stereo == "same"
    window.pitch_slider.setValue(5)
    window.timbre_slider.setValue(-3)
    assert (voice.semitones, voice.timbre) == (5, -3)
    assert (window.config.voice_pitch, window.config.voice_timbre) == (5, -3)
    voice.level = 0.1  # -20 dBFS
    window._update_voice_meter()
    assert window.voice_meter.value() == 67 and window._voice_meter_timer.isActive()
    window.voice_checkbox.setChecked(False)
    assert not voice.running
    assert window.voice_meter.value() == 0 and not window._voice_meter_timer.isActive()
    assert not window.timbre_slider.isEnabled() and not window.voice_test_button.isEnabled()
    window.voice_checkbox.setChecked(True)
    window.close()  # closing the window stops the voice
    assert not voices[1].running


def test_voice_changer_error_unticks_and_explains(qapp: QApplication, monkeypatch: Any) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    window = make_window(FakeCamera(fps=100), voice_factory=lambda o: FakeVoice(o, fail=True))
    window.voice_checkbox.setChecked(True)
    assert not window.voice_checkbox.isChecked() and window._voice is None
    assert shown and "BlackHole" in shown[0]
    window.close()


def test_recording_takes_the_changed_voice_while_it_runs(qapp: QApplication, tmp_path: Any) -> None:
    from faceswap.output.recorder import MicrophoneSource, VoiceSource

    recorders: list[FakeRecorder] = []

    def factory(path: Any, w: int, h: int, audio: Any) -> FakeRecorder:
        recorders.append(FakeRecorder(path, w, h, audio))
        return recorders[-1]

    config = AppConfig(recordings_dir=str(tmp_path))
    window = make_window(
        FakeCamera(fps=100), config=config, recorder_factory=factory, voice_factory=FakeVoice
    )
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    window.toggle_recording()
    assert isinstance(recorders[0].audio, MicrophoneSource)
    window.toggle_recording()
    window.voice_checkbox.setChecked(True)
    window.toggle_recording()
    assert isinstance(recorders[1].audio, VoiceSource)
    window.stop_session()
    window.close()


def test_help_menu_explains_call_setup(qapp: QApplication) -> None:
    from faceswap.ui.call_setup import CALL_SETUP_TEXT

    window = make_window(FakeCamera(fps=100))
    help_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Help")
    assert any("Calls" in a.text() for a in help_menu.actions())
    assert "OBS" in CALL_SETUP_TEXT and "BlackHole" in CALL_SETUP_TEXT
    window.close()


def test_voice_offers_blackhole_install_when_missing(qapp: QApplication, monkeypatch: Any) -> None:
    from faceswap.ui import main_window

    state = {"installed": False}
    installs: list[list[str]] = []
    asked: list[str] = []

    def installer(specs: Any, _dir: Any, progress: Any, cancel: Any) -> None:
        installs.append([s.name for s in specs])
        state["installed"] = True

    def confirm(parent: Any, specs: Any, reason: str, **kw: Any) -> bool:
        asked.append(specs[0].name)
        return answer[0]

    monkeypatch.setattr(main_window, "confirm_download", confirm)
    monkeypatch.setattr(
        main_window,
        "download_models",
        lambda p, specs, d, inst, **kw: inst(specs, d, None, None) or True,
    )
    helpers = fake_helpers(blackhole_installed=lambda: state["installed"], installer=installer)
    window = make_window(FakeCamera(fps=100), voice_factory=FakeVoice, helpers=helpers)

    answer = [False]  # "Not now": nothing installed, the box unticks
    window.voice_checkbox.setChecked(True)
    assert asked == ["blackhole_2ch"] and not installs and not window.voice_checkbox.isChecked()

    answer = [True]
    window.voice_checkbox.setChecked(True)
    assert installs == [["blackhole_2ch"]]
    assert window.voice_checkbox.isChecked() and window._voice is not None
    window.close()


def test_vcam_offers_obs_install_then_explains_setup(qapp: QApplication, monkeypatch: Any) -> None:
    from PySide6.QtWidgets import QMessageBox

    from faceswap.ui import main_window

    infos: list[str] = []
    opened: list[int] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: infos.append(a[2]))
    monkeypatch.setattr(main_window, "confirm_download", lambda *a, **k: True)
    monkeypatch.setattr(main_window, "download_models", lambda *a, **k: True)
    helpers = fake_helpers(obs=False, open_obs=lambda: opened.append(1))
    window = make_window(FakeCamera(fps=100), helpers=helpers)
    window.vcam_checkbox.setChecked(True)
    assert opened == [1] and "Start Virtual Camera" in infos[0]
    assert not window.vcam_checkbox.isChecked() and not window.config.virtual_camera
    window.close()


def test_call_setup_dialog_shows_status_and_installs(qapp: QApplication) -> None:
    from faceswap.ui.call_setup import INSTALLED, MISSING, CallSetupDialog

    state = {"blackhole": False}

    def install() -> bool:
        state["blackhole"] = True
        return True

    dialog = CallSetupDialog(
        None,
        blackhole_installed=lambda: state["blackhole"],
        obs_installed=lambda: True,
        install_blackhole=install,
        install_obs=lambda: False,
    )
    assert [label.text() for label in dialog.status_labels] == [MISSING, INSTALLED]
    assert not dialog.install_buttons[0].isHidden() and dialog.install_buttons[1].isHidden()
    dialog.install_buttons[0].click()
    assert dialog.status_labels[0].text() == INSTALLED and dialog.install_buttons[0].isHidden()
    dialog.close()


# ---------------------------------------------------------------- AI voice (M15)


def ai_voice_rows(tmp_path: Path) -> list[Any]:
    from faceswap.core.voice_library import VoiceInfo

    with_index = VoiceInfo(id="bob", name="Bob", sample_rate=32000, credit="")
    folder = tmp_path / "voices" / "bob"
    folder.mkdir(parents=True)
    (folder / "voice.index").write_bytes(b"x")
    tsukuyomi = VoiceInfo(
        id="tsukuyomi-chan", name="Tsukuyomi-chan", sample_rate=40000, credit="© Rei Yumesaki"
    )
    return [with_index, tsukuyomi]


def test_ai_voice_effect_loads_unmutes_and_syncs_lips(qapp: QApplication, tmp_path: Path) -> None:
    voices: list[FakeVoice] = []
    sinks: list[FakeSink] = []
    ai = FakeAiVoices(ai_voice_rows(tmp_path), models_dir=tmp_path)
    config = AppConfig(models_dir=str(tmp_path), voice_pitch=7, virtual_camera=True)
    window = make_window(
        FakeCamera(fps=100),
        config=config,
        voice_factory=lambda o: voices.append(FakeVoice(o)) or voices[-1],
        vcam_factory=lambda w, h: sinks.append(FakeSink(w, h)) or sinks[-1],
        ai_voices=ai,
    )
    combo = window.voice_model_combo
    items = [combo.itemText(i) for i in range(combo.count())]
    assert items[:3] == ["Pitch / Timbre", "AI: Bob", "AI: Tsukuyomi-chan"]
    assert "Add voice…" in items and not any("free voice" in t for t in items)
    assert process_until(qapp, lambda: window.start_button.isEnabled())
    window.start_session()
    window.voice_checkbox.setChecked(True)
    voice = voices[0]
    assert voice.effect is None and not voice.muted and sinks[0].delay_s == 0.0

    ai.gate = threading.Event()  # hold the load to look at the progress
    combo.setCurrentIndex(combo.findData("bob"))
    combo.activated.emit(combo.currentIndex())
    assert window.config.voice_model == "bob"
    assert voice.muted  # silence while the AI voice loads: the real voice must not leak
    assert "Loading the AI voice" in window.voice_credit_label.text()  # visible in the row
    assert window.voice_load_bar.isVisibleTo(window)
    # The stage arrives from the loading thread; the bar moves by time within it.
    assert process_until(qapp, lambda: 30 < window.voice_load_bar.value() <= 75)
    assert "Preparing the AI voice" in window.voice_credit_label.text()
    ai.gate.set()
    assert process_until(qapp, lambda: voice.effect is not None)
    assert "AI voice ready" in window.voice_credit_label.text()
    assert not window.voice_load_bar.isVisibleTo(window)
    effect = voice.effect
    assert effect.voice_id == "bob" and effect.semitones == 7 and effect.similarity == 0.5
    assert not voice.muted and sinks[0].delay_s == pytest.approx(0.5)  # lips wait for the voice
    assert not window.timbre_slider.isEnabled() and window.similarity_slider.isEnabled()
    window.similarity_slider.setValue(80)
    window.pitch_slider.setValue(12)
    assert effect.similarity == 0.8 and effect.semitones == 12
    window.lip_sync_checkbox.setChecked(False)
    assert sinks[0].delay_s == 0.0
    window.lip_sync_checkbox.setChecked(True)

    combo.setCurrentIndex(combo.findData("tsukuyomi-chan"))  # no index: no Similarity
    combo.activated.emit(combo.currentIndex())
    assert process_until(qapp, lambda: voice.effect is not None and voice.effect is not effect)
    assert effect.closed and not window.similarity_slider.isEnabled()
    assert "Rei Yumesaki" in window.voice_credit_label.toolTip()  # the text says "ready" first

    combo.setCurrentIndex(0)  # back to Pitch / Timbre
    combo.activated.emit(0)
    assert voice.effect is None and sinks[0].delay_s == 0.0 and window.timbre_slider.isEnabled()
    window.close()


def test_ai_voice_superseded_load_is_closed(qapp: QApplication, tmp_path: Path) -> None:
    voices: list[FakeVoice] = []
    ai = FakeAiVoices(ai_voice_rows(tmp_path), models_dir=tmp_path)
    config = AppConfig(models_dir=str(tmp_path), voice_model="bob")
    window = make_window(
        FakeCamera(fps=100),
        config=config,
        voice_factory=lambda o: voices.append(FakeVoice(o)) or voices[-1],
        ai_voices=ai,
    )
    window.voice_checkbox.setChecked(True)
    window.voice_checkbox.setChecked(False)  # off before the voice arrives
    assert process_until(qapp, lambda: len(ai.created) == 1)
    assert process_until(qapp, lambda: ai.created[0].closed)
    window.close()


def test_ai_voice_failure_falls_back_to_pitch_timbre(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    voices: list[FakeVoice] = []
    ai = FakeAiVoices(ai_voice_rows(tmp_path), models_dir=tmp_path)
    ai.fail = "CoreML exploded"
    window = make_window(
        FakeCamera(fps=100),
        config=AppConfig(models_dir=str(tmp_path), voice_model="bob"),
        voice_factory=lambda o: voices.append(FakeVoice(o)) or voices[-1],
        ai_voices=ai,
    )
    window.voice_checkbox.setChecked(True)
    assert process_until(qapp, lambda: bool(shown))
    assert "CoreML exploded" in shown[0] and window.config.voice_model == ""
    assert not voices[0].muted and window.voice_model_combo.currentIndex() == 0
    window.close()


def test_picking_an_ai_voice_offers_the_base_models_first(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import faceswap.ui.main_window as mw

    asked: list[Any] = []
    monkeypatch.setattr(mw, "confirm_download", lambda _p, specs, *a, **k: asked.append(specs))
    ai = FakeAiVoices(ai_voice_rows(tmp_path), missing=["contentvec"], models_dir=tmp_path)
    window = make_window(FakeCamera(fps=100), config=AppConfig(models_dir=str(tmp_path)),
                         ai_voices=ai)  # fmt: skip
    combo = window.voice_model_combo
    combo.setCurrentIndex(combo.findData("bob"))
    combo.activated.emit(combo.currentIndex())
    assert asked == [["contentvec"]]  # declined: stays on Pitch / Timbre
    assert window.config.voice_model == "" and combo.currentIndex() == 0
    window.close()


def test_add_voice_needs_consent_and_selects_the_new_voice(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import faceswap.ui.main_window as mw
    from faceswap.ui.voice_dialog import CONSENT_TEXT, AddVoiceDialog, AddVoiceRequest

    model = tmp_path / "Narrator_v2.pth"
    model.write_bytes(b"x")
    (tmp_path / "added_IVF_Narrator.index").write_bytes(b"x")
    dialog = AddVoiceDialog()
    dialog.model_edit.setText(str(model))
    assert dialog.name_edit.text() == "Narrator v2"
    assert dialog.index_edit.text().endswith("added_IVF_Narrator.index")  # found next to it
    assert not dialog.ok_button.isEnabled()  # no consent yet
    dialog.consent_checkbox.setChecked(True)
    assert dialog.ok_button.isEnabled() and dialog.request().consent == CONSENT_TEXT

    request = AddVoiceRequest(model, None, "Narrator", "me", CONSENT_TEXT)
    monkeypatch.setattr(mw, "ask_add_voice", lambda *a, **k: request)
    ai = FakeAiVoices(models_dir=tmp_path)
    window = make_window(FakeCamera(fps=100), config=AppConfig(models_dir=str(tmp_path)),
                         ai_voices=ai)  # fmt: skip
    combo = window.voice_model_combo
    combo.activated.emit(combo.findData("__add_voice__"))
    assert process_until(qapp, lambda: window.config.voice_model == "narrator")
    assert ai.added[0][2]["consent"] == CONSENT_TEXT and ai.added[0][2]["credit"] == "me"
    assert combo.currentText() == "AI: Narrator"
    window.close()


def test_low_light_hint_shows_once_and_closing_it_is_forever(qapp: QApplication) -> None:
    from faceswap.core.camera_watch import SlowCameraWatch
    from faceswap.core.capture import CaptureFormat
    from faceswap.core.session import SessionStats

    class SlowSession:
        def stats(self) -> SessionStats:
            return SessionStats(15.0, 15.0, 0, CaptureFormat(1280, 720, 30.0))

    window = make_window(FakeCamera())
    window._session = SlowSession()  # type: ignore[assignment]
    window._camera_watch = SlowCameraWatch(hold_s=0.0)
    window._check_camera_speed()
    assert not window.light_hint.isHidden() and "15 fps" in window.light_hint_label.text()
    window._close_light_hint()
    assert window.light_hint.isHidden() and window.config.low_light_hint_closed
    window._camera_watch = SlowCameraWatch(hold_s=0.0)  # next session, still dark
    window._check_camera_speed()
    assert window.light_hint.isHidden()  # never again
    window._session = None
