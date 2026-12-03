"""Main window: camera selection, Start/Stop, preview. Wiring only — no processing here."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Protocol

from PySide6.QtCore import QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from faceswap.config import AppConfig
from faceswap.core.cameras import CameraDevice, list_cameras
from faceswap.core.capture import CaptureFormat
from faceswap.core.detector import Detector, lazy_face_detector
from faceswap.core.errors import CAMERA_PERMISSION_HINT, CameraError, FaceSwapError
from faceswap.core.models import LazyModel, resolve_models_dir
from faceswap.core.permissions import (
    CameraAccess,
    camera_access,
    request_camera_access_on_main_thread,
)
from faceswap.core.pipeline import PipelineSettings, ProcessedFrame, pipeline_settings
from faceswap.core.session import LiveSession, SessionStats
from faceswap.ui.bridge import CoreBridge
from faceswap.ui.overlay import format_overlay
from faceswap.ui.video_widget import VideoWidget
from faceswap.utils.fps import FpsMeter

logger = logging.getLogger(__name__)


class Session(Protocol):
    """What the window needs from a session (LiveSession, or a fake in tests)."""

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def update_settings(self, settings: PipelineSettings) -> None: ...
    def latest_result(self) -> ProcessedFrame | None: ...
    def stats(self) -> SessionStats: ...


class SessionFactory(Protocol):
    def __call__(
        self,
        camera_index: int,
        *,
        width: int,
        height: int,
        on_result: Callable[[ProcessedFrame], None],
        on_error: Callable[[FaceSwapError], None],
        on_started: Callable[[CaptureFormat], None],
        detector: LazyModel[Detector] | None,
        settings: PipelineSettings,
    ) -> Session: ...


class MainWindow(QMainWindow):
    def __init__(
        self,
        config: AppConfig,
        *,
        probe: Callable[[], list[CameraDevice]] = list_cameras,
        session_factory: SessionFactory = LiveSession,
        access_check: Callable[[], CameraAccess] = camera_access,
        access_request: Callable[[], CameraAccess] = request_camera_access_on_main_thread,
        detector: LazyModel[Detector] | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("FaceSwap Live")
        self.config = config
        self._probe = probe
        self._session_factory = session_factory
        self._access_check = access_check
        self._access_request = access_request
        self._session: Session | None = None
        self._session_id = 0
        self._display_fps = FpsMeter()
        # Shared across sessions; loads in the background (CoreML init takes seconds).
        self.detector = detector or lazy_face_detector(
            resolve_models_dir(config.models_dir),
            det_size=config.det_size,
            det_thresh=config.det_thresh,
        )
        self.detector.request()  # always: the swap (M3) needs it too; ready by the time of Start
        self._detector_failed = False

        self.bridge = CoreBridge(self)
        self.bridge.result_ready.connect(self._on_result_ready)
        self.bridge.session_started.connect(self._on_session_started)
        self.bridge.session_error.connect(self._on_session_error)
        self.bridge.cameras_found.connect(self._on_cameras_found)

        self.video = VideoWidget()
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(280)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_selected)
        self.refresh_button = QToolButton()
        self.refresh_button.setText("⟳")
        self.refresh_button.setToolTip("Search for cameras again")
        self.refresh_button.clicked.connect(self.refresh_cameras)
        self.start_button = QPushButton("Start")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self.toggle_session)
        self.overlay_checkbox = QCheckBox("Overlay")
        self.overlay_checkbox.setChecked(config.show_overlay)
        self.overlay_checkbox.toggled.connect(self._on_overlay_toggled)
        self.boxes_checkbox = QCheckBox("Show faces")
        self.boxes_checkbox.setToolTip(
            "Debug view: run face detection and draw boxes + landmarks on the preview only"
        )
        self.boxes_checkbox.setChecked(config.show_face_boxes)
        self.boxes_checkbox.toggled.connect(self._on_boxes_toggled)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Camera:"))
        controls.addWidget(self.camera_combo)
        controls.addWidget(self.refresh_button)
        controls.addWidget(self.start_button)
        controls.addStretch(1)
        controls.addWidget(self.boxes_checkbox)
        controls.addWidget(self.overlay_checkbox)

        root = QVBoxLayout()
        root.addLayout(controls)
        root.addWidget(self.video, stretch=1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        # After the window is shown: a permission prompt may block the main thread.
        QTimer.singleShot(0, self.refresh_cameras)

    # ------------------------------------------------------------------ cameras

    @property
    def is_running(self) -> bool:
        return self._session is not None

    def _ensure_camera_access(self) -> bool:
        status = self._access_check()
        if status is CameraAccess.NOT_DETERMINED:
            # OpenCV can only show the macOS prompt from the main thread (blocks until answered).
            self.statusBar().showMessage("Waiting for camera permission…")
            status = self._access_request()
        if status.blocked:
            self.statusBar().showMessage("Camera access denied")
            QMessageBox.warning(
                self,
                "No camera access",
                f"macOS denied camera access ({status.name}).\n\n{CAMERA_PERMISSION_HINT}\n\n"
                "Then press ⟳ or restart FaceSwap Live.",
            )
            return False
        return True

    def refresh_cameras(self) -> None:
        if self.is_running:
            return
        self._set_controls_enabled(False)
        if not self._ensure_camera_access():
            self.refresh_button.setEnabled(True)
            return
        self.camera_combo.clear()
        self.statusBar().showMessage("Searching for cameras…")
        probe = self._probe
        threading.Thread(
            target=lambda: self.bridge.cameras_found.emit(probe()),
            name="camera-probe",
            daemon=True,
        ).start()

    def _on_cameras_found(self, devices: list[CameraDevice]) -> None:
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for device in devices:
            self.camera_combo.addItem(device.label, device.index)
        selected = self.camera_combo.findData(self.config.camera_index)
        self.camera_combo.setCurrentIndex(max(selected, 0))
        self.camera_combo.blockSignals(False)
        self._set_controls_enabled(True)
        if devices:
            self.statusBar().showMessage(f"Found {len(devices)} camera(s)", 5000)
        else:
            self.start_button.setEnabled(False)
            self.statusBar().showMessage("No cameras found")
            QMessageBox.warning(self, "No camera", f"No cameras found.\n\n{CAMERA_PERMISSION_HINT}")

    def _on_camera_selected(self, combo_index: int) -> None:
        data = self.camera_combo.itemData(combo_index)
        if isinstance(data, int):
            self.config.camera_index = data

    # ------------------------------------------------------------------ session

    def toggle_session(self) -> None:
        if self.is_running:
            self.stop_session()
        else:
            self.start_session()

    def start_session(self) -> None:
        if self.is_running or self.camera_combo.count() == 0:
            return
        self._session_id += 1
        sid = self._session_id
        bridge = self.bridge
        self._session = self._session_factory(
            self.config.camera_index,
            width=self.config.capture_width,
            height=self.config.capture_height,
            on_result=bridge.notify_result,
            on_error=lambda exc: bridge.session_error.emit(
                sid, str(exc), isinstance(exc, CameraError)
            ),
            on_started=lambda fmt: bridge.session_started.emit(
                sid, f"{fmt.width}x{fmt.height} @ {fmt.fps:.0f} fps"
            ),
            detector=self.detector,
            settings=self._pipeline_settings(),
        )
        self._display_fps.reset()
        self._session.start()
        self.start_button.setText("Stop")
        self.camera_combo.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.video.clear("Opening camera…")
        self.statusBar().showMessage(f"Opening camera {self.config.camera_index}…")

    def stop_session(self) -> None:
        if self._session is None:
            return
        session, self._session = self._session, None
        session.stop()
        self.start_button.setText("Start")
        self._set_controls_enabled(True)
        self.video.clear()
        self.statusBar().showMessage("Stopped", 3000)

    def _on_session_started(self, sid: int, description: str) -> None:
        if sid == self._session_id and self.is_running:
            self.statusBar().showMessage(f"Camera {self.config.camera_index}: {description}")

    def _on_session_error(self, sid: int, message: str, is_camera_error: bool) -> None:
        if sid != self._session_id:
            return  # late error from an already stopped session
        if is_camera_error:
            self.stop_session()
            self.statusBar().showMessage("Camera error")
            QMessageBox.warning(self, "Camera error", message)
            return
        # Model problems are not fatal: keep the camera running, turn the feature off for this
        # run only — the saved preference stays, so the next launch tries again.
        self._detector_failed = True
        self.boxes_checkbox.blockSignals(True)
        self.boxes_checkbox.setChecked(False)
        self.boxes_checkbox.blockSignals(False)
        self.boxes_checkbox.setEnabled(False)
        self.boxes_checkbox.setToolTip(f"Face detection unavailable: {message}")
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())
        self.statusBar().showMessage("Face detection unavailable")
        QMessageBox.warning(self, "Face detection unavailable", message)

    def _on_result_ready(self) -> None:
        self.bridge.ack_result()
        if self._session is None:
            return
        result = self._session.latest_result()
        if result is None:
            return
        self._display_fps.tick()
        self.video.set_faces(result.faces if self.boxes_checkbox.isChecked() else ())
        if self.overlay_checkbox.isChecked():
            latency_ms = (time.perf_counter_ns() - result.t_capture_ns) / 1e6
            self.video.set_overlay(
                format_overlay(self._session.stats(), self._display_fps.fps, latency_ms, result)
            )
        else:
            self.video.set_overlay([])
        self.video.set_frame(result.image)  # triggers the repaint

    # ------------------------------------------------------------------ misc

    def _on_overlay_toggled(self, checked: bool) -> None:
        self.config.show_overlay = checked
        if not checked:
            self.video.set_overlay([])
            self.video.update()

    def _pipeline_settings(self) -> PipelineSettings:
        return pipeline_settings(self.config, detector_available=not self._detector_failed)

    def _on_boxes_toggled(self, checked: bool) -> None:
        self.config.show_face_boxes = checked
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.camera_combo.setEnabled(enabled)
        self.refresh_button.setEnabled(enabled)
        self.start_button.setEnabled(enabled and self.camera_combo.count() > 0)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.stop_session()
        super().closeEvent(event)
