"""Main window: camera, source gallery, swap model + mode, Start/Stop, preview. Wiring only."""

from __future__ import annotations

import html
import logging
import math
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QColor,
    QDesktopServices,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QSlider,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from faceswap.config import AppConfig
from faceswap.core.ai_voice import (
    TSUKUYOMI,
    AiVoices,
    LoadProgress,
    install_voice_files,
)
from faceswap.core.camera_watch import SlowCameraWatch
from faceswap.core.cameras import CameraDevice, list_cameras
from faceswap.core.capture import CaptureFormat
from faceswap.core.detector import Detector
from faceswap.core.enhancer import ENHANCERS, Enhancer, find_enhancer
from faceswap.core.errors import CAMERA_PERMISSION_HINT, CameraError, FaceSwapError
from faceswap.core.face_masks import Masker
from faceswap.core.helper_apps import BLACKHOLE, OBS, OBS_FIRST_RUN, HelperApps
from faceswap.core.landmarks import Landmarker
from faceswap.core.model_catalog import MANIFEST, human_size, missing_required
from faceswap.core.model_hub import PERFORMANCE_MODES, ModelHub, find_mode
from faceswap.core.models import LazyModel, resolve_models_dir
from faceswap.core.perf_probe import SLOW_FPS, SwapTimings, estimate_fps, time_generate
from faceswap.core.permissions import (
    CameraAccess,
    camera_access,
    request_camera_access_on_main_thread,
)
from faceswap.core.pipeline import PipelineSettings, ProcessedFrame, pipeline_settings
from faceswap.core.session import LiveSession, SessionStats
from faceswap.core.source_faces import Embedder, SourceFace, load_source_face
from faceswap.core.source_gallery import HOTKEY_SLOTS, SourceGallery
from faceswap.core.swap_models import find_swap_model, offered_swap_models, resolve_swap_model
from faceswap.core.swapper import Swapper
from faceswap.core.system_info import ANY_APPLE_SILICON, MacInfo, Requirement, mac_info
from faceswap.core.voice import (
    PITCH_RANGE,
    STEREO_MODES,
    TIMBRE_RANGE,
    VoiceChanger,
    VoiceEffect,
    VoiceError,
    VoiceListener,
    level_to_meter,
    preview_voice,
)
from faceswap.core.voice_library import VoiceInfo
from faceswap.output.recorder import (
    AudioSource,
    MicrophoneSource,
    Recorder,
    RecordingError,
    RecordingStats,
    VoiceSource,
    default_recordings_dir,
    latest_recording,
    new_recording_path,
)
from faceswap.output.virtual_cam import VirtualCamError, VirtualCamSink
from faceswap.ui.bridge import CoreBridge
from faceswap.ui.call_setup import CallSetupDialog
from faceswap.ui.download_dialog import choose_downloads, confirm_download, download_models
from faceswap.ui.hint_delegate import WARN_COLOR, HintComboBox, set_item_hint
from faceswap.ui.overlay import format_overlay
from faceswap.ui.source_gallery import SourceGalleryWidget
from faceswap.ui.swap_switch import SwapSwitch
from faceswap.ui.theme import (
    ELECTRIC_BLUE,
    THEMES,
    GlowLine,
    apply_theme,
    is_dark,
    swap_switch_style,
    window_style,
)
from faceswap.ui.video_widget import VideoWidget
from faceswap.ui.voice_dialog import ask_add_voice
from faceswap.utils.fps import FpsMeter
from faceswap.utils.paths import log_dir

logger = logging.getLogger(__name__)

MOUTH_SIZE_RANGE = (100, 250)  # % of the lip contour (core.mouth_mask.SIZE_RANGE)
MOUTH_BLUR_RANGE = (0, 50)  # % of the mouth width (core.mouth_mask.FEATHER_RANGE)
ENHANCE_STRENGTH_RANGE = (0, 100)  # % of the enhanced face blended in
SHARPEN_RANGE = (0, 100)  # % unsharp amount on the swapped face


HELP_TEXT = """Keyboard shortcuts (click the video first if a text field has focus):
  1-9      switch to face 1-9 of the gallery
  0        Original ↔ Swapped (your real face / the selected face)
  R        start / stop recording (while the camera runs)

Tips
  • Calls: Mode "Low latency" keeps lips in sync with your voice; Enhance "Off" gives
    the most FPS. Pick "OBS Virtual Camera" as the camera in the call app.
    WhatsApp: call from web.whatsapp.com in Chrome (the Mac app shows black).
  • Recordings: picture and sound stay in sync in the file in any mode, so "Smooth" and an
    enhancer are fine there.
  • Mask "Oval" is the safest; "Face outline" follows your jaw line.
  • "Keep my mouth" shows your real mouth: more natural speech and teeth.
  • Voice: tick "Change voice" and pick "BlackHole 2ch" as the microphone in the call app.
    Effect "Pitch / Timbre": instant; Pitch = higher/lower, Timbre = the voice's "size".
    Effect "AI: …": another voice (~0.5 s delay); "Sync lips" delays the virtual camera to
    match. Add your own RVC voice with "Add voice…" (only voices you may use).
    Help → Voice and Camera for Calls… explains the one-time setup (OBS, BlackHole).

Use only your own face or faces of people who agreed. The swap model is for non-commercial use."""


def record_icon(recording: bool, size: int = 14) -> QIcon:
    """Red dot (start recording) or white rounded square (stop), drawn once per state."""
    pixmap = QPixmap(size * 2, size * 2)  # 2x for Retina
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    if recording:
        painter.setBrush(QColor("white"))
        painter.drawRoundedRect(QRectF(6, 6, size * 2 - 12, size * 2 - 12), 3, 3)
    else:
        painter.setBrush(QColor("#e03131"))
        painter.drawEllipse(QRectF(2, 2, size * 2 - 4, size * 2 - 4))
    painter.end()
    pixmap.setDevicePixelRatio(2.0)
    return QIcon(pixmap)


MASK_CHOICES = (
    ("oval", "Oval", "Soft oval from brows to chin (default)"),
    ("outline", "Face outline", "Follows your jaw line: ears, hair and neck stay yours"),
    (
        "parsing",
        "Face shape (AI)",
        "AI face parsing (BiSeNet) finds your skin, brows, eyes, nose and lips pixel by pixel: "
        "hair over the forehead, ears, beard edge and neck stay yours. Runs on the Neural Engine "
        "next to the swap.",
    ),
)
AI_MASK_HINT = "AI · Neural Engine"
# MANIFEST keys of the AI mask models (core.face_masks), offered for download when missing.
PARSER_DOWNLOAD = "bisenet_resnet_18"
OCCLUDER_DOWNLOAD = "xseg_1"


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
        landmarker: LazyModel[Landmarker] | None,
        swapper: LazyModel[Swapper] | None,
        extra_swappers: Sequence[LazyModel[Swapper]],
        settings: PipelineSettings,
    ) -> Session: ...


class FrameSink(Protocol):
    """What the window needs from the virtual camera (VirtualCamSink, or a fake in tests)."""

    device: str
    error: str | None
    frames_sent: int
    delay_s: float  # lip sync: how long each frame is held back (M15)

    def start(self) -> None: ...
    def submit(self, frame: NDArray[np.uint8]) -> None: ...
    def stop(self) -> None: ...


ADD_VOICE = "__add_voice__"  # pseudo items of the Effect combo (M15)
AI_READY_SHOWN_S = 8.0  # how long "AI voice ready" stays in the voice row
LIGHT_HINT_SHOWN_S = 30  # the "add light" hint hides itself after this (unless closed earlier)
AI_LATE_SHOWN_S = 3.0  # "can't keep up" stays this long after the last gap in the AI voice
READY_COLOR = "#5cc878"
GET_FREE_VOICE = "__free_voice__"

VCAM_FPS = 30.0  # steady output rate for call apps; frames are repeated in between (D38)


def default_vcam_factory(width: int, height: int) -> FrameSink:
    return VirtualCamSink(width, height, VCAM_FPS)


class RecorderLike(Protocol):
    """What the window needs from a recorder (Recorder, or a fake in tests)."""

    path: Path
    error: str | None
    dropped_frames: int

    @property
    def elapsed_s(self) -> float: ...
    def start(self) -> None: ...
    def submit_frame(self, image: NDArray[np.uint8], t_capture_ns: int) -> None: ...
    def stop(self) -> RecordingStats: ...


def default_recorder_factory(
    path: Path, width: int, height: int, audio: AudioSource | None
) -> RecorderLike:
    return Recorder(path, width, height, audio=audio)


class VoiceLike(Protocol):
    """What the window needs from the voice changer (core.voice.VoiceChanger, or a fake)."""

    sample_rate: int
    semitones: float
    timbre: float
    stereo_mode: str
    level: float  # peak sent to the virtual mic (0..1), for the level meter
    muted: bool  # silence while the AI voice loads (the real voice must not leak, M15)

    @property
    def is_running(self) -> bool: ...
    @property
    def effect(self) -> VoiceEffect | None: ...
    @property
    def latency_s(self) -> float: ...
    def set_effect(self, effect: VoiceEffect | None) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def add_listener(self, listener: VoiceListener) -> None: ...
    def remove_listener(self, listener: VoiceListener) -> None: ...


def default_voice_factory(output_name: str) -> VoiceLike:
    return VoiceChanger(output_name)


def reveal_in_finder(path: Path) -> None:
    """Open the file's folder in Finder with the file selected."""
    subprocess.run(["/usr/bin/open", "-R", str(path)], check=False, capture_output=True)


def format_duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return (
        f"{minutes // 60}:{minutes % 60:02d}:{secs:02d}"
        if minutes >= 60
        else f"{minutes:02d}:{secs:02d}"
    )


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
        swapper: LazyModel[Swapper] | None = None,
        embedder: LazyModel[Embedder] | None = None,
        vcam_factory: Callable[[int, int], FrameSink] = default_vcam_factory,
        recorder_factory: Callable[
            [Path, int, int, AudioSource | None], RecorderLike
        ] = default_recorder_factory,
        voice_factory: Callable[[str], VoiceLike] = default_voice_factory,
        helpers: HelperApps | None = None,
        mac: MacInfo | None = None,
        ai_voices: AiVoices | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("FaceSwap Live")
        self.config = config
        apply_theme(config.theme)  # before any widget is built (D43)
        self.mac = mac or mac_info()  # for the hardware hints next to modes / models (D44)
        self._probe = probe
        self._session_factory = session_factory
        self._access_check = access_check
        self._access_request = access_request
        self._session: Session | None = None
        self._session_id = 0
        self._vcam_factory = vcam_factory
        self._vcam: FrameSink | None = None  # open only while a session runs and it is enabled
        self._recorder_factory = recorder_factory
        self._recorder: RecorderLike | None = None
        self._voice_factory = voice_factory
        self._voice: VoiceLike | None = None  # running only while "Change voice" is ticked
        self._helpers = helpers or HelperApps()  # BlackHole / OBS checks and installers (D51)
        self._last_result_status = ""
        self._record_timer = QTimer(self)
        self._record_timer.setInterval(500)
        self._record_timer.timeout.connect(self._update_record_button)
        self._display_fps = FpsMeter()
        # Models are shared across sessions and load in the background (CoreML init takes
        # seconds), so they are usually ready by the time the user presses Start.
        self.models = ModelHub(
            resolve_models_dir(config.models_dir),
            det_size=config.detector_input_size,
            det_thresh=config.det_thresh,
            detector=detector,
            swapper=swapper,
            embedder=embedder,
        )
        self.ai_voices = ai_voices or AiVoices(self.models.models_dir)  # M15
        self._ai_request = 0  # AI voice loads: only the newest one is applied
        self._ai_loading = False  # an AI voice is loading: calls and recordings get silence
        self._ai_loading_since = 0.0  # time.monotonic() when it started
        self._ai_stage: LoadProgress | None = None  # the current loading stage
        self._ai_stage_since = 0.0
        self._ai_ready_at = -AI_READY_SHOWN_S  # when it became ready ("ready" is shown a while)
        self._ai_late_shown = False  # the voice row shows "AI voice can't keep up"
        self._add_voice_progress: QProgressDialog | None = None
        # Real models only (tests inject fakes): offer to download missing model files.
        self._offer_downloads = detector is None and swapper is None and embedder is None
        # Real models only: tests with fake models never time anything (D45).
        self._self_measure = self._offer_downloads
        self._measuring = False
        self._measure_cancel = threading.Event()
        self._watched: set[int] = set()  # LazyModels with a failure callback attached
        self.gallery = SourceGallery()
        self._load_request = 0
        self._user_loads: set[int] = set()  # requests started by the user (select + report)
        self._load_failures: dict[int, list[str]] = {}
        self._startup_selection = config.source_path  # selected face before the last exit

        self.bridge = CoreBridge(self)
        self.bridge.result_ready.connect(self._on_result_ready)
        self.bridge.session_started.connect(self._on_session_started)
        self.bridge.session_error.connect(self._on_session_error)
        self.bridge.cameras_found.connect(self._on_cameras_found)
        self.bridge.source_loaded.connect(self._on_source_loaded)
        self.bridge.source_failed.connect(self._on_source_failed)
        self.bridge.sources_done.connect(self._on_sources_done)
        self.bridge.model_failed.connect(self._on_model_failed)
        self.bridge.perf_measured.connect(self._on_perf_measured)
        self.bridge.voice_test_done.connect(self._on_voice_test_done)
        self.bridge.voice_test_recording.connect(self._on_voice_test_recording)
        self.bridge.ai_voice_ready.connect(self._on_ai_voice_ready)
        self.bridge.ai_voice_progress.connect(self._on_ai_voice_progress)
        self.bridge.voice_added.connect(self._on_voice_added)
        self._model_errors_shown: set[str] = set()

        self.video = VideoWidget()
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(280)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_selected)
        self.refresh_button = QToolButton()
        self.refresh_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload)
        )
        self.refresh_button.setToolTip("Search for cameras again")
        self.refresh_button.clicked.connect(self.refresh_cameras)
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("start")
        self.start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self.toggle_session)
        self._show_running(False)
        self.vcam_checkbox = QCheckBox("Virtual camera")
        self.vcam_checkbox.setToolTip(
            "Send the picture to 'OBS Virtual Camera': pick that camera in Zoom, Meet, Discord… "
            "No overlay or face boxes are sent. Needs OBS Studio 30+ (virtual camera started once)."
        )
        self.vcam_checkbox.setChecked(config.virtual_camera)
        self.vcam_checkbox.toggled.connect(self._on_vcam_toggled)
        self.record_button = QPushButton("Record")
        self.record_button.setObjectName("record")
        self.record_button.setEnabled(False)  # only while the camera runs
        self.record_button.clicked.connect(self.toggle_recording)
        self.record_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._record_icons = (record_icon(False), record_icon(True))
        # Same look as Record; a click opens a small menu: current folder, Show in Finder, Change.
        self.record_folder_button = QPushButton("Recordings")
        self.record_folder_button.setObjectName("recordings")
        self.record_folder_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DirIcon)
        )
        self.record_folder_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.recordings_menu = QMenu(self.record_folder_button)
        self._folder_path_action = self.recordings_menu.addAction("")
        self._folder_path_action.setEnabled(False)  # shows where files go
        self.recordings_menu.addSeparator()
        self.recordings_menu.addAction("Show in Finder", self.open_recordings_dir)
        self._change_folder_action = self.recordings_menu.addAction(
            "Change folder…", self._choose_recordings_dir
        )
        self.record_folder_button.setMenu(self.recordings_menu)
        self._show_recording(False)
        self.overlay_checkbox = QCheckBox("Overlay")
        self.overlay_checkbox.setChecked(config.show_overlay)
        self.overlay_checkbox.toggled.connect(self._on_overlay_toggled)
        self.boxes_checkbox = QCheckBox("Show faces")
        self.boxes_checkbox.setToolTip(
            "Debug view: run face detection and draw boxes + landmarks on the preview only"
        )
        self.boxes_checkbox.setChecked(config.show_face_boxes)
        self.boxes_checkbox.toggled.connect(self._on_boxes_toggled)
        self.load_face_button = QPushButton("Add faces…")
        self.load_face_button.setToolTip("Add photos with faces to swap in (several at once)")
        self.load_face_button.clicked.connect(self.choose_source)
        self.remove_face_button = QPushButton("Remove")
        self.remove_face_button.setToolTip("Remove the selected face from the gallery (Delete)")
        self.remove_face_button.clicked.connect(self._on_remove_clicked)
        self.combine_checkbox = QCheckBox("Combine")
        self.combine_checkbox.setToolTip(
            "Several photos of the same person in the gallery are combined into one, more "
            "accurate face (better likeness than any single photo). Add 3-5 photos with "
            "different angles and light. Off: each photo on its own."
        )
        self.combine_checkbox.setChecked(config.combine_same_person)
        self.combine_checkbox.toggled.connect(self._on_combine_toggled)
        self.gallery_widget = SourceGalleryWidget()
        self.gallery_widget.face_selected.connect(self.select_source)
        self.gallery_widget.remove_requested.connect(self.remove_source)
        self.source_label = QLabel("No face loaded")
        self.swap_button = SwapSwitch(config.swap_enabled)  # checked = Swapped
        self.swap_button.toggled.connect(self._on_swap_toggled)
        for slot in range(HOTKEY_SLOTS):
            QShortcut(QKeySequence(str(slot + 1)), self, partial(self._on_source_hotkey, slot))
        QShortcut(QKeySequence("0"), self, self._toggle_swap)
        QShortcut(QKeySequence("R"), self, self._record_hotkey)
        self.help_button = QToolButton()
        self.help_button.setText("?")
        self.help_button.setToolTip("Keyboard shortcuts and tips")
        self.help_button.clicked.connect(self.show_help)
        self.accent_line = GlowLine()
        # "Add light" hint (D60): shown once when the camera itself is slow; ✕ = never again.
        self._camera_watch = SlowCameraWatch()
        self.light_hint = QFrame()
        self.light_hint.setObjectName("lightHint")
        self.light_hint.setStyleSheet(
            f"#lightHint {{ border: 1px solid {WARN_COLOR.name()}; border-radius: 6px; }}"
        )
        hint_row = QHBoxLayout(self.light_hint)
        hint_row.setContentsMargins(10, 4, 4, 4)
        self.light_hint_label = QLabel()
        self.light_hint_label.setWordWrap(True)
        hint_close = QToolButton()
        hint_close.setText("✕")
        hint_close.setAutoRaise(True)
        hint_close.setToolTip("Close; this hint won't be shown again")
        hint_close.clicked.connect(self._close_light_hint)
        hint_row.addWidget(self.light_hint_label, stretch=1)
        hint_row.addWidget(hint_close)
        self.light_hint.hide()
        self._build_appearance_menu()
        self._build_help_menu()
        self._restyle()
        QGuiApplication.styleHints().colorSchemeChanged.connect(self._restyle)
        self.model_combo = HintComboBox()
        self.model_combo.setToolTip("Face swap model (only models found in the models folder)")
        self._fill_model_combo()
        self.model_combo.currentIndexChanged.connect(self._on_model_selected)
        self.mode_combo = HintComboBox()
        for mode in PERFORMANCE_MODES:
            self.mode_combo.addItem(mode.label, mode.id)
            index = self.mode_combo.count() - 1
            self.mode_combo.setItemData(
                index,
                f"{mode.description}\n\n{mode.requirement.tooltip(self.mac)}",
                Qt.ItemDataRole.ToolTipRole,
            )
            self._hint_item(self.mode_combo, index, mode.requirement)
        self.mode_combo.setCurrentIndex(
            max(self.mode_combo.findData(find_mode(config.performance_mode).id), 0)
        )
        self.mode_combo.currentIndexChanged.connect(self._on_mode_selected)
        self.mask_combo = HintComboBox()
        self.mask_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.mask_combo.setMinimumContentsLength(14)
        self._fill_mask_combo()
        config.mask_shape = self.mask_combo.currentData()  # a removed shape → the shown default
        self.mask_combo.currentIndexChanged.connect(self._on_mask_selected)
        self.occlusion_checkbox = QCheckBox("Hands in front")
        self.occlusion_checkbox.setToolTip(
            "AI occlusion mask (XSeg): hands, a cup or a microphone in front of your face stay "
            "visible instead of being covered by the swapped face. Runs on the Neural Engine "
            "next to the swap; costs some FPS."
        )
        self.occlusion_checkbox.setChecked(config.occlusion_mask and self._has(OCCLUDER_DOWNLOAD))
        self.occlusion_checkbox.toggled.connect(self._on_occlusion_toggled)
        self.color_checkbox = QCheckBox("Match color")
        self.color_checkbox.setToolTip(
            "The swapped face takes the brightness, white balance and contrast of your face in "
            "the camera (no seam between face and neck). ~1 ms."
        )
        self.color_checkbox.setChecked(config.color_match)
        self.color_checkbox.toggled.connect(self._on_color_toggled)
        self.mouth_checkbox = QCheckBox("Keep my mouth")
        self.mouth_checkbox.setToolTip(
            "Show your real mouth (lips, teeth, tongue) over the swapped face: "
            "more natural while talking"
        )
        self.mouth_checkbox.setChecked(config.mouth_mask)
        self.mouth_checkbox.toggled.connect(self._on_mouth_toggled)
        self.eyes_checkbox = QCheckBox("Keep my eyes")
        self.eyes_checkbox.setToolTip(
            "Show your real eyes (with lids and lashes) over the swapped face: your own gaze and "
            "blinks. Free. Looks best when the eye shape of the face photo is close to yours."
        )
        self.eyes_checkbox.setChecked(config.eyes_mask)
        self.eyes_checkbox.toggled.connect(self._on_eyes_toggled)
        self.sharpen_slider, self.sharpen_value = self._make_slider(
            SHARPEN_RANGE,
            config.sharpen,
            "Sharpens the swapped face (eyes, lashes, teeth, skin). The swap models give a "
            "slightly soft face; ~0.2 ms, no FPS cost. Too high looks crisp / noisy.",
        )
        self.sharpen_slider.valueChanged.connect(self._on_sharpen_changed)
        self.mouth_size_slider, self.mouth_size_value = self._make_slider(
            MOUTH_SIZE_RANGE, config.mouth_mask_size, "Mouth area, % of the lips (100 = lips only)"
        )
        self.mouth_size_slider.valueChanged.connect(self._on_mouth_size_changed)
        self.mouth_blur_slider, self.mouth_blur_value = self._make_slider(
            MOUTH_BLUR_RANGE, config.mouth_mask_blur, "Soft edge, % of the mouth width"
        )
        self.mouth_blur_slider.valueChanged.connect(self._on_mouth_blur_changed)
        self._update_mouth_controls()
        self.mode_hint = QLabel()
        self.enhance_hint = QLabel()
        self.enhance_combo = HintComboBox()
        # Fit "GPEN 256" etc., not the longest "(download 340 MB)" item.
        self.enhance_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.enhance_combo.setMinimumContentsLength(12)
        self.enhance_combo.setToolTip(
            "Face enhancer: re-renders the swapped face sharper (eyes, skin, teeth). "
            "Costs FPS: see 'enhance' in the overlay."
        )
        self._fill_enhance_combo()
        self.enhance_combo.currentIndexChanged.connect(self._on_enhancer_selected)
        self.enhance_slider, self.enhance_value = self._make_slider(
            ENHANCE_STRENGTH_RANGE,
            config.enhance_strength,
            "How much of the enhanced face is blended in (lower keeps more of the swap's "
            "likeness to the source face)",
        )
        self.enhance_slider.valueChanged.connect(self._on_enhance_strength_changed)
        self._update_enhance_controls()
        self._update_requirement_hints()
        self.voice_checkbox = QCheckBox("Change voice")
        self.voice_checkbox.setToolTip(
            "Send your changed voice to the virtual microphone 'BlackHole 2ch': pick it as the "
            "microphone in the call app. Works without the camera. Pitch / Timbre adds ~45 ms "
            "of delay, an AI voice ~0.5 s ('Sync lips' delays the video to match)."
        )
        self.voice_checkbox.toggled.connect(self._on_voice_toggled)
        self.voice_meter = QProgressBar()
        self.voice_meter.setRange(0, 100)
        self.voice_meter.setTextVisible(False)
        self.voice_meter.setFixedSize(90, 10)
        self.voice_meter.setToolTip(
            "Level of the voice sent to BlackHole 2ch. Moves while you speak = the call app "
            "gets your changed voice when its microphone is BlackHole 2ch."
        )
        # AI voice loading progress (M15): shown instead of nothing while the voice loads.
        self.voice_load_bar = QProgressBar()
        self.voice_load_bar.setRange(0, 100)
        self.voice_load_bar.setFormat("%p%")
        self.voice_load_bar.setFixedWidth(120)
        self.voice_load_bar.setToolTip("Loading the AI voice: calls and recordings get silence")
        self.voice_load_bar.hide()
        self._voice_meter_timer = QTimer(self)
        self._voice_meter_timer.setInterval(66)  # ~15 updates/s
        self._voice_meter_timer.timeout.connect(self._update_voice_meter)
        self.pitch_slider, self.pitch_value = self._make_slider(
            PITCH_RANGE, config.voice_pitch, "Pitch in semitones: higher or lower voice"
        )
        self.pitch_slider.valueChanged.connect(self._on_voice_pitch_changed)
        self.timbre_slider, self.timbre_value = self._make_slider(
            TIMBRE_RANGE,
            config.voice_timbre,
            "Timbre in semitones: the voice's 'size' (formants). Up = smaller/brighter, "
            "down = bigger/darker. Moving pitch and timbre together sounds like another person.",
        )
        self.timbre_slider.valueChanged.connect(self._on_voice_timbre_changed)
        self.voice_credit_label = QLabel()
        self.voice_credit_label.setWordWrap(False)
        self.voice_credit_label.setOpenExternalLinks(True)
        self.voice_model_combo = QComboBox()
        self.voice_model_combo.setMinimumWidth(220)
        self.voice_model_combo.setToolTip(
            "Pitch / Timbre: your voice made higher/lower, instant.\n"
            "AI: another person's or a character's voice (RVC), ~0.5 s delay.\n"
            "Add voice…: your own RVC v2 voice model (only voices you may use)."
        )
        self._fill_voice_models()
        self.voice_model_combo.activated.connect(self._on_voice_model_activated)
        self.similarity_slider, self.similarity_value = self._make_slider(
            (0, 100),
            config.voice_similarity,
            "How much the voice's index replaces your own accent and timbre. Higher = closer to "
            "the original voice; very high can slur words (only for voices with an .index).",
        )
        self.similarity_slider.valueChanged.connect(self._on_voice_similarity_changed)
        self.lip_sync_checkbox = QCheckBox("Sync lips")
        self.lip_sync_checkbox.setToolTip(
            "Hold the virtual camera's picture back by the voice's delay, so lips and voice match "
            "in the call (needed for the AI voice: ~0.5 s). The preview here stays live."
        )
        self.lip_sync_checkbox.setChecked(config.voice_lip_sync)
        self.lip_sync_checkbox.toggled.connect(self._on_lip_sync_toggled)
        self.voice_test_button = QPushButton("Test")
        self.voice_test_button.setToolTip(
            "Record a few seconds from the microphone, then play them changed on the speakers "
            "(exactly what the call hears)"
        )
        self.voice_test_button.clicked.connect(self.test_voice)
        self.voice_target_combo = QComboBox()
        for mode_id, label, tip in STEREO_MODES:
            self.voice_target_combo.addItem(label, mode_id)
            self.voice_target_combo.setItemData(
                self.voice_target_combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole
            )
        self.voice_target_combo.setToolTip(
            "Where you call from. Keep the default for Safari and FaceTime. Switch only if you "
            "call from Chrome, Zoom or Discord and the other side does not hear you."
        )
        self.voice_target_combo.setCurrentIndex(
            max(self.voice_target_combo.findData(config.voice_stereo), 0)
        )
        self.voice_target_combo.currentIndexChanged.connect(self._on_voice_target_changed)
        self._update_voice_labels()
        self._update_voice_controls()

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Camera:"))
        controls.addWidget(self.camera_combo)
        controls.addWidget(self.refresh_button)
        controls.addWidget(self.start_button)
        controls.addSpacing(12)
        controls.addWidget(self.vcam_checkbox)
        controls.addSpacing(12)
        controls.addWidget(self.record_button)
        controls.addWidget(self.record_folder_button)
        controls.addStretch(1)
        controls.addWidget(self.boxes_checkbox)
        controls.addWidget(self.overlay_checkbox)
        controls.addWidget(self.help_button)

        gallery_row = QHBoxLayout()
        gallery_buttons = QVBoxLayout()
        gallery_buttons.addWidget(self.load_face_button)
        gallery_buttons.addWidget(self.remove_face_button)
        gallery_buttons.addWidget(self.combine_checkbox)
        gallery_row.addLayout(gallery_buttons)
        gallery_row.addWidget(self.gallery_widget, stretch=1)
        gallery_row.addWidget(self.swap_button)

        source_row = QHBoxLayout()
        source_row.addWidget(self.source_label)
        source_row.addStretch(1)
        source_row.addWidget(QLabel("Model:"))
        source_row.addWidget(self.model_combo)
        source_row.addWidget(QLabel("Mode:"))
        source_row.addWidget(self.mode_combo)
        source_row.addWidget(self.mode_hint)
        source_row.addWidget(QLabel("Mask:"))
        source_row.addWidget(self.mask_combo)
        source_row.addWidget(self.occlusion_checkbox)
        source_row.addWidget(self.color_checkbox)

        mouth_row = QHBoxLayout()
        mouth_row.addWidget(QLabel("Enhance:"))
        mouth_row.addWidget(self.enhance_combo)
        mouth_row.addWidget(self.enhance_hint)
        mouth_row.addWidget(QLabel("Strength:"))
        mouth_row.addWidget(self.enhance_slider)
        mouth_row.addWidget(self.enhance_value)
        mouth_row.addWidget(QLabel("Sharpen:"))
        mouth_row.addWidget(self.sharpen_slider)
        mouth_row.addWidget(self.sharpen_value)
        mouth_row.addStretch(1)
        mouth_row.addWidget(self.eyes_checkbox)
        mouth_row.addWidget(self.mouth_checkbox)
        mouth_row.addWidget(QLabel("Size:"))
        mouth_row.addWidget(self.mouth_size_slider)
        mouth_row.addWidget(self.mouth_size_value)
        mouth_row.addWidget(QLabel("Edge:"))
        mouth_row.addWidget(self.mouth_blur_slider)
        mouth_row.addWidget(self.mouth_blur_value)

        voice_row = QHBoxLayout()
        voice_row.addWidget(QLabel("Voice:"))
        voice_row.addWidget(self.voice_checkbox)
        voice_row.addWidget(self.voice_meter)
        voice_row.addWidget(QLabel("Effect:"))
        voice_row.addWidget(self.voice_model_combo)
        voice_row.addWidget(self.voice_load_bar)
        voice_row.addWidget(self.voice_credit_label, stretch=1)
        voice_row.addWidget(self.lip_sync_checkbox)
        voice_row.addWidget(QLabel("Call in:"))
        voice_row.addWidget(self.voice_target_combo)

        voice_row2 = QHBoxLayout()
        voice_row2.addWidget(QLabel("Pitch:"))
        voice_row2.addWidget(self.pitch_slider)
        voice_row2.addWidget(self.pitch_value)
        voice_row2.addWidget(QLabel("Timbre:"))
        voice_row2.addWidget(self.timbre_slider)
        voice_row2.addWidget(self.timbre_value)
        voice_row2.addWidget(QLabel("Similarity:"))
        voice_row2.addWidget(self.similarity_slider)
        voice_row2.addWidget(self.similarity_value)
        voice_row2.addWidget(self.voice_test_button)
        voice_row2.addStretch(1)

        root = QVBoxLayout()
        root.addLayout(controls)
        root.addLayout(gallery_row)
        root.addLayout(source_row)
        root.addLayout(mouth_row)
        root.addLayout(voice_row)
        root.addLayout(voice_row2)
        root.addWidget(self.accent_line)
        root.addWidget(self.light_hint)
        root.addWidget(self.video, stretch=1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        # After the window is shown: a permission prompt may block the main thread.
        QTimer.singleShot(0, self.refresh_cameras)
        QTimer.singleShot(1500, self.maybe_measure_speed)  # after the window is up
        self._sources_changed(sync_config=False)
        if self._offer_downloads and missing_required(self.models.models_dir):
            QTimer.singleShot(0, self._offer_required_download)  # once the window is up
        else:
            self._start_models_and_sources()

    def _start_models_and_sources(self) -> None:
        self._preload_models()
        saved = [Path(p) for p in self.config.gallery_paths() if Path(p).is_file()]
        if saved:
            self.load_sources(saved, user=False)

    def _offer_required_download(self) -> None:
        """Required model files are missing: the user ticks what to download (file, source,
        size, license; needed ones pre-selected), then load. Declined or failed → start
        anyway; the usual errors explain."""
        if missing_required(self.models.models_dir):
            self._download_chosen(
                "FaceSwap Live needs a face detector and a face swap model. Tick the models to "
                "download (the extras can also be added later):"
            )
        self._start_models_and_sources()

    def download_models_dialog(self) -> None:
        """Help → Download Models…: tick any missing models."""
        if not self._download_chosen("Models not downloaded yet. Tick the ones you want:"):
            return
        self._preload_models()
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())

    def _download_chosen(self, reason: str) -> bool:
        """Chooser → download → refresh the menus. True when something was installed."""
        models_dir = self.models.models_dir
        specs = choose_downloads(self, models_dir, reason)
        if not specs or not download_models(self, specs, models_dir):
            return False
        self.models.reset()  # a model that failed for a missing file may load now
        for combo, fill in (
            (self.model_combo, self._fill_model_combo),
            (self.mask_combo, self._fill_mask_combo),
            (self.enhance_combo, self._fill_enhance_combo),
        ):
            combo.blockSignals(True)
            fill()
            combo.blockSignals(False)
        return True

    # ------------------------------------------------------------------ models

    @property
    def embedder(self) -> LazyModel[Embedder]:
        return self.models.embedder

    @property
    def detector(self) -> LazyModel[Detector]:
        return self.models.detector(self.config.performance_mode, self.config.enhancer)

    @property
    def swappers(self) -> list[LazyModel[Swapper]]:
        """[primary, *extra workers] for the selected model, performance mode and enhancer."""
        return self.models.swappers(
            self.config.swap_model, self.config.performance_mode, self.config.enhancer
        )

    @property
    def swapper(self) -> LazyModel[Swapper]:
        return self.swappers[0]

    def _preload_models(self) -> None:
        """Start loading the selected models in the background; report failures once."""
        bridge = self.bridge
        models: list[LazyModel[Any]] = [self.detector, *self.swappers, self.embedder]
        if (landmarker := self._landmarker_model()) is not None:
            models.append(landmarker)
        if (enhancer := self._enhancer_model()) is not None:
            models.append(enhancer)
        if (occluder := self._occluder_model()) is not None:
            models.append(occluder)
        if (face_parser := self._parser_model()) is not None:
            models.append(face_parser)
        for lazy in models:
            if id(lazy) not in self._watched:
                self._watched.add(id(lazy))
                lazy.add_done_callback(
                    lambda m: bridge.model_failed.emit(m.name, str(m.error)) if m.error else None
                )
            if lazy is not self.embedder:
                lazy.request()

    def _fill_model_combo(self) -> None:
        """Models in the models folder + downloadable ones (selecting those asks first)."""
        self.model_combo.clear()
        self.model_combo.setEnabled(True)
        if not self.models.available_models():
            self.model_combo.addItem("No swap model found", "")
            self.model_combo.setEnabled(False)
            return
        for info in offered_swap_models(self.models.models_dir):
            label = info.label
            if not info.is_available(self.models.models_dir):
                label += f"  (download {human_size(MANIFEST[info.download].size)})"
            self.model_combo.addItem(label, info.id)
            index = self.model_combo.count() - 1
            self.model_combo.setItemData(
                index,
                f"{info.description}\nLicense: {info.license}\n\n"
                f"{info.requirement.tooltip(self.mac)}",
                Qt.ItemDataRole.ToolTipRole,
            )
            self._hint_item(self.model_combo, index, info.requirement)
        # Show (and remember) the model that really runs: a missing choice falls back to an
        # available one (e.g. the default HyperSwap on a Mac that only has inswapper).
        self.config.swap_model = resolve_swap_model(
            self.config.swap_model, self.models.models_dir
        ).id
        self.model_combo.setCurrentIndex(max(self.model_combo.findData(self.config.swap_model), 0))

    # ------------------------------------------------------------------ enhancer

    def _landmarker_model(self) -> LazyModel[Landmarker] | None:
        return self.models.landmarker(self.config.performance_mode, self.config.enhancer)

    def _enhancer_model(self) -> LazyModel[Enhancer] | None:
        if self.config.enhancer == "off":
            return None
        return self.models.enhancer(self.config.enhancer, self.config.performance_mode)

    def _fill_enhance_combo(self) -> None:
        """Off + every known enhancer; not downloaded ones say so (selecting asks first)."""
        self.enhance_combo.clear()
        self.enhance_combo.addItem("Off", "off")
        for info in ENHANCERS:
            label = info.label
            if not info.is_available(self.models.models_dir):
                label += f"  (download {human_size(MANIFEST[info.id].size)})"
            self.enhance_combo.addItem(label, info.id)
            self.enhance_combo.setItemData(
                self.enhance_combo.count() - 1,
                f"{info.description}\nLicense: {info.license}\n\n"
                f"{info.requirement.tooltip(self.mac)}",
                Qt.ItemDataRole.ToolTipRole,
            )
            self._hint_item(self.enhance_combo, self.enhance_combo.count() - 1, info.requirement)
        current = self.config.enhancer if self._enhancer_model() is not None else "off"
        self.enhance_combo.setCurrentIndex(max(self.enhance_combo.findData(current), 0))

    def _on_enhancer_selected(self, combo_index: int) -> None:
        enhancer_id = self.enhance_combo.itemData(combo_index)
        if not isinstance(enhancer_id, str):
            return
        info = find_enhancer(enhancer_id)
        if info is not None and not info.is_available(self.models.models_dir):
            spec = MANIFEST[info.id]
            ok = confirm_download(
                self, [spec], f"{info.label} is not downloaded yet:"
            ) and download_models(self, [spec], self.models.models_dir)
            self.enhance_combo.blockSignals(True)
            if not ok:  # back to the previous choice
                self.enhance_combo.setCurrentIndex(
                    max(self.enhance_combo.findData(self.config.enhancer), 0)
                )
                self.enhance_combo.blockSignals(False)
                return
            self.config.enhancer = enhancer_id
            self._fill_enhance_combo()
            self.enhance_combo.blockSignals(False)
        placement_before = (self.detector, self.swappers)
        self.config.enhancer = enhancer_id
        self._update_enhance_controls()
        self._update_requirement_hints()
        if (self.detector, self.swappers) != placement_before:
            # GPEN took the Neural Engine: detector → GPU, no ANE swap worker (D35)
            self._on_models_changed()  # restarts a running session with the new models
            return
        self._preload_models()  # starts loading the enhancer now, not on the first frame
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())

    def _on_enhance_strength_changed(self, value: int) -> None:
        self.config.enhance_strength = value
        self._update_enhance_controls()
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())

    def _update_enhance_controls(self) -> None:
        self.enhance_slider.setEnabled(self.config.enhancer != "off")
        self.enhance_value.setText(f"{self.enhance_slider.value()}%")

    def _on_model_selected(self, combo_index: int) -> None:
        data = self.model_combo.itemData(combo_index)
        if isinstance(data, str) and data:
            info = find_swap_model(data)
            previous = self.config.swap_model
            if info is not None and info.download and not self._has(info.download, info.label):
                data = previous  # declined / failed: back to the previous model
            self.config.swap_model = data
            if info is not None and info.download:
                self.model_combo.blockSignals(True)  # the selection, without "(download …)"
                self._fill_model_combo()
                self.model_combo.blockSignals(False)
            if data == previous:
                return
            self._on_models_changed()
            self._update_requirement_hints()  # timings are per swap model
            self.maybe_measure_speed()

    def _on_mode_selected(self, combo_index: int) -> None:
        data = self.mode_combo.itemData(combo_index)
        if isinstance(data, str):
            placement_before = self._placement()
            self.config.performance_mode = data
            self._update_requirement_hints()
            if self._placement() != placement_before:
                self._on_models_changed()
            elif self._session is not None:  # e.g. Low latency ↔ Light: same models, fps cap
                self._session.update_settings(self._pipeline_settings())

    def _placement(self) -> tuple[str, tuple[str, ...]]:
        """Where the detector and the swap workers run; a change needs a session restart."""
        mode, enhancer = self.config.performance_mode, self.config.enhancer
        return self.models.detector_device(mode, enhancer), self.models.swap_units(mode, enhancer)

    def _on_mask_selected(self, combo_index: int) -> None:
        data = self.mask_combo.itemData(combo_index)
        if not isinstance(data, str):
            return
        if data == "parsing" and not self._has(PARSER_DOWNLOAD, "Face shape (AI)"):
            self.mask_combo.blockSignals(True)  # declined / failed: previous shape
            self._fill_mask_combo()
            self.mask_combo.blockSignals(False)
            return
        self.config.mask_shape = data
        self.mask_combo.blockSignals(True)  # drop a "(download …)" suffix
        self._fill_mask_combo()
        self.mask_combo.blockSignals(False)
        self._mask_settings_changed()

    def _fill_mask_combo(self) -> None:
        self.mask_combo.clear()
        for shape, label, tip in MASK_CHOICES:
            if shape == "parsing" and not self._has(PARSER_DOWNLOAD):
                label += f"  (download {human_size(MANIFEST[PARSER_DOWNLOAD].size)})"
            self.mask_combo.addItem(label, shape)
            index = self.mask_combo.count() - 1
            self.mask_combo.setItemData(index, tip, Qt.ItemDataRole.ToolTipRole)
            if shape == "parsing":
                set_item_hint(self.mask_combo, index, AI_MASK_HINT, False)
        shape = self.config.mask_shape
        if shape == "parsing" and not self._has(PARSER_DOWNLOAD):
            shape = MASK_CHOICES[0][0]
        self.mask_combo.setCurrentIndex(max(self.mask_combo.findData(shape), 0))

    def _on_occlusion_toggled(self, checked: bool) -> None:
        if checked and not self._has(OCCLUDER_DOWNLOAD, "Hands in front (occlusion mask)"):
            self.occlusion_checkbox.blockSignals(True)
            self.occlusion_checkbox.setChecked(False)
            self.occlusion_checkbox.blockSignals(False)
            return
        self.config.occlusion_mask = checked
        self._mask_settings_changed()

    def _on_sharpen_changed(self, value: int) -> None:
        self.config.sharpen = value
        self.sharpen_value.setText(f"{value}%")
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())

    def _on_color_toggled(self, checked: bool) -> None:
        self.config.color_match = checked
        self._mask_settings_changed()

    def _mask_settings_changed(self) -> None:
        self._update_requirement_hints()  # AI masks cost FPS
        self._preload_models()  # an AI mask starts loading now, not on the first frame
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())

    def _has(self, manifest_key: str, ask_as: str = "") -> bool:
        """Is this optional model downloaded? With `ask_as`, offer the download (file, source,
        size, license) and return whether it is there afterwards."""
        spec = MANIFEST[manifest_key]
        models_dir = self.models.models_dir
        if all((models_dir / f).is_file() for f in spec.expected_files):
            return True
        if not ask_as or not self._offer_downloads:
            return False
        return confirm_download(
            self, [spec], f"{ask_as} needs a model that is not downloaded yet:"
        ) and download_models(self, [spec], models_dir)

    def _occluder_model(self) -> LazyModel[Masker] | None:
        return self.models.occluder() if self.config.occlusion_mask else None

    def _parser_model(self) -> LazyModel[Masker] | None:
        return self.models.face_parser() if self.config.mask_shape == "parsing" else None

    @staticmethod
    def _make_slider(value_range: tuple[int, int], value: int, tip: str) -> tuple[QSlider, QLabel]:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(*value_range)
        slider.setValue(value)  # clamped to the range by Qt
        slider.setFixedWidth(140)
        slider.setToolTip(tip)
        label = QLabel(f"{slider.value()}%")
        label.setMinimumWidth(40)
        return slider, label

    def _update_mouth_controls(self) -> None:
        enabled = self.mouth_checkbox.isChecked()
        for widget in (self.mouth_size_slider, self.mouth_blur_slider):
            widget.setEnabled(enabled)
        self.mouth_size_value.setText(f"{self.mouth_size_slider.value()}%")
        self.mouth_blur_value.setText(f"{self.mouth_blur_slider.value()}%")

    def _on_mouth_toggled(self, checked: bool) -> None:
        self.config.mouth_mask = checked
        self._mouth_settings_changed()

    def _on_eyes_toggled(self, checked: bool) -> None:
        self.config.eyes_mask = checked
        self._mouth_settings_changed()

    def _on_mouth_size_changed(self, value: int) -> None:
        self.config.mouth_mask_size = value
        self._mouth_settings_changed()

    def _on_mouth_blur_changed(self, value: int) -> None:
        self.config.mouth_mask_blur = value
        self._mouth_settings_changed()

    def _mouth_settings_changed(self) -> None:
        self._update_mouth_controls()
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())

    def _on_models_changed(self) -> None:
        self._preload_models()
        # Controls disabled by a failure of the previous model may work again.
        if self.detector.state != "failed" and self.swapper.state != "failed":
            self.swap_button.setEnabled(True)
            self.swap_button.blockSignals(True)
            self.swap_button.setChecked(self.config.swap_enabled)
            self.swap_button.blockSignals(False)
        if self.is_running:  # the session's models are fixed: restart with the new ones
            self.stop_session()
            self.start_session()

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
        self._measure_cancel.set()  # the camera needs the GPU; measure again when stopped
        self._session_id += 1
        sid = self._session_id
        self._camera_watch = SlowCameraWatch()
        bridge = self.bridge
        self._session = self._session_factory(
            self.config.camera_index,
            width=self.config.capture_width,
            height=self.config.capture_height,
            on_result=self._on_result,
            on_error=lambda exc: bridge.session_error.emit(
                sid, str(exc), isinstance(exc, CameraError)
            ),
            on_started=lambda fmt: bridge.session_started.emit(
                sid, f"{fmt.width}x{fmt.height} @ {fmt.fps:.0f} fps"
            ),
            detector=self.detector,
            landmarker=self._landmarker_model(),
            swapper=self.swapper,
            extra_swappers=self.swappers[1:],
            settings=self._pipeline_settings(),
        )
        self._display_fps.reset()
        self._session.start()
        self._show_running(True)
        self.record_button.setEnabled(True)
        self._start_vcam()
        self.camera_combo.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.video.clear("Opening camera…")
        self.statusBar().showMessage(f"Opening camera {self.config.camera_index}…")

    def _show_running(self, running: bool) -> None:
        """Green "Start" ↔ red "Stop" (style picks the colour from the `running` property)."""
        button = self.start_button
        icon = QStyle.StandardPixmap.SP_MediaStop if running else QStyle.StandardPixmap.SP_MediaPlay
        button.setText("Stop" if running else "Start")
        button.setIcon(self.style().standardIcon(icon))
        button.setToolTip("Stop the camera" if running else "Open the camera and start swapping")
        button.setProperty("running", running)
        button.style().unpolish(button)
        button.style().polish(button)

    def stop_session(self) -> None:
        if self._session is None:
            return
        was_recording = self._recorder is not None
        self._stop_recording()  # finish the file before the frames stop
        self.record_button.setEnabled(False)
        session, self._session = self._session, None
        session.stop()
        self._stop_vcam()
        self._show_running(False)
        self._set_controls_enabled(True)
        self.video.clear()
        QTimer.singleShot(1000, self.maybe_measure_speed)
        if not was_recording:  # keep "Saved <path>" visible
            self.statusBar().showMessage("Stopped", 3000)

    # ------------------------------------------------------------------ virtual camera

    def _on_result(self, result: ProcessedFrame) -> None:
        """Pipeline thread: feed the virtual camera, then wake the UI."""
        vcam = self._vcam  # one attribute read: safe against the UI thread swapping it
        if vcam is not None:
            vcam.submit(result.image)
        recorder = self._recorder
        if recorder is not None:
            recorder.submit_frame(result.image, result.t_capture_ns)
        self.bridge.notify_result(result)

    def _on_vcam_toggled(self, checked: bool) -> None:
        if checked and not self.ensure_obs():
            self.vcam_checkbox.blockSignals(True)
            self.vcam_checkbox.setChecked(False)
            self.vcam_checkbox.blockSignals(False)
            checked = False
        self.config.virtual_camera = checked
        if not self.is_running:
            return
        if checked:
            self._start_vcam()
        else:
            self._stop_vcam()

    def _start_vcam(self) -> None:
        if not self.config.virtual_camera or self._vcam is not None:
            return
        sink = self._vcam_factory(self.config.capture_width, self.config.capture_height)
        try:
            sink.start()
        except VirtualCamError as exc:
            self.vcam_checkbox.blockSignals(True)
            self.vcam_checkbox.setChecked(False)
            self.vcam_checkbox.blockSignals(False)
            self.config.virtual_camera = False
            self.statusBar().showMessage("Virtual camera unavailable", 5000)
            QMessageBox.warning(self, "Virtual camera", str(exc))
            return
        self._vcam = sink
        self._update_lip_sync()
        self.statusBar().showMessage(f"Virtual camera on: {sink.device}", 5000)

    def _stop_vcam(self) -> None:
        sink, self._vcam = self._vcam, None
        if sink is not None:
            sink.stop()

    # ------------------------------------------------------------------ voice (M14)

    def _on_voice_toggled(self, checked: bool) -> None:
        if not checked:
            self._stop_voice()
            self.statusBar().showMessage("Voice changer off", 3000)
            return
        if not self.ensure_blackhole():
            self.voice_checkbox.blockSignals(True)
            self.voice_checkbox.setChecked(False)
            self.voice_checkbox.blockSignals(False)
            return
        voice = self._voice_factory(self.config.voice_output)
        voice.semitones, voice.timbre = self.config.voice_pitch, self.config.voice_timbre
        voice.stereo_mode = self.voice_target_combo.currentData()
        try:
            try:
                voice.start()
            except VoiceError:
                # Installed while the app was running: PortAudio still has the old device list.
                if self._recorder is not None or not self._helpers.refresh_audio():
                    raise
                voice.start()
        except VoiceError as exc:
            self.voice_checkbox.blockSignals(True)
            self.voice_checkbox.setChecked(False)
            self.voice_checkbox.blockSignals(False)
            QMessageBox.warning(self, "Voice", str(exc))
            return
        self._voice = voice
        self._voice_meter_timer.start()
        self._update_voice_controls()
        self.statusBar().showMessage(
            "Voice changer on: pick 'BlackHole 2ch' as the microphone in the call app "
            "(Safari/FaceTime: Control Center → Mic Mode → Standard)",
            8000,
        )
        self._apply_voice_effect()

    def ensure_blackhole(self) -> bool:
        """True if BlackHole is installed; else offer to install it (file, source, size)."""
        helpers = self._helpers
        if helpers.blackhole_installed():
            return True
        if not confirm_download(
            self,
            [BLACKHOLE],
            "Changing your voice in calls needs the free virtual microphone BlackHole 2ch. "
            "Download and install it?",
            title="Install BlackHole?",
            note="The file is verified (SHA256). macOS asks for your password to install it.",
            action="Install",
        ):
            return False
        if not download_models(
            self,
            [BLACKHOLE],
            self.models.models_dir,
            helpers.installer,
            title="Installing BlackHole",
        ):
            return False
        if self._recorder is not None or not helpers.refresh_audio():
            QMessageBox.information(
                self,
                "BlackHole",
                "BlackHole is installed, but macOS does not list it yet. Restart the Mac, "
                'then tick "Change voice" again.',
            )
            return False
        self.statusBar().showMessage("BlackHole 2ch installed", 5000)
        return True

    def ensure_obs(self) -> bool:
        """True if OBS is installed; else offer to install it, then explain the one-time
        virtual camera setup (only the user can allow its system extension)."""
        helpers = self._helpers
        if helpers.obs_installed():
            return True
        if not confirm_download(
            self,
            [OBS],
            "The virtual camera for calls comes with the free OBS Studio. Download and install "
            "it into Applications?",
            title="Install OBS Studio?",
            note="The file is verified (SHA256).",
            action="Install",
        ):
            return False
        if not download_models(
            self, [OBS], self.models.models_dir, helpers.installer, title="Installing OBS Studio"
        ):
            return False
        helpers.open_obs()
        QMessageBox.information(self, "OBS Studio", OBS_FIRST_RUN)
        return False  # usable only after the user starts its virtual camera once

    def _stop_voice(self) -> None:
        voice, self._voice = self._voice, None
        self._ai_request += 1  # a voice still loading is dropped when it arrives
        self._set_ai_loading(False)
        self._voice_meter_timer.stop()
        self.voice_meter.setValue(0)
        self._update_voice_controls()
        if voice is not None:
            voice.stop()
        self._update_lip_sync()

    # ------------------------------------------------------------------ AI voice (M15)

    def _fill_voice_models(self) -> None:
        combo = self.voice_model_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("Pitch / Timbre", "")
        for info in self.ai_voices.voices():
            combo.addItem(f"AI: {info.name}", info.id)
            tip = f"{info.sample_rate // 1000} kHz RVC v2 voice, added {info.added}"
            if info.credit:
                tip += f"\n{info.credit}"
            combo.setItemData(combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        combo.insertSeparator(combo.count())
        combo.addItem("Add voice…", ADD_VOICE)
        if not self.ai_voices.tsukuyomi_installed():
            combo.addItem("Get a free voice (Tsukuyomi-chan)…", GET_FREE_VOICE)
        index = combo.findData(self.config.voice_model)
        if index < 0:
            self.config.voice_model = ""
            index = 0
        combo.setCurrentIndex(index)
        combo.blockSignals(False)
        self._update_voice_credit()

    def _selected_voice(self) -> VoiceInfo | None:
        voice_id = self.config.voice_model
        if not voice_id:
            return None
        return next((v for v in self.ai_voices.voices() if v.id == voice_id), None)

    def _restore_voice_combo(self) -> None:
        combo = self.voice_model_combo
        combo.blockSignals(True)
        combo.setCurrentIndex(max(combo.findData(self.config.voice_model), 0))
        combo.blockSignals(False)

    def _on_voice_model_activated(self, index: int) -> None:
        data = self.voice_model_combo.itemData(index)
        if data in (ADD_VOICE, GET_FREE_VOICE):
            self._restore_voice_combo()
            if data == ADD_VOICE:
                self.add_voice()
            else:
                self.get_free_voice()
            return
        voice_id = str(data or "")
        if voice_id == self.config.voice_model:
            return
        if voice_id and not self.ensure_ai_voice_models():
            self._restore_voice_combo()
            return
        self._select_voice(voice_id)

    def _select_voice(self, voice_id: str) -> None:
        self.config.voice_model = voice_id
        self._fill_voice_models()
        self._update_voice_controls()
        self._apply_voice_effect()

    def ensure_ai_voice_models(self) -> bool:
        """The two shared AI voice models are installed, else offer them (file, source, size)."""
        missing = self.ai_voices.missing_base()
        if not missing:
            return True
        if not confirm_download(
            self,
            missing,
            "AI voices need two free models (downloaded once, used by every voice):",
            title="Download AI voice models?",
            note="Files are verified (SHA256) and saved to the models folder.",
        ):
            return False
        return download_models(
            self,
            missing,
            self.models.models_dir,
            install_voice_files,
            title="Downloading AI voice models",
        )

    def get_free_voice(self) -> None:
        specs = [*self.ai_voices.missing_base(), TSUKUYOMI]
        if not confirm_download(
            self,
            specs,
            "A free ready voice: Tsukuyomi-chan, an anime character whose author allows using "
            "it as a voice changer (also live). Download it?",
            title="Get a free voice?",
            note="Files are verified (SHA256). The author's credit is shown while the voice is "
            "on; do not use it for politics or to attack real people (the author's terms).",
        ):
            return
        if download_models(
            self, specs, self.models.models_dir, install_voice_files, title="Downloading the voice"
        ):
            self._select_voice(TSUKUYOMI.name)

    def add_voice(self) -> None:
        request = ask_add_voice(self, str(Path.home() / "Downloads"))
        if request is None:
            return
        progress = QProgressDialog("Converting the voice (10-30 s)…", "", 0, 0, self)
        progress.setWindowTitle("Add voice")
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        self._add_voice_progress = progress
        ai, bridge = self.ai_voices, self.bridge

        def run() -> None:
            try:
                info = ai.add_voice(
                    request.model,
                    request.name,
                    consent=request.consent,
                    index=request.index,
                    credit=request.credit,
                )
            except FaceSwapError as exc:
                bridge.voice_added.emit(None, str(exc))
                return
            except Exception as exc:  # torch / faiss failures: report, keep the app alive
                logger.exception("Adding a voice failed")
                bridge.voice_added.emit(None, f"Cannot add the voice: {exc}")
                return
            bridge.voice_added.emit(info, "")

        threading.Thread(target=run, name="add-voice", daemon=True).start()

    def _on_voice_added(self, info: VoiceInfo | None, error: str) -> None:
        progress = self._add_voice_progress
        if progress is not None:
            progress.close()
            self._add_voice_progress = None
        if info is None:
            QMessageBox.warning(self, "Add voice", error or "The voice could not be added.")
            return
        self.statusBar().showMessage(f"Voice added: {info.name}", 5000)
        if self.ensure_ai_voice_models():
            self._select_voice(info.id)
        else:
            self._fill_voice_models()

    def _apply_voice_effect(self) -> None:
        """Pitch/Timbre right away; an AI voice loads in a worker thread (seconds; the first
        time on a Mac ~1-2 min while CoreML compiles), the call gets silence meanwhile."""
        self._ai_request += 1
        voice = self._voice
        self._update_voice_credit()
        if voice is None:
            return
        voice_id = self.config.voice_model
        if not voice_id:
            self._set_ai_loading(False)
            voice.set_effect(None)
            voice.muted = False
            self._update_lip_sync()
            return
        voice.muted = True  # the real voice must not reach the call while the AI one loads
        voice.set_effect(None)
        self._set_ai_loading(True)
        self._update_lip_sync()
        request, ai, bridge = self._ai_request, self.ai_voices, self.bridge
        pitch, similarity = self.config.voice_pitch, self.config.voice_similarity / 100
        self.statusBar().showMessage(
            "Preparing the AI voice… (the call gets silence until it is ready; the first time "
            "on this Mac it takes 1-2 minutes)"
        )

        def run() -> None:
            try:
                effect = ai.create_effect(
                    voice_id,
                    pitch,
                    similarity,
                    progress=lambda stage: bridge.ai_voice_progress.emit(request, stage),
                )
            except Exception as exc:  # missing/broken files, CoreML errors
                logger.exception("Loading the AI voice failed")
                bridge.ai_voice_ready.emit(request, None, str(exc))
                return
            bridge.ai_voice_ready.emit(request, effect, "")

        threading.Thread(target=run, name="ai-voice-load", daemon=True).start()

    def _on_ai_voice_ready(self, request: int, effect: Any, error: str) -> None:
        voice = self._voice
        if request != self._ai_request or voice is None:
            if effect is not None:
                effect.close()  # superseded (another voice picked, or Change voice off)
            return
        self._set_ai_loading(False)
        if effect is None:
            voice.muted = False
            self.config.voice_model = ""
            self._fill_voice_models()
            self._update_voice_controls()
            self.statusBar().clearMessage()
            QMessageBox.warning(self, "AI voice", f"The AI voice could not start: {error}")
            return
        self._set_ai_loading(False, ready=True)
        effect.semitones = self.config.voice_pitch  # changed while it was loading
        effect.similarity = self.config.voice_similarity / 100
        voice.set_effect(effect)
        voice.muted = False
        self._update_lip_sync()
        synced = (
            ", lips synced on the virtual camera"
            if self.config.voice_lip_sync and self._vcam is not None
            else ""
        )
        self.statusBar().showMessage(f"AI voice on: {voice.latency_s:.2f} s delay{synced}", 8000)

    def _on_voice_similarity_changed(self, value: int) -> None:
        self.config.voice_similarity = value
        self.similarity_value.setText(f"{value}%")
        voice = self._voice
        effect = voice.effect if voice is not None else None
        if effect is not None:
            effect.similarity = value / 100

    def _on_lip_sync_toggled(self, checked: bool) -> None:
        self.config.voice_lip_sync = checked
        self._update_lip_sync()

    def _update_lip_sync(self) -> None:
        """The virtual camera waits as long as the AI voice is delayed (Pitch/Timbre: no wait,
        its 45 ms are about the video's own delay)."""
        vcam = self._vcam
        if vcam is None:
            return
        voice = self._voice
        effect = voice.effect if voice is not None else None
        on = self.config.voice_lip_sync and voice is not None and effect is not None
        vcam.delay_s = voice.latency_s if on and voice is not None else 0.0

    def _set_ai_loading(self, loading: bool, *, ready: bool = False) -> None:
        """Loading: a busy voice meter + an orange note with the seconds waited. Ready: a green
        note for a few seconds, so it is clear when speaking / recording works."""
        if loading and not self._ai_loading:
            self._ai_loading_since = time.monotonic()
            self._ai_stage = None
            self.voice_load_bar.setValue(0)
        self._ai_loading = loading
        if ready:
            self._ai_ready_at = time.monotonic()
            QTimer.singleShot(int(AI_READY_SHOWN_S * 1000) + 100, self, self._update_voice_credit)
        self.voice_load_bar.setVisible(loading)
        self._update_voice_credit()

    def _on_ai_voice_progress(self, request: int, stage: LoadProgress) -> None:
        if request == self._ai_request and self._ai_loading:
            self._ai_stage, self._ai_stage_since = stage, time.monotonic()
            self._update_ai_progress()

    def _update_ai_progress(self) -> None:
        """Within a stage the bar moves by time (no real progress inside a model load): fast
        at first, then slower, never past the stage's end until the next stage arrives."""
        stage = self._ai_stage
        if stage is not None:
            elapsed = time.monotonic() - self._ai_stage_since
            done = 1.0 - math.exp(-elapsed / max(stage.expected_s, 0.1))
            value = stage.start + (stage.end - stage.start) * done
            self.voice_load_bar.setValue(max(self.voice_load_bar.value(), int(value * 100)))
        self._update_voice_credit()

    def _update_voice_credit(self) -> None:
        info = self._selected_voice()
        credit = info.credit if info is not None else ""
        # Shown in the voice row (the status bar is overwritten by other messages).
        if self._ai_loading:
            waited = int(time.monotonic() - self._ai_loading_since)
            step = self._ai_stage.text if self._ai_stage is not None else "Loading the AI voice"
            self.voice_credit_label.setText(
                f"<b style='color:{WARN_COLOR.name()}'>{html.escape(step)}… {waited} s: "
                "silence until ready, don't record yet</b>"
            )
            self.voice_credit_label.setToolTip(
                "Calls and recordings get silence (never your real voice) until the AI voice "
                "is ready: usually a few seconds, up to 1-2 minutes when macOS has to prepare "
                "it again."
            )
            return
        if self._ai_voice_late():
            self.voice_credit_label.setText(
                f"<b style='color:{WARN_COLOR.name()}'>AI voice can't keep up: the sound breaks "
                "up. Close other apps or turn off heavy face options</b>"
            )
            self.voice_credit_label.setToolTip(
                "The Mac is too busy to make the AI voice in real time, so calls hear gaps. "
                "Occlusion mask, enhancer and other apps (browser video, screen recording) take "
                "the same processor cores."
            )
            return
        if self._voice is not None and time.monotonic() - self._ai_ready_at < AI_READY_SHOWN_S:
            self.voice_credit_label.setText(
                f"<b style='color:{READY_COLOR}'>✓ AI voice ready: speak, record, call</b>"
            )
            self.voice_credit_label.setToolTip(credit)
            return
        self.voice_credit_label.setText(
            f"<small>{html.escape(credit[:90] + ('…' if len(credit) > 90 else ''))}</small>"
            if credit
            else ""
        )
        self.voice_credit_label.setToolTip(credit)

    def _update_voice_meter(self) -> None:
        voice = self._voice
        if self._ai_loading:
            self._update_ai_progress()
            return
        self.voice_meter.setValue(level_to_meter(voice.level) if voice is not None else 0)
        late = self._ai_voice_late()
        if late != self._ai_late_shown:
            self._ai_late_shown = late
            self._update_voice_credit()

    def _ai_voice_late(self) -> bool:
        effect = self._voice.effect if self._voice is not None else None
        is_late = getattr(effect, "is_late", None)
        return bool(is_late(AI_LATE_SHOWN_S)) if callable(is_late) else False

    def _on_voice_pitch_changed(self, value: int) -> None:
        self.config.voice_pitch = value
        voice = self._voice
        if voice is not None:
            voice.semitones = value
            if voice.effect is not None:
                voice.effect.semitones = value
        self._update_voice_labels()

    def _on_voice_timbre_changed(self, value: int) -> None:
        self.config.voice_timbre = value
        if self._voice is not None:
            self._voice.timbre = value
        self._update_voice_labels()

    def _on_voice_target_changed(self, _index: int) -> None:
        mode = self.voice_target_combo.currentData()
        self.config.voice_stereo = mode
        if self._voice is not None:
            self._voice.stereo_mode = mode

    def _update_voice_controls(self) -> None:
        """The voice model, Pitch, Timbre, Test and Call in only matter while "Change voice"
        is on; Timbre only for Pitch / Timbre, Similarity only for an AI voice with an index,
        Sync lips only for an AI voice."""
        on = self._voice is not None
        info = self._selected_voice()
        ai = info is not None
        has_index = info is not None and info.index_path(self.models.models_dir) is not None
        for widget in (
            self.voice_model_combo,
            self.pitch_slider,
            self.pitch_value,
            self.voice_test_button,
            self.voice_target_combo,
            self.voice_meter,
        ):
            widget.setEnabled(on)
        for widget in (self.timbre_slider, self.timbre_value):
            widget.setEnabled(on and not ai)
        for widget in (self.similarity_slider, self.similarity_value):
            widget.setEnabled(on and has_index)
        self.lip_sync_checkbox.setEnabled(on and ai)
        self.pitch_slider.setToolTip(
            "AI voice: moves your pitch into the voice's range (a male voice → a female voice: "
            "about +12; female → male: about -12)"
            if ai
            else "Pitch in semitones: higher or lower voice"
        )

    def _update_voice_labels(self) -> None:
        self.pitch_value.setText(f"{self.pitch_slider.value():+d}")
        self.timbre_value.setText(f"{self.timbre_slider.value():+d}")
        self.similarity_value.setText(f"{self.similarity_slider.value()}%")

    def test_voice(self) -> None:
        """Record a few seconds, play them changed on the speakers (background thread)."""
        voice_id = self.config.voice_model
        if voice_id and not self.ensure_ai_voice_models():
            return
        self.voice_test_button.setEnabled(False)
        # An AI voice may need to load first (the first time on a Mac: 1-2 min).
        self.voice_test_button.setText("Wait…" if voice_id else "Speak…")
        pitch, timbre = self.config.voice_pitch, self.config.voice_timbre
        similarity = self.config.voice_similarity / 100
        bridge, ai = self.bridge, self.ai_voices

        def run() -> None:
            try:
                if voice_id:
                    ai.preview(
                        voice_id, pitch, similarity, on_record=bridge.voice_test_recording.emit
                    )
                else:
                    preview_voice(pitch, timbre)
            except FaceSwapError as exc:
                bridge.voice_test_done.emit(str(exc))
                return
            except Exception as exc:  # PortAudio / model errors in the AI preview
                logger.exception("Voice test failed")
                bridge.voice_test_done.emit(f"Voice test failed: {exc}")
                return
            bridge.voice_test_done.emit("")

        threading.Thread(target=run, name="voice-test", daemon=True).start()

    def _on_voice_test_recording(self) -> None:
        self.voice_test_button.setText("Speak…")

    def _on_voice_test_done(self, error: str) -> None:
        self.voice_test_button.setEnabled(True)
        self.voice_test_button.setText("Test")
        if error:
            QMessageBox.warning(self, "Voice", error)

    def _recording_audio(self) -> AudioSource | None:
        """Sound for a new recording: the changed voice while it runs, else the microphone."""
        if not self.config.record_audio:
            return None
        voice = self._voice
        if voice is not None and voice.is_running:
            return VoiceSource(voice)
        return MicrophoneSource()

    # ------------------------------------------------------------------ recording

    def recordings_dir(self) -> Path:
        configured = self.config.recordings_dir
        return Path(configured).expanduser() if configured else default_recordings_dir()

    def toggle_recording(self) -> None:
        if self._recorder is not None:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        if self._session is None or self._recorder is not None:
            return
        latest = self._session.latest_result()
        if latest is not None:
            height, width = latest.image.shape[:2]
        else:
            width, height = self.config.capture_width, self.config.capture_height
        path = new_recording_path(self.recordings_dir())
        recorder = self._recorder_factory(path, width, height, self._recording_audio())
        try:
            recorder.start()
        except (RecordingError, OSError) as exc:
            self.statusBar().showMessage("Recording failed to start", 5000)
            QMessageBox.warning(self, "Recording", str(exc))
            return
        self._recorder = recorder
        self._show_recording(True)
        self._record_timer.start()
        if self._ai_loading and self.config.record_audio:
            self.statusBar().showMessage(
                "Recording. The AI voice is still loading: the sound stays silent until it is "
                "ready",
                8000,
            )
        else:
            self.statusBar().showMessage(f"Recording to {path}", 5000)

    def _stop_recording(self) -> None:
        recorder, self._recorder = self._recorder, None
        if recorder is None:
            return
        self._record_timer.stop()
        stats = recorder.stop()
        self._show_recording(False)
        if recorder.error is not None:
            QMessageBox.warning(
                self, "Recording", f"Recording stopped with an error: {recorder.error}"
            )
        dropped = f", {stats.dropped_frames} frames dropped" if stats.dropped_frames else ""
        self.statusBar().showMessage(
            f"Saved {stats.path} ({format_duration(stats.duration_s)}{dropped})", 15000
        )

    def _show_recording(self, recording: bool) -> None:
        button = self.record_button
        button.setProperty("recording", recording)
        button.style().unpolish(button)
        button.style().polish(button)
        button.setToolTip(
            "Stop recording and save the file"
            if recording
            else "Record the output (no overlay) with microphone sound to an mp4 file"
        )
        button.setIcon(self._record_icons[1 if recording else 0])
        self._change_folder_action.setEnabled(not recording)
        self._show_recordings_dir()
        self._update_record_button()

    def _show_recordings_dir(self) -> None:
        directory = str(self.recordings_dir()).replace(str(Path.home()), "~", 1)
        self._folder_path_action.setText(f"Saved to {directory}")
        self.record_folder_button.setToolTip(f"Recordings folder: {directory}")

    def _update_record_button(self) -> None:
        recorder = self._recorder
        if recorder is not None and recorder.error is not None:
            self._stop_recording()  # e.g. disk full: stop now and say so, not at the next click
            return
        if recorder is None:
            self.record_button.setText("Record")
        else:
            self.record_button.setText(format_duration(recorder.elapsed_s))

    def open_recordings_dir(self) -> None:
        directory = self.recordings_dir()
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "Recordings", f"Cannot open {directory}: {exc}")
            return
        latest = latest_recording(directory)
        if latest is not None:
            reveal_in_finder(latest)  # the newest file selected: old ones are not mixed up
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def _choose_recordings_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Folder for recordings", str(self.recordings_dir())
        )
        if directory:
            self.config.recordings_dir = directory
            self._show_recordings_dir()
            self.statusBar().showMessage(f"Recordings will be saved to {directory}", 5000)

    def _record_overlay_line(self) -> str | None:
        recorder = self._recorder
        if recorder is None:
            return None
        if recorder.error is not None:
            return f"Rec      error: {recorder.error[:40]}"
        return f"Rec     {format_duration(recorder.elapsed_s)}  dropped {recorder.dropped_frames}"

    def _vcam_overlay_line(self) -> str | None:
        sink = self._vcam
        if sink is None:
            return None
        if sink.error is not None:
            return f"VCam     error: {sink.error[:40]}"
        return f"VCam    {VCAM_FPS:4.0f} fps  {sink.device}"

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
        # Model problems are not fatal: keep the camera running, turn the affected features off.
        # The message box itself comes from _on_model_failed (once per model).
        self._apply_model_failures(message)

    def _on_model_failed(self, name: str, message: str) -> None:
        self._apply_model_failures(message)
        if name in self._model_errors_shown:
            return
        self._model_errors_shown.add(name)
        QMessageBox.warning(self, f"{name.capitalize()} unavailable", message)

    def _apply_model_failures(self, message: str) -> None:
        """Disable controls whose model failed to load, for this run only — the config (saved
        preferences) is not touched, so the next launch tries again."""
        if self.detector.state == "failed" or self.embedder.state == "failed":
            self.load_face_button.setEnabled(False)
            self.load_face_button.setToolTip(f"Unavailable: {message}")
        disabled: list[QAbstractButton | SwapSwitch] = []
        if self.detector.state == "failed":
            disabled += [self.boxes_checkbox, self.swap_button]
        if self.swapper.state == "failed":
            disabled.append(self.swap_button)
        for box in disabled:
            box.blockSignals(True)
            box.setChecked(False)
            box.blockSignals(False)
            box.setEnabled(False)
            box.setToolTip(f"Unavailable: {message}")
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())
        self.statusBar().showMessage("Some features are unavailable (missing model)")

    def _on_result_ready(self) -> None:
        self.bridge.ack_result()
        if self._session is None:
            return
        result = self._session.latest_result()
        if result is None:
            return
        self._display_fps.tick()
        self._show_result_status(result.status)
        self._check_camera_speed()
        self.video.set_faces(result.faces if self.boxes_checkbox.isChecked() else ())
        if self.overlay_checkbox.isChecked():
            latency_ms = (time.perf_counter_ns() - result.t_capture_ns) / 1e6
            lines = format_overlay(self._session.stats(), self._display_fps.fps, latency_ms, result)
            for extra in (self._vcam_overlay_line(), self._record_overlay_line()):
                if extra is not None:
                    lines.append(extra)
            self.video.set_overlay(lines)
        else:
            self.video.set_overlay([])
        self.video.set_frame(result.image)  # triggers the repaint

    # ------------------------------------------------------------------ misc

    def _check_camera_speed(self) -> None:
        if self.config.low_light_hint_closed or self._session is None:
            return
        stats = self._session.stats()
        promised = stats.capture_format.fps if stats.capture_format is not None else 0.0
        if self._camera_watch.update(stats.capture_fps, promised, time.monotonic()):
            self.light_hint_label.setText(
                f"<b style='color:{WARN_COLOR.name()}'>The camera gives only "
                f"{stats.capture_fps:.0f} fps</b>, so the picture can't be smoother than that. "
                "Usually the room is too dark: macOS slows the camera down to expose longer. "
                "Add light on your face (a lamp or a window in front of you) for up to 30 fps."
            )
            self.light_hint.show()
            QTimer.singleShot(LIGHT_HINT_SHOWN_S * 1000, self, self.light_hint.hide)

    def _close_light_hint(self) -> None:
        self.light_hint.hide()
        self.config.low_light_hint_closed = True

    def _show_result_status(self, status: str) -> None:
        """Pipeline notes ("No face in view", "Loading…") in the status bar, only on change and
        without wiping unrelated messages (e.g. "Saved <file>")."""
        if status == self._last_result_status:
            return
        bar = self.statusBar()
        if status:
            bar.showMessage(status)
        elif bar.currentMessage() == self._last_result_status:
            bar.clearMessage()
        self._last_result_status = status

    def _on_overlay_toggled(self, checked: bool) -> None:
        self.config.show_overlay = checked
        if not checked:
            self.video.set_overlay([])
            self.video.update()

    def _pipeline_settings(self) -> PipelineSettings:
        return pipeline_settings(
            self.config,
            self._source,
            detector_available=self.detector.state != "failed",
            swapper_available=self.swapper.state != "failed",
            enhancer=self._enhancer_model(),
            enhance_parallel=self.models.enhancer_units(
                self.config.enhancer, self.config.performance_mode
            )
            == "CPUAndNeuralEngine",
            max_fps=find_mode(self.config.performance_mode).max_fps,
            occluder=self._occluder_model(),
            parser=self._parser_model(),
        )

    def _on_swap_toggled(self, checked: bool) -> None:
        self.config.swap_enabled = checked
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())

    def _record_hotkey(self) -> None:
        if self.record_button.isEnabled():
            self.toggle_recording()

    def show_call_setup(self) -> CallSetupDialog:
        dialog = CallSetupDialog(
            self,
            blackhole_installed=self._helpers.blackhole_installed,
            obs_installed=self._helpers.obs_installed,
            install_blackhole=self.ensure_blackhole,
            install_obs=self.ensure_obs,
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()
        return dialog

    def show_help(self) -> None:
        QMessageBox.information(
            self, "Shortcuts and tips", f"{HELP_TEXT}\nThis Mac: {self.mac.summary}"
        )

    # ------------------------------------------------------------------ hardware hints (D44)

    def _timings(self) -> SwapTimings | None:
        """Swap speed measured on this Mac for the selected model, if still valid (D45)."""
        c = self.config
        if c.perf_gpu_swap_ms > 0 and c.perf_chip == self.mac.chip and c.perf_model == c.swap_model:
            return SwapTimings(c.perf_gpu_swap_ms, c.perf_ane_swap_ms)
        return None

    def _hint(self, requirement: Requirement, mode_id: str, enhancer_id: str) -> tuple[str, bool]:
        """(text, warn): measured FPS on this Mac when known, else the rough requirement."""
        timings = self._timings()
        if timings is None:
            warn = requirement.fits(self.mac) is False
            return ("⚠ " if warn else "") + requirement.short, warn
        c = self.config
        fps = estimate_fps(
            mode_id,
            enhancer_id,
            timings,
            c.swap_model,
            occlusion=c.occlusion_mask and self._occluder_model() is not None,
            parsing=self._parser_model() is not None,
        )
        text = f"~{fps:.0f} fps on this Mac"
        low_memory = 0 < self.mac.memory_gb < requirement.min_memory_gb
        if low_memory:
            text += f" · needs {requirement.min_memory_gb} GB"
        warn = fps < SLOW_FPS or low_memory
        return ("⚠ " if warn else "") + text, warn

    def _hint_tooltip(self, requirement: Requirement) -> str:
        tip = requirement.tooltip(self.mac)
        if (timings := self._timings()) is not None:
            ane = f", {timings.ane_ms:.0f} ms on the Neural Engine" if timings.ane_ms else ""
            tip += (
                f"\nMeasured on this Mac: one face swap {timings.gpu_ms:.0f} ms on the GPU{ane}; "
                "fps above is estimated from that."
            )
        return tip

    def _hint_item(self, combo: QComboBox, index: int, requirement: Requirement) -> None:
        """The requirement right-aligned next to the item in the open list."""
        warn = requirement.fits(self.mac) is False
        set_item_hint(combo, index, ("⚠ " if warn else "") + requirement.short, warn)

    @staticmethod
    def _set_hint_label(label: QLabel, text: str, warn: bool, tooltip: str) -> None:
        label.setText(text)
        color = "#e0a040" if warn else "#8a93a3"
        label.setStyleSheet(f"color: {color}; font-size: 11px;")
        label.setToolTip(tooltip)

    def _update_requirement_hints(self) -> None:
        """Hints next to Mode / Enhance and next to every item of their open lists."""
        mode_id, enhancer_id = self.config.performance_mode, self.config.enhancer
        for i in range(self.mode_combo.count()):
            mode = find_mode(str(self.mode_combo.itemData(i)))
            text, warn = self._hint(mode.requirement, mode.id, enhancer_id)
            set_item_hint(self.mode_combo, i, text, warn)
        for i in range(self.enhance_combo.count()):
            info = find_enhancer(str(self.enhance_combo.itemData(i)))
            if info is not None:
                text, warn = self._hint(info.requirement, mode_id, info.id)
            elif self._timings() is not None:  # "Off": the fps without an enhancer
                text, warn = self._hint(ANY_APPLE_SILICON, mode_id, "off")
            else:
                text, warn = "", False
            set_item_hint(self.enhance_combo, i, text, warn)

        mode = find_mode(mode_id)
        text, warn = self._hint(mode.requirement, mode.id, enhancer_id)
        self._set_hint_label(self.mode_hint, text, warn, self._hint_tooltip(mode.requirement))
        info = find_enhancer(enhancer_id)
        if info is None:
            self._set_hint_label(self.enhance_hint, "", False, "")
        else:
            text, warn = self._hint(info.requirement, mode_id, info.id)
            self._set_hint_label(
                self.enhance_hint, text, warn, self._hint_tooltip(info.requirement)
            )

    # ------------------------------------------------------------------ self-measurement (D45)

    def maybe_measure_speed(self) -> None:
        """Once per Mac + swap model, while the camera is off: time the swap on the GPU and the
        Neural Engine in a background thread (~1-3 s after the models are loaded)."""
        if not self._self_measure or self._measuring or self.is_running:
            return
        if self._timings() is not None or not self.config.swap_model:
            return
        model_id = self.config.swap_model
        gpu = self.models.swappers(model_id, "low_latency")[0]
        smooth = self.models.swappers(model_id, "smooth")
        ane = smooth[-1] if len(smooth) > 1 else None
        cancel = threading.Event()
        self._measure_cancel = cancel
        self._measuring = True
        bridge = self.bridge

        def run() -> None:
            gpu_ms = ane_ms = None
            try:
                gpu.request()
                if (model := gpu.wait(180)) is not None:
                    gpu_ms = time_generate(model, cancel=cancel)
                if gpu_ms is not None and ane is not None and not cancel.is_set():
                    ane.request()  # also makes a later switch to Smooth instant
                    if (model := ane.wait(180)) is not None:
                        ane_ms = time_generate(model, cancel=cancel)
            except Exception:
                logger.exception("Speed measurement failed")
            finally:
                ok = gpu_ms is not None and not cancel.is_set()
                bridge.perf_measured.emit(model_id if ok else "", gpu_ms or 0.0, ane_ms or 0.0)

        threading.Thread(target=run, name="speed-probe", daemon=True).start()

    def _on_perf_measured(self, model_id: str, gpu_ms: float, ane_ms: float) -> None:
        self._measuring = False
        if not model_id:  # cancelled (camera started) or failed: retry when idle
            return
        self.config.perf_chip = self.mac.chip
        self.config.perf_model = model_id
        self.config.perf_gpu_swap_ms = max(round(gpu_ms, 1), 0.1)  # 0 means "not measured"
        self.config.perf_ane_swap_ms = round(ane_ms, 1)
        logger.info(
            "Measured on %s: swap %.1f ms GPU, %.1f ms Neural Engine", self.mac.summary, gpu_ms,
            ane_ms,
        )  # fmt: skip
        self._update_requirement_hints()

    # ------------------------------------------------------------------ appearance (D43)

    def _build_appearance_menu(self) -> None:
        """View → Appearance: Dark (default) / Light / Match System, in the macOS menu bar."""
        menu = self.menuBar().addMenu("View").addMenu("Appearance")
        group = QActionGroup(self)
        group.setExclusive(True)
        self.theme_actions: dict[str, QAction] = {}
        current = self.config.theme if self.config.theme in dict(THEMES) else THEMES[0][0]
        for theme_id, label in THEMES:
            action = QAction(label, self, checkable=True)
            action.setChecked(theme_id == current)
            action.triggered.connect(partial(self.set_theme, theme_id))
            group.addAction(action)
            menu.addAction(action)
            self.theme_actions[theme_id] = action

    def _build_help_menu(self) -> None:
        menu = self.menuBar().addMenu("Help")
        menu.addAction("Keyboard Shortcuts and Tips", self.show_help)
        menu.addAction("Voice and Camera for Calls…", self.show_call_setup)
        menu.addSeparator()
        menu.addAction("Download Models…", self.download_models_dialog)
        menu.addAction("Show Models Folder", self.open_models_dir)
        menu.addAction("Show Log Folder", self.open_log_dir)

    def open_models_dir(self) -> None:
        directory = self.models.models_dir
        directory.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def open_log_dir(self) -> None:
        directory = log_dir()
        if not directory.is_dir():  # run from source: logs go to the terminal only
            QMessageBox.information(
                self, "Log", "Run from source: the log is printed in the terminal."
            )
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def set_theme(self, theme: str) -> None:
        self.config.theme = theme
        apply_theme(theme)
        self._restyle()  # colorSchemeChanged may not fire if the scheme stays the same

    def _restyle(self, *_args: object) -> None:
        dark = is_dark(self.config.theme)
        self.setStyleSheet(window_style(dark))
        self.swap_button.setStyleSheet(swap_switch_style(dark))
        self.accent_line.set_dark(dark)
        self.video.set_frame_color(QColor(ELECTRIC_BLUE) if dark else None)

    def _toggle_swap(self) -> None:
        if self.swap_button.isEnabled():
            self.swap_button.toggle()

    # ------------------------------------------------------------------ source face

    @property
    def _source(self) -> SourceFace | None:
        """What the swap uses: the selected face, averaged over its person's photos (D59)."""
        return self.gallery.identity(combine=self.config.combine_same_person)

    def choose_source(self) -> None:
        start_dir = str(Path(self.config.source_path).parent) if self.config.source_path else ""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add face photos", start_dir, "Images (*.jpg *.jpeg *.png *.bmp *.webp)"
        )
        if paths:
            self.load_sources([Path(p) for p in paths])

    def load_source(self, path: Path) -> None:
        self.load_sources([path])

    def load_sources(self, paths: Sequence[Path], *, user: bool = True) -> None:
        """Detect + embed each photo in one background thread (models may still be loading).

        Faces are added to the gallery in order as they load. A user load selects the added
        face and reports failures in a dialog; the startup load (user=False) restores the
        saved selection and only reports in the status bar.
        """
        self._load_request += 1
        request = self._load_request
        if user:
            self._user_loads.add(request)
        self._load_failures[request] = []
        self.statusBar().showMessage(f"Loading {len(paths)} face photo(s)…")
        bridge, detector, embedder = self.bridge, self.detector, self.embedder

        def work() -> None:
            try:
                for path in paths:
                    det = detector.wait(120)
                    emb = embedder.wait(120)
                    if det is None or emb is None:
                        error = detector.error or embedder.error
                        bridge.source_failed.emit(
                            request, str(error or "models did not load in time")
                        )
                        return
                    try:
                        bridge.source_loaded.emit(request, load_source_face(path, det, emb))
                    except Exception as exc:
                        bridge.source_failed.emit(request, f"{path.name}: {exc}")
            finally:
                bridge.sources_done.emit(request)

        threading.Thread(target=work, name="load-sources", daemon=True).start()

    def _on_source_loaded(self, request: int, source: SourceFace) -> None:
        index = self.gallery.add(source)
        restored = bool(self._startup_selection) and (
            self.gallery.index_of(Path(self._startup_selection)) == index
        )
        if request in self._user_loads or restored:
            self.gallery.select(index)
        self._sources_changed()
        if source.faces_in_photo > 1:
            self.statusBar().showMessage(
                f"{source.path.name}: {source.faces_in_photo} faces in the photo — "
                "using the largest one",
                6000,
            )

    def _on_source_failed(self, request: int, message: str) -> None:
        if self.detector.state == "failed" or self.embedder.state == "failed":
            self._apply_model_failures(message)
            return  # _on_model_failed shows the message
        self._load_failures.setdefault(request, []).append(message)

    def _on_sources_done(self, request: int) -> None:
        failures = self._load_failures.pop(request, [])
        user = request in self._user_loads
        self._user_loads.discard(request)
        if not failures:
            self.statusBar().clearMessage()
        elif user:
            self.statusBar().clearMessage()
            QMessageBox.warning(self, "Cannot use this photo", "\n\n".join(failures))
        else:
            self.statusBar().showMessage("Some saved faces could not be loaded", 8000)
            logger.warning("Saved source faces not loaded: %s", "; ".join(failures))

    def select_source(self, index: int) -> None:
        if self.gallery.select(index):
            self._sources_changed()

    def _on_source_hotkey(self, index: int) -> None:
        """Keys 1-9: pick that face and make sure the swap is on."""
        if not self.gallery.select(index):
            return
        self._sources_changed()
        if self.swap_button.isEnabled() and not self.swap_button.isChecked():
            self.swap_button.setChecked(True)

    def remove_source(self, index: int) -> None:
        if self.gallery.remove(index) is not None:
            self._sources_changed()

    def _on_remove_clicked(self) -> None:
        if (index := self.gallery.selected_index) is not None:
            self.remove_source(index)

    def _sources_changed(self, *, sync_config: bool = True) -> None:
        """Gallery model changed: refresh the strip, label, config and pipeline source."""
        source = self.gallery.selected
        self.gallery_widget.show_sources(self.gallery.items, self.gallery.selected_index)
        self.remove_face_button.setEnabled(source is not None)
        same = self.gallery.same_person(self.gallery.selected_index or 0) if source else []
        combined = self.config.combine_same_person and len(same) > 1
        name = source.path.name if source else "No face loaded"
        self.source_label.setText(
            f"{name} + {len(same) - 1} more of this person" if combined else name
        )
        self.source_label.setToolTip(str(source.path) if source else "")
        if sync_config:
            self.config.source_paths = self.gallery.paths()
            self.config.source_path = str(source.path) if source else ""
        if self._session is not None:
            self._session.update_settings(self._pipeline_settings())

    def _on_combine_toggled(self, checked: bool) -> None:
        self.config.combine_same_person = checked
        self._sources_changed(sync_config=False)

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
        self._stop_voice()
        super().closeEvent(event)
