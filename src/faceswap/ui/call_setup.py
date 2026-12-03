"""Help → Voice and Camera for Calls…: what is installed (BlackHole, OBS) + install buttons."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from faceswap.core.helper_apps import BLACKHOLE, OBS
from faceswap.core.model_catalog import human_size

CALL_SETUP_TEXT = """One-time setup for video calls (Zoom, Meet, WhatsApp Web, Discord…)

Camera: OBS Studio (free) gives the "OBS Virtual Camera".
  1. Install OBS Studio (button above, or obsproject.com).
  2. Open OBS once, click "Start Virtual Camera", allow the extension in System Settings →
     General → Login Items & Extensions → Camera Extensions, then quit OBS.
  3. Here: tick "Virtual camera". In the call app pick "OBS Virtual Camera".

Voice: BlackHole 2ch (free) gives a virtual microphone.
  1. Install BlackHole (button above; macOS asks for your password).
  2. Here: tick "Change voice", set Pitch / Timbre ("Test" lets you hear yourself) and keep
     "Call in: Safari / FaceTime" (switch to "Chrome, Zoom, Discord" only if you call from
     there and the other side does not hear you).
  3. In the call app pick "BlackHole 2ch" as the microphone.
  4. Safari / FaceTime: during the call open Control Center → Mic Mode → Standard
     (Voice Isolation does not work with a virtual microphone). Once per app.

WhatsApp: call from web.whatsapp.com in Chrome (the Mac app shows black video).
Use only your own face and voice, or those of people who agreed."""

INSTALLED = "✓ installed"
MISSING = "✗ not installed"


class CallSetupDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None,
        *,
        blackhole_installed: Callable[[], bool],
        obs_installed: Callable[[], bool],
        install_blackhole: Callable[[], object],
        install_obs: Callable[[], object],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Voice and camera for calls")
        self._checks = (blackhole_installed, obs_installed)
        grid = QGridLayout()
        self.status_labels: list[QLabel] = []
        self.install_buttons: list[QPushButton] = []
        rows = (
            ("Virtual microphone — BlackHole 2ch", BLACKHOLE.size, install_blackhole),
            ("Virtual camera — OBS Studio", OBS.size, install_obs),
        )
        for row, (title, size, install) in enumerate(rows):
            status = QLabel()
            button = QPushButton(f"Install… ({human_size(size)})")
            button.clicked.connect(lambda _=False, fn=install: self._install(fn))
            grid.addWidget(QLabel(f"<b>{title}</b>"), row, 0)
            grid.addWidget(status, row, 1)
            grid.addWidget(button, row, 2)
            self.status_labels.append(status)
            self.install_buttons.append(button)
        text = QLabel(CALL_SETUP_TEXT)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(grid)
        layout.addWidget(text)
        layout.addWidget(buttons)
        self.refresh()

    def refresh(self) -> None:
        for check, label, button in zip(
            self._checks, self.status_labels, self.install_buttons, strict=True
        ):
            installed = check()
            label.setText(INSTALLED if installed else MISSING)
            button.setVisible(not installed)

    def _install(self, install: Callable[[], object]) -> None:
        install()
        self.refresh()
