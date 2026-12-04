"""Add voice… dialog (M15, DECISIONS D54): pick an RVC v2 voice file, name it, confirm consent.

Only collects the choice; the window converts the voice in a worker thread (core.ai_voice).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

CONSENT_TEXT = (
    "This is my own voice, a fictional or synthetic voice I may use, or the voice's owner "
    "agreed that I use it like this."
)
HOW_TO = (
    "Use an <b>RVC v2</b> voice model: a <b>.pth</b> file of about 50-60 MB, or a <b>.zip</b> "
    "with one. If there is an <b>.index</b> file (usually <i>added_….index</i>), add it too: the "
    "voice gets closer to the original. On Hugging Face search for <i>RVC v2</i> and check the "
    "license. Not supported: RVC v1, so-vits-svc, XTTS, training checkpoints (G_…/D_….pth)."
    "<br><br>Never use a real person's voice without their consent: pretending to be someone "
    "in a call can be fraud."
)


@dataclass(frozen=True, slots=True)
class AddVoiceRequest:
    model: Path
    index: Path | None
    name: str
    credit: str
    consent: str


class AddVoiceDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, start_dir: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("Add voice")
        self.setMinimumWidth(560)
        self._start_dir = start_dir
        intro = QLabel(HOW_TO)
        intro.setWordWrap(True)
        self.model_edit = QLineEdit()
        self.model_edit.setPlaceholderText("RVC v2 .pth or .zip")
        self.model_edit.textChanged.connect(self._on_model_changed)
        model_button = QPushButton("Choose…")
        model_button.clicked.connect(self._choose_model)
        self.index_edit = QLineEdit()
        self.index_edit.setPlaceholderText("optional")
        index_button = QPushButton("Choose…")
        index_button.clicked.connect(self._choose_index)
        self.name_edit = QLineEdit()
        self.name_edit.textChanged.connect(self._update_ok)
        self.credit_edit = QLineEdit()
        self.credit_edit.setPlaceholderText(
            "optional: author / license note, shown while the voice is used"
        )
        self.consent_checkbox = QCheckBox(CONSENT_TEXT)
        self.consent_checkbox.setStyleSheet("QCheckBox { font-weight: bold; }")
        self.consent_checkbox.toggled.connect(self._update_ok)

        form = QFormLayout()
        form.addRow("Voice model:", _row(self.model_edit, model_button))
        form.addRow("Index:", _row(self.index_edit, index_button))
        form.addRow("Name:", self.name_edit)
        form.addRow("Credit:", self.credit_edit)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.ok_button = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok_button.setText("Add voice")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(self.consent_checkbox)
        layout.addWidget(self.buttons)
        self._update_ok()

    def request(self) -> AddVoiceRequest:
        index = self.index_edit.text().strip()
        return AddVoiceRequest(
            model=Path(self.model_edit.text().strip()).expanduser(),
            index=Path(index).expanduser() if index else None,
            name=self.name_edit.text().strip(),
            credit=self.credit_edit.text().strip(),
            consent=CONSENT_TEXT if self.consent_checkbox.isChecked() else "",
        )

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Voice model", self._start_dir, "RVC voice (*.pth *.zip)"
        )
        if path:
            self.model_edit.setText(path)

    def _choose_index(self) -> None:
        start = str(Path(self.model_edit.text()).parent) if self.model_edit.text() else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Voice index", start or self._start_dir, "Index (*.index)"
        )
        if path:
            self.index_edit.setText(path)

    def _on_model_changed(self, text: str) -> None:
        path = Path(text.strip())
        if text.strip() and not self.name_edit.isModified():
            stem = path.stem if path.stem.lower() not in {"model", "voice"} else path.parent.name
            self.name_edit.setText(stem.replace("_", " ").strip())
        if text.strip() and not self.index_edit.text() and path.suffix.lower() == ".pth":
            indexes = sorted(
                path.parent.glob("*.index"), key=lambda p: ("added" not in p.name, p.name)
            )
            if indexes:
                self.index_edit.setText(str(indexes[0]))
        self._update_ok()

    def _update_ok(self) -> None:
        model = self.model_edit.text().strip()
        ok = bool(model) and Path(model).expanduser().is_file()
        ok = ok and bool(self.name_edit.text().strip()) and self.consent_checkbox.isChecked()
        self.ok_button.setEnabled(ok)


def _row(edit: QLineEdit, button: QPushButton) -> QWidget:
    widget = QWidget()
    row = QHBoxLayout(widget)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(edit, stretch=1)
    row.addWidget(button)
    return widget


def ask_add_voice(parent: QWidget | None, start_dir: str = "") -> AddVoiceRequest | None:
    dialog = AddVoiceDialog(parent, start_dir)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.request()
