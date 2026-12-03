"""Ask before downloading models and show progress (DECISIONS D32). The download itself is
core.model_catalog.install_all, run in a background thread; nothing starts without a click.

`ModelChooser` lists every missing model with a checkbox (file, size, what it is for, source,
license); only what the user ticks is downloaded (D49)."""

from __future__ import annotations

import html
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from faceswap.core.errors import FaceSwapError
from faceswap.core.model_catalog import (
    DownloadCancelled,
    DownloadChoice,
    ModelSpec,
    download_choices,
    human_size,
    install_all,
    selection_problem,
)

Installer = Callable[..., None]  # install_all-compatible


def confirm_download(
    parent: QWidget | None,
    specs: Sequence[ModelSpec],
    reason: str,
    *,
    title: str = "Download models?",
    note: str = "",
    action: str = "Download",
) -> bool:
    """Show what would be downloaded (file, source, size, license); True if the user agrees."""
    rows = "".join(
        f"<li><b>{html.escape(s.filename)}</b> — {human_size(s.size)}<br>"
        f"{html.escape(s.description)}<br>"
        f"<small>From: {html.escape(s.url)}<br>License: {html.escape(s.license)}</small></li>"
        for s in specs
    )
    total = human_size(sum(s.size for s in specs))
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(title)
    box.setTextFormat(Qt.TextFormat.RichText)
    note = note or (
        "Files are verified (SHA256) and saved to the models folder. Use only your own face or "
        "faces of people who agreed; these models are for non-commercial use."
    )
    box.setText(f"{html.escape(reason)}<ul>{rows}</ul>Total: <b>{total}</b>. {html.escape(note)}")
    download = box.addButton(f"{action} {total}", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Not now", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(download)
    box.exec()
    return box.clickedButton() is download


GROUP_TITLES = (
    ("required", "Required"),
    ("swap", "Face swap model (at least one)"),
    ("optional", "Optional extras (can also be downloaded later from their menus)"),
)
TIP = (
    "Tip: for calls, the ★ recommended set is enough: face detector + HyperSwap 1a + Hands in "
    "front. Enhancers are slow and mostly useful for recordings."
)
CONSENT_NOTE = (
    "Files are verified (SHA256) and saved to the models folder. Use only your own face or faces "
    "of people who agreed; these models are for non-commercial use."
)


class ModelChooser(QDialog):
    """Missing models with checkboxes; the Download button covers only the ticked ones."""

    def __init__(
        self,
        parent: QWidget | None,
        choices: Sequence[DownloadChoice],
        models_dir: Path,
        reason: str,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Download models")
        self.setMinimumWidth(560)
        self._choices = list(choices)
        self._models_dir = models_dir
        self.boxes: dict[str, QCheckBox] = {}

        intro = QLabel(reason)
        intro.setWordWrap(True)
        tip = QLabel(TIP)
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #8a93a3;")
        content = QWidget()
        items = QVBoxLayout(content)
        for group, title in GROUP_TITLES:
            in_group = [c for c in self._choices if c.group == group]
            if not in_group:
                continue
            header = QLabel(f"<b>{html.escape(title)}</b>")
            items.addSpacing(6)
            items.addWidget(header)
            for choice in in_group:
                spec = choice.spec
                star = "★ " if spec.recommended else ""
                box = QCheckBox(f"{star}{spec.title or spec.name} — {human_size(spec.size)}")
                box.setChecked(choice.checked)
                box.setEnabled(not choice.locked)
                if choice.locked:
                    box.setToolTip("The app cannot work without it")
                box.toggled.connect(self._update)
                badge = "<b>Recommended.</b> " if spec.recommended else ""
                detail = QLabel(
                    f"{badge}{html.escape(spec.advice or spec.description)}<br><small>"
                    f"File: {html.escape(spec.filename)} · License: {html.escape(spec.license)}"
                    f"<br>From: {html.escape(spec.url)}</small>"
                )
                detail.setWordWrap(True)
                detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                detail.setContentsMargins(24, 0, 0, 4)
                items.addWidget(box)
                items.addWidget(detail)
                self.boxes[spec.name] = box
        items.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        scroll.setMinimumHeight(320)

        self.problem = QLabel()
        self.problem.setStyleSheet("color: #e0a040;")
        note = QLabel(CONSENT_NOTE)
        note.setWordWrap(True)
        buttons = QDialogButtonBox()
        self.download_button: QPushButton = buttons.addButton(
            "Download", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.addButton("Not now", QDialogButtonBox.ButtonRole.RejectRole)
        recommended = buttons.addButton("Tick recommended", QDialogButtonBox.ButtonRole.ResetRole)
        recommended.clicked.connect(self.tick_recommended)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(tip)
        layout.addWidget(scroll, stretch=1)
        layout.addWidget(self.problem)
        layout.addWidget(note)
        layout.addWidget(buttons)
        self._update()

    def tick_recommended(self) -> None:
        for choice in self._choices:
            if choice.spec.recommended:
                self.boxes[choice.spec.name].setChecked(True)

    def selected(self) -> list[ModelSpec]:
        return [c.spec for c in self._choices if self.boxes[c.spec.name].isChecked()]

    def _update(self) -> None:
        specs = self.selected()
        problem = selection_problem(self._models_dir, (s.name for s in specs))
        self.problem.setText(problem)
        self.problem.setVisible(bool(problem))
        total = sum(s.size for s in specs)
        self.download_button.setText(f"Download {human_size(total)}" if specs else "Download")
        self.download_button.setEnabled(bool(specs) and not problem)


def choose_downloads(
    parent: QWidget | None, models_dir: Path, reason: str
) -> list[ModelSpec] | None:
    """Let the user tick missing models. None = "Not now" (or nothing missing)."""
    choices = download_choices(models_dir)
    if not choices:
        QMessageBox.information(parent, "Download models", "All models are already downloaded.")
        return None
    dialog = ModelChooser(parent, choices, models_dir, reason)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.selected() or None


class _Signals(QObject):
    progress = Signal(str, int, int)  # file name, bytes done, bytes total
    finished = Signal(str)  # "" = ok, "\0" = cancelled, else error message


CANCELLED = "\0"


def download_models(
    parent: QWidget | None,
    specs: Sequence[ModelSpec],
    models_dir: Path,
    installer: Installer = install_all,
    *,
    title: str = "Downloading models",
) -> bool:
    """Download with a modal progress dialog. True when everything was installed."""
    cancel = threading.Event()
    signals = _Signals()
    dialog = QProgressDialog("Connecting…", "Cancel", 0, 1000, parent)
    dialog.setWindowTitle(title)
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setMinimumDuration(0)
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)
    dialog.setMinimumWidth(420)
    outcome: list[str] = []
    names = [s.filename for s in specs]

    def on_progress(name: str, done: int, total: int) -> None:
        step = f"({names.index(name) + 1}/{len(names)}) " if name in names else ""
        text = f"{step}{name}: {human_size(done)} of {human_size(total)}"
        if done >= total:
            text += " — installing…"
        dialog.setLabelText(text)
        dialog.setValue(int(done * 1000 / total) if total else 0)

    def on_finished(message: str) -> None:
        outcome.append(message)
        dialog.done(0)

    signals.progress.connect(on_progress)
    signals.finished.connect(on_finished)
    dialog.canceled.connect(cancel.set)

    def work() -> None:
        try:
            installer(
                specs,
                models_dir,
                lambda spec, done, total: signals.progress.emit(spec.filename, done, total),
                cancel,
            )
            signals.finished.emit("")
        except DownloadCancelled:
            signals.finished.emit(CANCELLED)
        except FaceSwapError as exc:
            signals.finished.emit(str(exc))
        except Exception as exc:  # unexpected: still close the dialog and report
            signals.finished.emit(f"Unexpected error: {exc}")

    thread = threading.Thread(target=work, name="download-models", daemon=True)
    thread.start()
    dialog.exec()
    if not outcome:  # closed via Cancel before the worker reported: let it clean up
        cancel.set()
        thread.join(10)
    message = outcome[0] if outcome else CANCELLED
    if message and message != CANCELLED:
        QMessageBox.warning(parent, "Download failed", message)
    return message == ""
