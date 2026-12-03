"""Ask before downloading models and show progress (DECISIONS D32). The download itself is
core.model_catalog.install_all, run in a background thread; nothing starts without a click."""

from __future__ import annotations

import html
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QMessageBox, QProgressDialog, QWidget

from faceswap.core.errors import FaceSwapError
from faceswap.core.model_catalog import DownloadCancelled, ModelSpec, human_size, install_all

Installer = Callable[..., None]  # install_all-compatible


def confirm_download(parent: QWidget | None, specs: Sequence[ModelSpec], reason: str) -> bool:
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
    box.setWindowTitle("Download models?")
    box.setTextFormat(Qt.TextFormat.RichText)
    box.setText(
        f"{html.escape(reason)}<ul>{rows}</ul>Total: <b>{total}</b>. Files are verified "
        "(SHA256) and saved to the models folder. Use only your own face or faces of people "
        "who agreed; these models are for non-commercial use."
    )
    download = box.addButton(f"Download {total}", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Not now", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(download)
    box.exec()
    return box.clickedButton() is download


class _Signals(QObject):
    progress = Signal(str, int, int)  # file name, bytes done, bytes total
    finished = Signal(str)  # "" = ok, "\0" = cancelled, else error message


CANCELLED = "\0"


def download_models(
    parent: QWidget | None,
    specs: Sequence[ModelSpec],
    models_dir: Path,
    installer: Installer = install_all,
) -> bool:
    """Download with a modal progress dialog. True when everything was installed."""
    cancel = threading.Event()
    signals = _Signals()
    dialog = QProgressDialog("Connecting…", "Cancel", 0, 1000, parent)
    dialog.setWindowTitle("Downloading models")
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
