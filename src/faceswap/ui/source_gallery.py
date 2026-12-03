"""Horizontal strip of source-face thumbnails (M6). Display only: the window owns the model
(core.source_gallery.SourceGallery) and calls `show_sources` after every change."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QKeyEvent, QPixmap
from PySide6.QtWidgets import QListView, QListWidget, QListWidgetItem, QWidget

from faceswap.core.source_faces import SourceFace
from faceswap.core.source_gallery import HOTKEY_SLOTS

THUMB_PX = 56


def thumbnail_pixmap(thumb: NDArray[np.uint8]) -> QPixmap:
    image = QImage(
        thumb.data, thumb.shape[1], thumb.shape[0], thumb.strides[0], QImage.Format.Format_BGR888
    ).copy()  # own the pixels: the numpy buffer is not kept alive by QPixmap
    return QPixmap.fromImage(image)


class SourceGalleryWidget(QListWidget):
    """Click selects a face (`face_selected`), Delete/Backspace asks to remove it."""

    face_selected = Signal(int)
    remove_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setMovement(QListView.Movement.Static)
        self.setIconSize(QSize(THUMB_PX, THUMB_PX))
        self.setSpacing(2)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedHeight(THUMB_PX + 44)
        self.setMinimumWidth(THUMB_PX * 3)
        self.setToolTip("Source faces: click or press 1-9 to switch, Delete to remove")
        self.itemClicked.connect(lambda item: self.face_selected.emit(self.row(item)))

    def show_sources(self, sources: Sequence[SourceFace], selected: int | None) -> None:
        self.blockSignals(True)
        self.clear()
        for i, source in enumerate(sources):
            label = str(i + 1) if i < HOTKEY_SLOTS else ""
            item = QListWidgetItem(QIcon(thumbnail_pixmap(source.thumbnail)), label)
            item.setToolTip(f"{source.path.name}" + (f"  (key {i + 1})" if label else ""))
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
            self.addItem(item)
        if selected is not None:
            self.setCurrentRow(selected)
            self.scrollToItem(self.item(selected))
        self.blockSignals(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.currentRow() >= 0:
            self.remove_requested.emit(self.currentRow())
            return
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            super().keyPressEvent(event)
            if self.currentRow() >= 0:
                self.face_selected.emit(self.currentRow())
            return
        super().keyPressEvent(event)
