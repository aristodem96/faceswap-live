"""Video preview widget: draws a BGR frame (aspect-fit, no color conversion) plus text overlay."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget


class VideoWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 180)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        # QImage only wraps the numpy buffer, so the array must stay referenced while shown.
        self._frame: NDArray[np.uint8] | None = None
        self._image: QImage | None = None
        self._overlay: list[str] = []
        self._placeholder = "Press Start"
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setPointSize(12)
        font.setWeight(QFont.Weight.DemiBold)
        self._font = font

    def sizeHint(self) -> QSize:
        return QSize(960, 540)

    def set_frame(self, frame: NDArray[np.uint8]) -> None:
        frame = np.ascontiguousarray(frame)  # no-op for camera frames
        h, w = frame.shape[:2]
        self._frame = frame
        self._image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888)
        self.update()

    def set_overlay(self, lines: list[str]) -> None:
        self._overlay = lines

    def clear(self, placeholder: str = "Press Start") -> None:
        self._frame = None
        self._image = None
        self._overlay = []
        self._placeholder = placeholder
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0))
        if self._image is None:
            painter.setPen(QColor(160, 160, 160))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self._fit_rect(self._image.size()), self._image)
        if self._overlay:
            self._draw_overlay(painter)

    def _fit_rect(self, image_size: QSize) -> QRect:
        scaled = image_size.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        top_left = QPoint(
            (self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2
        )
        return QRect(top_left, scaled)

    def _draw_overlay(self, painter: QPainter) -> None:
        painter.setFont(self._font)
        metrics = painter.fontMetrics()
        line_h = metrics.height()
        width = max(metrics.horizontalAdvance(line) for line in self._overlay)
        box = QRect(8, 8, width + 16, line_h * len(self._overlay) + 12)
        painter.fillRect(box, QColor(0, 0, 0, 150))
        painter.setPen(QColor(120, 255, 120))
        for i, line in enumerate(self._overlay):
            painter.drawText(box.left() + 8, box.top() + 6 + metrics.ascent() + i * line_h, line)
