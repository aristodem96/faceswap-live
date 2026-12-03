"""Video preview widget: draws a BGR frame (aspect-fit, no color conversion) plus text overlay."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from faceswap.core.detector import DetectedFace

# Landmark colors: left eye, right eye, nose, left mouth corner, right mouth corner.
KPS_COLORS = (
    QColor(0, 160, 255),
    QColor(0, 160, 255),
    QColor(255, 220, 0),
    QColor(255, 60, 60),
    QColor(255, 60, 60),
)


class VideoWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 180)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        # QImage only wraps the numpy buffer, so the array must stay referenced while shown.
        self._frame: NDArray[np.uint8] | None = None
        self._image: QImage | None = None
        self._overlay: list[str] = []
        self._faces: tuple[DetectedFace, ...] = ()
        self._placeholder = "Press Start"
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setPointSize(12)
        font.setWeight(QFont.Weight.DemiBold)
        self._font = font
        self._frame_color: QColor | None = None  # thin accent frame around the widget

    def set_frame_color(self, color: QColor | None) -> None:
        self._frame_color = color
        self.update()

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

    def set_faces(self, faces: tuple[DetectedFace, ...]) -> None:
        """Faces in frame pixel coordinates; drawn on the next repaint (preview only)."""
        self._faces = faces

    def clear(self, placeholder: str = "Press Start") -> None:
        self._frame = None
        self._image = None
        self._overlay = []
        self._faces = ()
        self._placeholder = placeholder
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0))
        if self._image is None:
            painter.setPen(QColor(160, 160, 160))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
        else:
            self._draw_image(painter)
        if self._frame_color is not None:
            self._draw_frame(painter, self._frame_color)

    def _draw_frame(self, painter: QPainter, color: QColor) -> None:
        """1 px line with a faint inner glow, drawn over the picture edge."""
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for inset, alpha in ((2, 30), (1, 80), (0, 200)):
            c = QColor(color)
            c.setAlpha(alpha)
            painter.setPen(QPen(c, 1))
            painter.drawRect(self.rect().adjusted(inset, inset, -1 - inset, -1 - inset))

    def _draw_image(self, painter: QPainter) -> None:
        assert self._image is not None
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        target = self._fit_rect(self._image.size())
        painter.drawImage(target, self._image)
        if self._faces:
            self._draw_faces(painter, target, self._image.width())
        if self._overlay:
            self._draw_overlay(painter)

    def _fit_rect(self, image_size: QSize) -> QRect:
        scaled = image_size.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        top_left = QPoint(
            (self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2
        )
        return QRect(top_left, scaled)

    def _draw_faces(self, painter: QPainter, target: QRect, image_width: int) -> None:
        scale = target.width() / image_width
        ox, oy = target.left(), target.top()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(self._font)
        for face in self._faces:
            x1, y1, x2, y2 = (float(v) for v in face.bbox)
            rect = QRectF(ox + x1 * scale, oy + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale)
            painter.setPen(QPen(QColor(0, 255, 120), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            track = getattr(face, "track_id", None)
            label = f"#{track} {face.score:.2f}" if track is not None else f"{face.score:.2f}"
            painter.drawText(rect.topLeft() + QPointF(2, -4), label)
            painter.setPen(Qt.PenStyle.NoPen)
            for (x, y), color in zip(face.kps, KPS_COLORS, strict=False):
                painter.setBrush(color)
                painter.drawEllipse(QPointF(ox + float(x) * scale, oy + float(y) * scale), 3.0, 3.0)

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
