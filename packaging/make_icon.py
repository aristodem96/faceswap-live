"""Draws the app icon (dark rounded square, electric-blue swap arrows around a face) and
builds an .icns with macOS `iconutil`. Usage: python packaging/make_icon.py OUT.icns"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath, QPen

BLUE = QColor("#2ea8ff")
SIZES = (16, 32, 64, 128, 256, 512, 1024)


def draw(size: int) -> QImage:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 1024.0
    # macOS icon grid: 824 px rounded square centred in 1024.
    body = QRectF(100 * s, 100 * s, 824 * s, 824 * s)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#15171c"))
    p.drawRoundedRect(body, 185 * s, 185 * s)
    p.setPen(QPen(QColor("#2b6fae"), 6 * s))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(body.adjusted(3 * s, 3 * s, -3 * s, -3 * s), 182 * s, 182 * s)

    def glow(path: QPainterPath, widths: tuple[tuple[float, int], ...]) -> None:
        p.setBrush(Qt.BrushStyle.NoBrush)
        for width, alpha in widths:
            color = QColor(BLUE)
            color.setAlpha(alpha)
            pen = QPen(color, width * s)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawPath(path)

    # A person: head and shoulders.
    person = QPainterPath()
    person.addEllipse(QPointF(512 * s, 430 * s), 105 * s, 115 * s)
    shoulders = QPainterPath()
    shoulders.moveTo(330 * s, 700 * s)
    shoulders.cubicTo(330 * s, 590 * s, 410 * s, 565 * s, 512 * s, 565 * s)
    shoulders.cubicTo(614 * s, 565 * s, 694 * s, 590 * s, 694 * s, 700 * s)
    person.addPath(shoulders)
    glow(person, ((56, 30), (32, 70), (18, 255)))

    # Swap arrows: two arcs on a circle around the person, heads at the clockwise ends.
    cx, cy, r = 512.0, 512.0, 300.0
    for start in (40, 220):
        arc = QPainterPath()
        rect = QRectF((cx - r) * s, (cy - r) * s, 2 * r * s, 2 * r * s)
        arc.arcMoveTo(rect, start + 100)
        arc.arcTo(rect, start + 100, -100)
        glow(arc, ((44, 40), (20, 255)))
        a = math.radians(start)
        px, py = cx + r * math.cos(a), cy - r * math.sin(a)
        tx, ty = math.sin(a), math.cos(a)  # clockwise tangent (screen coords)
        nx, ny = math.cos(a), -math.sin(a)  # radial
        head = QPainterPath()
        head.moveTo((px + tx * 70) * s, (py + ty * 70) * s)
        head.lineTo((px + nx * 42 - tx * 10) * s, (py + ny * 42 - ty * 10) * s)
        head.lineTo((px - nx * 42 - tx * 10) * s, (py - ny * 42 - ty * 10) * s)
        head.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(BLUE)
        p.drawPath(head)
    p.end()
    return image


def main(out: Path) -> None:
    _app = QGuiApplication.instance() or QGuiApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "icon.iconset"
        iconset.mkdir()
        for size in SIZES[:-1]:
            draw(size).save(str(iconset / f"icon_{size}x{size}.png"))
            draw(size * 2).save(str(iconset / f"icon_{size}x{size}@2x.png"))
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out)], check=True)
    draw(512).save(str(out.with_suffix(".png")))  # preview


if __name__ == "__main__":
    main(Path(sys.argv[1]))
