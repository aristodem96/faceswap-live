"""Combo box items with a small right-aligned hint ("M Pro+ · 16 GB") in the open list (D44).

The closed combo shows only the item text; the hint is drawn by the delegate, so it appears in
the drop-down only. macOS shows item tooltips in combo popups unreliably, hence a visible hint.
"""

from __future__ import annotations

from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QSize, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QComboBox, QStyledItemDelegate, QStyleOptionViewItem, QWidget

HINT_ROLE = Qt.ItemDataRole.UserRole + 1  # str
HINT_WARN_ROLE = Qt.ItemDataRole.UserRole + 2  # bool: this Mac is below the requirement
HINT_COLOR = QColor("#8a93a3")
WARN_COLOR = QColor("#e0a040")
GAP = 24  # px between the item text and the hint
RIGHT_PAD = 10

Index = QModelIndex | QPersistentModelIndex


class HintDelegate(QStyledItemDelegate):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: Index) -> None:
        super().paint(painter, option, index)
        hint = index.data(HINT_ROLE)
        if not hint:
            return
        painter.save()
        font = option.font
        font.setPointSizeF(font.pointSizeF() * 0.85)
        painter.setFont(font)
        painter.setPen(WARN_COLOR if index.data(HINT_WARN_ROLE) else HINT_COLOR)
        rect = option.rect.adjusted(0, 0, -RIGHT_PAD, 0)
        painter.drawText(rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, hint)
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: Index) -> QSize:
        size = super().sizeHint(option, index)
        hint = index.data(HINT_ROLE)
        if hint:
            metrics = option.fontMetrics
            size.setWidth(size.width() + GAP + metrics.horizontalAdvance(hint) + RIGHT_PAD)
        return size


def set_item_hint(combo: QComboBox, index: int, hint: str, warn: bool) -> None:
    combo.setItemData(index, hint, HINT_ROLE)
    combo.setItemData(index, warn, HINT_WARN_ROLE)


class HintComboBox(QComboBox):
    """QComboBox whose open list shows each item's hint and is wide enough for it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setItemDelegate(HintDelegate(self))
        self.view().setTextElideMode(Qt.TextElideMode.ElideNone)

    def showPopup(self) -> None:
        # The popup is as wide as the closed combo unless the view asks for more.
        self.view().setMinimumWidth(self.view().sizeHintForColumn(0) + 2 * RIGHT_PAD)
        super().showPopup()
