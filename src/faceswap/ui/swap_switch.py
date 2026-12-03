"""Two-segment switch [ Original | Swapped ]: the highlighted half is what the output shows now.

Replaces a single toggle button whose label read like an action although it showed the state.
Mimics the bits of QAbstractButton the window uses: isChecked / setChecked / toggle / toggled
(checked = Swapped).
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from faceswap.ui.theme import swap_switch_style


class SwapSwitch(QWidget):
    toggled = Signal(bool)  # True = Swapped

    def __init__(self, checked: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._checked = checked
        self.original_button = QPushButton("Original")
        self.original_button.setObjectName("original")
        self.original_button.setToolTip("Show the real camera picture (key 0 toggles)")
        self.swapped_button = QPushButton("Swapped")
        self.swapped_button.setObjectName("swapped")
        self.swapped_button.setToolTip("Replace your face with the selected one (key 0 toggles)")
        for button, value in ((self.original_button, False), (self.swapped_button, True)):
            button.setCheckable(True)
            button.clicked.connect(lambda _=False, v=value: self.setChecked(v))
        self.setStyleSheet(swap_switch_style(dark=True))  # the window re-styles on theme change

        segments = QHBoxLayout()
        segments.setSpacing(0)
        segments.addWidget(self.original_button)
        segments.addWidget(self.swapped_button)
        hint = QLabel("key 0")
        hint.setStyleSheet("color: #888; font-size: 11px;")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        root.addStretch(1)
        root.addLayout(segments)
        root.addWidget(hint, alignment=Qt.AlignmentFlag.AlignHCenter)
        root.addStretch(1)
        self._sync()

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, checked: bool) -> None:
        changed = checked != self._checked
        self._checked = checked
        self._sync()  # also undoes Qt un-checking an already checked half on click
        if changed and not self.signalsBlocked():
            self.toggled.emit(checked)

    def toggle(self) -> None:
        self.setChecked(not self._checked)

    def _sync(self) -> None:
        self.original_button.setChecked(not self._checked)
        self.swapped_button.setChecked(self._checked)
