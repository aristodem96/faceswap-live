"""Light / dark appearance (M10, DECISIONS D43).

Qt 6.8+ can ask macOS for the app's color scheme (`QStyleHints.setColorScheme`): with "dark"
the native style draws every widget, menu and dialog exactly like macOS Dark Mode, whatever the
system setting is. "system" follows System Settings → Appearance. Our few custom-styled buttons
pick their colors from `is_dark(theme)`.

The dark look has a light "electric blue" accent: a glowing line under the controls, a thin
blue frame around the video and blue outlines on the secondary buttons. Native controls
(combos, checkboxes, sliders) are left to macOS.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QGuiApplication, QLinearGradient, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

THEMES: tuple[tuple[str, str], ...] = (
    ("dark", "Dark"),
    ("light", "Light"),
    ("system", "Match System"),
)
DEFAULT_THEME = "dark"

ELECTRIC_BLUE = "#2ea8ff"
DARK_WINDOW = "#15171c"  # a touch deeper and cooler than the stock macOS dark gray


def apply_theme(theme: str) -> None:
    """Set the app color scheme; unknown values fall back to the default (dark)."""
    hints = QGuiApplication.styleHints()
    if theme == "system":
        hints.unsetColorScheme()
    elif theme == "light":
        hints.setColorScheme(Qt.ColorScheme.Light)
    else:
        hints.setColorScheme(Qt.ColorScheme.Dark)


def is_dark(theme: str) -> bool:
    """Whether `theme` looks dark now ("system" asks macOS; unknown values mean dark)."""
    if theme == "system":
        return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    return theme != "light"


# Start: green / red in the light theme; electric blue / red in the dark one.
_START = """
QPushButton#start {{ padding: 6px 22px; border-radius: 8px; border: {border}; font-weight: bold;
                    font-size: 14px; color: white; background: {bg}; }}
QPushButton#start:hover {{ background: {hover}; }}
QPushButton#start:pressed {{ background: {pressed}; }}
QPushButton#start[running="true"] {{ background: #b23b3b; border: none; }}
QPushButton#start[running="true"]:hover {{ background: #c74545; }}
QPushButton#start[running="true"]:pressed {{ background: #8f2f2f; }}
QPushButton#start:disabled {{ background: {dis_bg}; color: {dis_text}; border: none; }}
"""

# Record (turns red with a timer while recording) and Recordings, plus in the dark theme every
# other push/tool button: dark fill, dimmed electric-blue outline that lights up on hover.
_BUTTONS = """
{generic} {{
    padding: {pad}; border-radius: 8px; font-size: 14px;
    color: {text}; background: {base}; border: 1px solid {border}; }}
{generic_hover} {{ background: {hover}; border-color: {border_hover}; }}
{generic_pressed} {{ background: {pressed}; }}
{generic_disabled} {{ color: {dis_text}; background: {dis_bg}; border: 1px solid {dis_border}; }}
QPushButton#record {{ font-weight: bold; min-width: 92px; padding: 6px 16px; }}
QPushButton#recordings {{ padding: 6px 16px; }}
QPushButton#record[recording="true"] {{ color: white; background: #b23b3b; border: none; }}
QPushButton#record[recording="true"]:hover {{ background: #c74545; }}
QPushButton#record[recording="true"]:pressed {{ background: #8f2f2f; }}
QPushButton#recordings::menu-indicator {{ image: none; width: 0px; }}
"""


def _selectors(names: tuple[str, ...], state: str = "") -> str:
    return ", ".join(f"{name}{state}" for name in names)


def window_style(dark: bool) -> str:
    """Style sheet for the main window (inherited by its children and message boxes)."""
    if dark:
        names: tuple[str, ...] = ("QPushButton", "QToolButton")
        start = _START.format(
            border=f"1px solid {ELECTRIC_BLUE}", bg="#1677c9", hover="#1f8ae6",
            pressed="#115fa3", dis_bg="#262a31", dis_text="#5f6670",
        )  # fmt: skip
        colors = {
            "pad": "5px 12px", "text": "#eef4ff", "base": "#22262e", "hover": "#2a3140",
            "pressed": "#1a1d23", "border": "#2b6fae", "border_hover": ELECTRIC_BLUE,
            "dis_bg": "#1c1f25", "dis_text": "#5f6670", "dis_border": "#2a2e35",
        }  # fmt: skip
        window = (
            f"QMainWindow, QStatusBar {{ background: {DARK_WINDOW}; }}"
            "QStatusBar { border-top: 1px solid #1f2a3a; }"
        )
    else:
        names = ("QPushButton#record", "QPushButton#recordings")  # others stay native
        start = _START.format(
            border="none", bg="#2e7d4f", hover="#379660", pressed="#25663f",
            dis_bg="#cfcfcf", dis_text="#888888",
        )  # fmt: skip
        colors = {
            "pad": "6px 16px", "text": "#333333", "base": "#ffffff", "hover": "#f4f4f4",
            "pressed": "#e6e6e6", "border": "#c8c8c8", "border_hover": "#b0b0b0",
            "dis_bg": "#eeeeee", "dis_text": "#999999", "dis_border": "#dddddd",
        }  # fmt: skip
        window = ""
    buttons = _BUTTONS.format(
        generic=_selectors(names),
        generic_hover=_selectors(names, ":hover"),
        generic_pressed=_selectors(names, ":pressed"),
        generic_disabled=_selectors(names, ":disabled"),
        **colors,
    )
    return window + buttons + start


def swap_switch_style(dark: bool) -> str:
    """[ Original | Swapped ]: the active half is filled (electric blue / green for Swapped)."""
    on = "#1677c9" if dark else "#2e7d4f"
    edge = "#2b6fae" if dark else "#777777"
    off_bg = "#22262e" if dark else "#3a3a3a"
    return f"""
QPushButton {{ padding: 5px 14px; border: 1px solid {edge}; background: {off_bg}; color: #ccc;
              border-radius: 0px; }}
QPushButton#original, QPushButton#swapped {{ min-width: 64px; }}
QPushButton#original {{ border-top-left-radius: 6px; border-bottom-left-radius: 6px; }}
QPushButton#swapped {{ border-top-right-radius: 6px; border-bottom-right-radius: 6px;
                      border-left: none; }}
QPushButton#original:checked {{ background: #4a4f58; color: white; font-weight: bold; }}
QPushButton#swapped:checked {{ background: {on}; color: white; font-weight: bold; }}
QPushButton:disabled {{ color: #777; background: #2c2c2c; }}
"""


class GlowLine(QWidget):
    """A thin horizontal line, electric blue with a soft glow that fades out to both ends.
    Invisible in the light theme."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(7)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.dark = True

    def sizeHint(self) -> QSize:
        return QSize(400, 7)

    def set_dark(self, dark: bool) -> None:
        self.dark = dark
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        if not self.dark:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        y = self.height() / 2
        for width, alpha in ((7.0, 28), (3.0, 70), (1.0, 255)):  # glow → core
            gradient = QLinearGradient(QPointF(0, y), QPointF(self.width(), y))
            color = QColor(ELECTRIC_BLUE)
            edge = QColor(color)
            edge.setAlpha(0)
            color.setAlpha(alpha)
            gradient.setColorAt(0.0, edge)
            gradient.setColorAt(0.2, color)
            gradient.setColorAt(0.8, color)
            gradient.setColorAt(1.0, edge)
            pen = QPen(gradient, width)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)
            painter.drawLine(QPointF(0, y), QPointF(self.width(), y))
