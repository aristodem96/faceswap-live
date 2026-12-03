"""Typed exceptions raised by the core; the UI turns them into human-readable messages."""

from __future__ import annotations

CAMERA_PERMISSION_HINT = (
    "If this keeps happening, macOS may be blocking camera access for the app you launched "
    "FaceSwap Live from (Terminal, iTerm, PyCharm…): System Settings → Privacy & Security → "
    "Camera → enable that app, then restart it."
)


class FaceSwapError(Exception):
    """Base class for all expected, user-facing errors."""


class CameraError(FaceSwapError):
    """Camera cannot be opened or stopped delivering frames."""
