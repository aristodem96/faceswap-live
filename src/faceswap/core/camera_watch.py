"""Slow-camera watch (M16, DECISIONS D60): notice when the camera itself limits the FPS.

In a dim room macOS lengthens the exposure of the built-in camera and it delivers ~15 fps
instead of 30, whatever the swap could do: the overlay then shows Camera = Process = 15-17 fps.
The window offers a hint ("add light") once; this class only decides when. No Qt.
"""

from __future__ import annotations

SLOW_FPS = 22.0  # below this the camera counts as slow…
PROMISED_FPS = 25.0  # …if its format promised at least this much (0 = unknown → assumed 30)
HOLD_S = 8.0  # …continuously for this long (not a short dip while the exposure adapts)


class SlowCameraWatch:
    """`update()` returns True once, when the camera has been slow for `HOLD_S` seconds."""

    def __init__(self, hold_s: float = HOLD_S) -> None:
        self.hold_s = hold_s
        self._slow_since: float | None = None
        self._fired = False

    def update(self, capture_fps: float, promised_fps: float, now_s: float) -> bool:
        if self._fired:
            return False
        promised = promised_fps if promised_fps > 0 else 30.0
        slow = 0 < capture_fps < SLOW_FPS and promised >= PROMISED_FPS
        if not slow:
            self._slow_since = None
            return False
        if self._slow_since is None:
            self._slow_since = now_s
        if now_s - self._slow_since >= self.hold_s:
            self._fired = True
            return True
        return False
