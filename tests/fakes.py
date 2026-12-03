"""Test doubles: a fake camera implementing the VideoSource protocol."""

from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np


class FakeCamera:
    """Delivers numbered frames at `fps`. Frame k has every pixel's blue channel == k % 256."""

    def __init__(
        self,
        width: int = 64,
        height: int = 48,
        fps: float = 200.0,
        *,
        opened: bool = True,
        fail_after: int | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.opened = opened
        self.fail_after = fail_after  # read() returns (False, None) after this many frames
        self.frames_read = 0
        self.released = threading.Event()
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, Any]:
        time.sleep(1.0 / self.fps)
        if self.fail_after is not None and self.frames_read >= self.fail_after:
            return False, None
        self.frames_read += 1
        frame = np.zeros((self.height, self.width, 3), np.uint8)
        frame[..., 0] = self.frames_read % 256
        return True, frame

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return self.fps
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        return 0.0

    def release(self) -> None:
        self.released.set()


def wait_until(predicate: Any, timeout_s: float = 3.0, step_s: float = 0.005) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_s)
    return bool(predicate())
