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


class FakeDetector:
    """Returns one face centered in the frame; optionally slow."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls = 0

    def detect(self, image: Any) -> list[Any]:
        from faceswap.core.detector import DetectedFace

        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        h, w = image.shape[:2]
        bbox = np.array([w * 0.25, h * 0.25, w * 0.75, h * 0.75], np.float32)
        kps = np.array(
            [
                [w * 0.4, h * 0.4],
                [w * 0.6, h * 0.4],
                [w * 0.5, h * 0.5],
                [w * 0.42, h * 0.6],
                [w * 0.58, h * 0.6],
            ],
            np.float32,
        )
        return [DetectedFace(bbox=bbox, kps=kps, score=0.99)]


class FakeSwapper:
    """Paints a white 9x9 square at the nose landmark; latent = embedding."""

    def __init__(self) -> None:
        self.latents: list[Any] = []

    def source_latent(self, embedding: Any) -> Any:
        latent = np.asarray(embedding, np.float32).reshape(1, -1)
        self.latents.append(latent)
        return latent

    def swap(self, frame: Any, kps: Any, latent: Any) -> None:
        x, y = (int(v) for v in kps[2])
        frame[max(y - 4, 0) : y + 5, max(x - 4, 0) : x + 5] = 255


class FakeEmbedder:
    def embed(self, image: Any, kps: Any) -> Any:
        v = np.ones(512, np.float32)
        return v / np.linalg.norm(v)
