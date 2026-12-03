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
    """generate() returns an all-white crop (so the face area turns white); latent = embedding."""

    name = "fake"
    crop_size = 128

    def __init__(self) -> None:
        self.latents: list[Any] = []
        self.generated = 0

    def align(self, frame: Any, kps: Any) -> Any:
        from faceswap.core.align import align_face

        return align_face(frame, kps, self.crop_size)

    def source_latent(self, embedding: Any) -> Any:
        latent = np.asarray(embedding, np.float32).reshape(1, -1)
        self.latents.append(latent)
        return latent

    def generate(self, aligned: Any, latent: Any) -> Any:
        self.generated += 1
        return np.full_like(aligned, 255)


class FakeEmbedder:
    def embed(self, image: Any, kps: Any) -> Any:
        v = np.ones(512, np.float32)
        return v / np.linalg.norm(v)


class BlobDetector:
    """Detects white squares drawn by `draw_face` (in whatever image/ROI view it is given), so
    ROI-based detection can be tested with real coordinates. Records input sizes."""

    def __init__(self) -> None:
        self.input_shapes: list[tuple[int, int]] = []

    def detect(self, image: Any) -> list[Any]:
        from faceswap.core.detector import DetectedFace

        self.input_shapes.append(image.shape[:2])
        mask = np.ascontiguousarray(image[..., 0] > 200, dtype=np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        faces = []
        for x0, y0, w, h, _area in stats[1:n]:
            if w < 8 or h < 8:
                continue  # barely visible at the ROI edge: ignore like a real detector
            x1, y1 = x0 + w, y0 + h
            kps = np.array(
                [[0.3, 0.35], [0.7, 0.35], [0.5, 0.55], [0.35, 0.75], [0.65, 0.75]], np.float32
            ) * [w, h] + [x0, y0]
            bbox = np.array([x0, y0, x1, y1], np.float32)
            faces.append(DetectedFace(bbox=bbox, kps=kps.astype(np.float32), score=0.9))
        return faces


def draw_face(image: Any, x: int, y: int, size: int = 60) -> None:
    image[y : y + size, x : x + size] = 255
