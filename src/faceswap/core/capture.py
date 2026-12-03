"""Camera capture thread: reads frames continuously and publishes the newest one to a slot."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from faceswap.core.errors import CAMERA_PERMISSION_HINT, CameraError
from faceswap.core.frame_slot import LatestSlot, SlotClosedError
from faceswap.utils.fps import FpsMeter

logger = logging.getLogger(__name__)

Frame = NDArray[np.uint8]  # (H, W, 3) BGR, C-contiguous


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    seq: int  # camera-local frame counter (1-based)
    t_capture_ns: int  # time.perf_counter_ns() right after read() returned
    image: Frame


@dataclass(frozen=True, slots=True)
class CaptureFormat:
    """What the camera actually delivers (may differ from what was requested)."""

    width: int
    height: int
    fps: float  # as reported by the driver; 0 if unknown


class VideoSource(Protocol):
    """The subset of `cv2.VideoCapture` we use (lets tests inject a fake camera)."""

    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, Any]: ...
    def set(self, prop_id: int, value: float) -> bool: ...
    def get(self, prop_id: int) -> float: ...
    def release(self) -> None: ...


VideoSourceFactory = Callable[[int], VideoSource]


def open_avfoundation(index: int) -> VideoSource:
    source: VideoSource = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    return source


class CameraCapture:
    """Owns one camera and a background thread that keeps the newest frame in `slot`.

    Errors in the thread are reported through `on_error` (called from the capture thread) and
    stored in `error`; the thread then exits.
    """

    def __init__(
        self,
        index: int,
        slot: LatestSlot[CapturedFrame],
        *,
        width: int = 1280,
        height: int = 720,
        source_factory: VideoSourceFactory = open_avfoundation,
        frame_timeout_s: float = 3.0,
        on_started: Callable[[CaptureFormat], None] | None = None,
        on_error: Callable[[CameraError], None] | None = None,
    ) -> None:
        self.index = index
        self._slot = slot
        self._width = width
        self._height = height
        self._source_factory = source_factory
        self._frame_timeout_ns = int(frame_timeout_s * 1e9)
        self._on_started = on_started
        self._on_error = on_error
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.fps_meter = FpsMeter()
        self.format: CaptureFormat | None = None
        self.error: CameraError | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("CameraCapture can only be started once")
        # daemon=True: a camera driver stuck in read() must never keep the process alive.
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout_s)
            if self._thread.is_alive():
                logger.warning("Capture thread did not stop within %.1fs", timeout_s)

    # ------------------------------------------------------------------ thread body

    def _run(self) -> None:
        source: VideoSource | None = None
        try:
            source = self._open()
            self._loop(source)
        except CameraError as exc:
            self._fail(exc)
        except SlotClosedError:
            pass  # consumer shut down first; normal during stop
        except Exception as exc:  # never let the thread die silently
            logger.exception("Unexpected error in capture thread")
            self._fail(CameraError(f"Unexpected camera error: {exc}"))
        finally:
            if source is not None:
                source.release()
            logger.info("Camera %d released", self.index)

    def _open(self) -> VideoSource:
        logger.info("Opening camera %d (%dx%d requested)", self.index, self._width, self._height)
        source = self._source_factory(self.index)
        if not source.isOpened():
            source.release()
            raise CameraError(f"Cannot open camera {self.index}. {CAMERA_PERMISSION_HINT}")
        source.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        source.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        return source

    def _loop(self, source: VideoSource) -> None:
        seq = 0
        last_frame_ns = time.perf_counter_ns()
        while not self._stop.is_set():
            ok, image = source.read()
            now = time.perf_counter_ns()
            if not ok or image is None:
                if now - last_frame_ns > self._frame_timeout_ns:
                    what = "no frames from" if seq == 0 else "stopped delivering frames:"
                    raise CameraError(
                        f"Camera {self.index}: {what} camera. "
                        f"{CAMERA_PERMISSION_HINT if seq == 0 else ''}".strip()
                    )
                time.sleep(0.005)
                continue
            last_frame_ns = now
            seq += 1
            if seq == 1:
                self._report_started(source, image)
            self._slot.put(CapturedFrame(seq=seq, t_capture_ns=now, image=image))
            self.fps_meter.tick()

    def _report_started(self, source: VideoSource, image: Frame) -> None:
        h, w = image.shape[:2]
        self.format = CaptureFormat(width=w, height=h, fps=float(source.get(cv2.CAP_PROP_FPS)))
        logger.info("Camera %d delivers %s", self.index, self.format)
        if self._on_started is not None:
            self._on_started(self.format)

    def _fail(self, exc: CameraError) -> None:
        logger.error("%s", exc)
        self.error = exc
        if self._on_error is not None:
            self._on_error(exc)
