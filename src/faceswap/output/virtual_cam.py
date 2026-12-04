"""Virtual camera output (M8): the processed picture as a webcam for Zoom / Meet / Discord.

macOS: pyvirtualcam drives the OBS Virtual Camera (OBS Studio 30+ installed, its virtual camera
started once so the system extension is approved). Nothing else is needed at run time; OBS does
not have to be running.

The sink runs its own thread at a FIXED frame rate (DECISIONS D38): the swap delivers 12-23 fps
with jitter, video-call apps expect a steady stream, so the newest frame is re-sent until a newer
one arrives. Hand-off is a latest-frame slot: stale frames are replaced, never queued.
Frames are sent as BGR (pyvirtualcam converts natively), resized only if their size differs.

Lip sync (M15, DECISIONS D54): the AI voice reaches the call ~0.5 s after you speak, the video
much sooner. With `delay_s` > 0 each frame is sent `delay_s` after it arrived, so lips and voice
match. Frames wait in a bounded queue (references only: the pipeline never reuses frames).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from faceswap.core.errors import FaceSwapError
from faceswap.core.frame_slot import LatestSlot
from faceswap.utils.fps import FpsMeter

logger = logging.getLogger(__name__)

Frame = NDArray[np.uint8]

OBS_HINT = (
    "Install OBS Studio 30 or later (obsproject.com or `brew install --cask obs`), open it once "
    "and click 'Start Virtual Camera', then allow the OBS system extension in System Settings → "
    "Privacy & Security (a restart may be needed). After that OBS does not have to be running."
)
IN_USE_HINT = (
    "Another app is already sending to the OBS Virtual Camera (probably OBS itself): click "
    "'Stop Virtual Camera' in OBS and try again."
)


MAX_DELAYED_FRAMES = 64  # 2 s at 30 fps: more delay than any voice effect needs


class VirtualCamError(FaceSwapError):
    """The virtual camera cannot be opened (OBS Virtual Camera missing or busy)."""


class VirtualCamera(Protocol):
    """The part of pyvirtualcam.Camera the sink uses (a fake in tests)."""

    @property
    def device(self) -> str: ...
    def send(self, frame: Frame) -> None: ...
    def sleep_until_next_frame(self) -> None: ...
    def close(self) -> None: ...


CameraFactory = Callable[[int, int, float], VirtualCamera]


def open_obs_camera(width: int, height: int, fps: float) -> VirtualCamera:
    """pyvirtualcam camera taking BGR frames; raises VirtualCamError with a how-to-fix hint."""
    import pyvirtualcam

    try:
        camera: Any = pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.BGR)
    except RuntimeError as exc:
        text = str(exc)
        hint = OBS_HINT if "not installed" in text.lower() else f"{IN_USE_HINT}\n\n{OBS_HINT}"
        raise VirtualCamError(f"Virtual camera is not available.\n\n{hint}\n\n({text})") from exc
    return camera  # type: ignore[no-any-return]


class VirtualCamSink:
    """Start → open the camera (errors raise right away) → thread sends at `fps` until stop()."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: float = 30.0,
        *,
        camera_factory: CameraFactory = open_obs_camera,
    ) -> None:
        self.width, self.height, self.fps = width, height, fps
        self._factory = camera_factory
        self._slot: LatestSlot[Frame] = LatestSlot()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera: VirtualCamera | None = None
        self.fps_meter = FpsMeter()
        self.frames_sent = 0
        self.device = ""
        self.error: str | None = None  # set if sending failed after start (thread ended)
        self.delay_s = 0.0  # lip sync: send each frame this long after it arrived (any thread)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._camera = self._factory(self.width, self.height, self.fps)
        self.device = self._camera.device
        self._thread = threading.Thread(target=self._run, name="virtual-cam", daemon=True)
        self._thread.start()
        logger.info("Virtual camera %s: %dx%d @ %.0f fps", self.device, self.width,
                    self.height, self.fps)  # fmt: skip

    def submit(self, frame: Frame) -> None:
        """Any thread; never blocks. The newest frame wins."""
        if not self._slot.closed:
            self._slot.put(frame)

    def stop(self, timeout_s: float = 2.0) -> None:
        """Stop the thread and close the camera. Safe to call more than once."""
        self._stop.set()
        self._slot.close()
        if self._thread is not None:
            self._thread.join(timeout_s)
            self._thread = None
        if self._camera is not None:
            try:
                self._camera.close()
            except Exception:  # closing must never take the app down
                logger.exception("Closing the virtual camera failed")
            self._camera = None

    def _run(self) -> None:
        camera = self._camera
        assert camera is not None
        # Until the first processed frame: black (call apps show "camera starting" otherwise).
        current = np.zeros((self.height, self.width, 3), np.uint8)
        seen = 0
        waiting: deque[tuple[float, Frame]] = deque(maxlen=MAX_DELAYED_FRAMES)
        try:
            while not self._stop.is_set():
                got = self._slot.latest()
                now = time.monotonic()
                delay = self.delay_s
                if got is not None and got[0] != seen:
                    seen = got[0]
                    if delay > 0:
                        waiting.append((now, got[1]))
                    else:
                        waiting.clear()
                        current = self._fit(got[1])
                while waiting and waiting[0][0] <= now - delay:
                    current = self._fit(waiting.popleft()[1])
                camera.send(current)
                self.frames_sent += 1
                self.fps_meter.tick()
                camera.sleep_until_next_frame()
        except Exception as exc:  # e.g. the extension went away: stop sending, keep the app alive
            logger.exception("Virtual camera stopped")
            self.error = str(exc) or type(exc).__name__

    def _fit(self, frame: Frame) -> Frame:
        h, w = frame.shape[:2]
        if (w, h) == (self.width, self.height):
            return np.ascontiguousarray(frame)
        resized = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return np.asarray(resized, np.uint8)
