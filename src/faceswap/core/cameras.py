"""Camera enumeration on macOS.

OpenCV exposes AVFoundation cameras only by index, without names. Its AVFoundation backend
enumerates devices and **sorts them by `uniqueID`** (string compare), so index i is the i-th
camera in uniqueID order — NOT the system_profiler order (DECISIONS D12).

`list_cameras()` reads names + unique IDs from `system_profiler SPCameraDataType`, sorts by
unique ID and maps them to indices 0..N-1 — instant, and it doesn't wake up Continuity cameras.
If system_profiler fails or an entry has no unique ID, it falls back to `probe_cameras()`, which
opens each index (unnamed).
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass

import cv2

from faceswap.core.capture import VideoSourceFactory, open_avfoundation

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CameraDevice:
    index: int
    name: str
    width: int = 0  # default resolution if probed, 0 = unknown
    height: int = 0

    @property
    def label(self) -> str:
        size = f" ({self.width}x{self.height})" if self.width and self.height else ""
        return f"{self.index}: {self.name}{size}"


def camera_names_in_opencv_order(system_profiler_json: str) -> list[str]:
    """Names from `system_profiler -json SPCameraDataType` output, ordered like OpenCV indices
    (by unique ID). Empty list if the order cannot be determined reliably."""
    items = json.loads(system_profiler_json).get("SPCameraDataType", [])
    cameras: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        unique_id = item.get("spcamera_unique-id")
        if not unique_id:
            logger.warning("Camera without unique ID in system_profiler output: %r", item)
            return []
        cameras.append((str(unique_id), str(item.get("_name", ""))))
    return [name for _uid, name in sorted(cameras)]


def system_camera_names(timeout_s: float = 5.0) -> list[str]:
    """Camera names in OpenCV index order; empty list on any failure."""
    try:
        out = subprocess.run(
            ["system_profiler", "-json", "SPCameraDataType"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        ).stdout
        return camera_names_in_opencv_order(out)
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError) as exc:
        logger.warning("Cannot list camera names via system_profiler: %s", exc)
        return []


def list_cameras() -> list[CameraDevice]:
    """Fast path: names from system_profiler; falls back to probing. Blocking (subprocess)."""
    names = system_camera_names()
    if not names:
        return probe_cameras(names=[])
    devices = [CameraDevice(index=i, name=name or f"Camera {i}") for i, name in enumerate(names)]
    logger.info("Cameras (system_profiler): %s", [d.label for d in devices])
    return devices


def probe_cameras(
    max_cameras: int = 5,
    source_factory: VideoSourceFactory = open_avfoundation,
    names: list[str] | None = None,
) -> list[CameraDevice]:
    """Open each index briefly to see if it delivers a frame. Slow (~0.5-1 s per camera):
    call from a background thread, and not while a capture session is running."""
    if names is None:
        names = system_camera_names()
    devices: list[CameraDevice] = []
    for index in range(max_cameras):
        source = source_factory(index)
        try:
            if not source.isOpened():
                break
            ok, image = source.read()
            if not ok or image is None:
                width = int(source.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(source.get(cv2.CAP_PROP_FRAME_HEIGHT))
            else:
                height, width = image.shape[:2]
        finally:
            source.release()
        name = names[index] if index < len(names) and names[index] else f"Camera {index}"
        devices.append(CameraDevice(index=index, name=name, width=width, height=height))
    logger.info("Found cameras: %s", [d.label for d in devices])
    return devices
