"""macOS camera / microphone permission (TCC) status, without extra dependencies.

Calls `[AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo]` through the
Objective-C runtime via ctypes. Qt's QCameraPermission is not reliable here: for a non-bundled
Python process it reports Granted even when AVFoundation says NotDetermined (DECISIONS D13).

Permission is granted to the *responsible app* (Terminal, iTerm, PyCharm…), not to Python.
OpenCV can only show the system prompt when the camera is opened on the main thread; from any
other thread it fails with "can not spin main run loop from other thread".
"""

from __future__ import annotations

import ctypes
import ctypes.util
import enum
import logging

import cv2

logger = logging.getLogger(__name__)

_AVFOUNDATION = "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"


class CameraAccess(enum.IntEnum):
    # Values match AVAuthorizationStatus.
    NOT_DETERMINED = 0
    RESTRICTED = 1
    DENIED = 2
    AUTHORIZED = 3
    UNKNOWN = -1  # status could not be queried (non-macOS, API failure)

    @property
    def blocked(self) -> bool:
        return self in (CameraAccess.DENIED, CameraAccess.RESTRICTED)


def camera_access() -> CameraAccess:
    """Current camera authorization status for this process. Never raises."""
    return _media_access("AVMediaTypeVideo")


def microphone_access() -> CameraAccess:
    """Current microphone authorization status (same values as for the camera). Never raises.
    Unlike the camera, the system prompt appears by itself when an audio input is opened."""
    return _media_access("AVMediaTypeAudio")


def _media_access(media_symbol: str) -> CameraAccess:
    try:
        objc_path = ctypes.util.find_library("objc")
        if objc_path is None:
            return CameraAccess.UNKNOWN
        objc = ctypes.cdll.LoadLibrary(objc_path)
        avf = ctypes.cdll.LoadLibrary(_AVFOUNDATION)
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        # objc_msgSend must be cast to the exact signature on arm64.
        send = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        media_type = ctypes.c_void_p.in_dll(avf, media_symbol).value
        cls = objc.objc_getClass(b"AVCaptureDevice")
        sel = objc.sel_registerName(b"authorizationStatusForMediaType:")
        if not (cls and sel and media_type):
            return CameraAccess.UNKNOWN
        status = int(send(cls, sel, media_type))
        return CameraAccess(status) if status in (0, 1, 2, 3) else CameraAccess.UNKNOWN
    except (OSError, AttributeError, ValueError) as exc:
        logger.warning("Cannot query %s permission: %s", media_symbol, exc)
        return CameraAccess.UNKNOWN


def request_camera_access_on_main_thread(index: int = 0) -> CameraAccess:
    """Trigger the system permission prompt by opening a camera.

    MUST be called from the main thread: OpenCV spins the main run loop while the prompt is
    shown (blocks until the user answers). Returns the status afterwards.
    """
    capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    capture.release()
    status = camera_access()
    logger.info("Camera permission after request: %s", status.name)
    return status
