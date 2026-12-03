"""Output volume of an audio device via CoreAudio (ctypes), M14 / DECISIONS D52.

BlackHole has its own output volume (like speakers). When it is below 100 %, the changed voice
reaches call apps quieter: measured at ~14 % (-17 dB) on the user's Mac, so FaceTime and
WhatsApp heard nothing (their noise suppression removes such a quiet signal). The voice changer
sets the virtual mic's output volume to 100 % when it starts.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
from collections.abc import Iterator

logger = logging.getLogger(__name__)


def _fourcc(code: str) -> int:
    return int.from_bytes(code.encode("ascii"), "big")


SYSTEM_OBJECT = 1  # kAudioObjectSystemObject
DEVICES = _fourcc("dev#")  # kAudioHardwarePropertyDevices
NAME = _fourcc("lnam")  # kAudioObjectPropertyName
VOLUME = _fourcc("volm")  # kAudioDevicePropertyVolumeScalar
MUTE = _fourcc("mute")  # kAudioDevicePropertyMute
SCOPE_GLOBAL = _fourcc("glob")
SCOPE_OUTPUT = _fourcc("outp")
ELEMENTS = (0, 1, 2)  # main, left, right
UTF8 = 0x08000100  # kCFStringEncodingUTF8


class _Address(ctypes.Structure):
    _fields_ = [
        ("selector", ctypes.c_uint32),
        ("scope", ctypes.c_uint32),
        ("element", ctypes.c_uint32),
    ]


def _frameworks() -> tuple[ctypes.CDLL, ctypes.CDLL] | None:
    audio = ctypes.util.find_library("CoreAudio")
    cf = ctypes.util.find_library("CoreFoundation")
    if audio is None or cf is None:
        return None
    return ctypes.cdll.LoadLibrary(audio), ctypes.cdll.LoadLibrary(cf)


def _get(lib: ctypes.CDLL, obj: int, address: _Address, out: ctypes._CData, size: int) -> bool:
    n = ctypes.c_uint32(size)
    status = lib.AudioObjectGetPropertyData(
        ctypes.c_uint32(obj), ctypes.byref(address), 0, None, ctypes.byref(n), ctypes.byref(out)
    )
    return bool(status == 0)


def _devices(audio: ctypes.CDLL, cf: ctypes.CDLL) -> Iterator[tuple[int, str]]:
    address = _Address(DEVICES, SCOPE_GLOBAL, 0)
    size = ctypes.c_uint32(0)
    if audio.AudioObjectGetPropertyDataSize(
        ctypes.c_uint32(SYSTEM_OBJECT), ctypes.byref(address), 0, None, ctypes.byref(size)
    ):
        return
    ids = (ctypes.c_uint32 * (size.value // 4))()
    if not _get(audio, SYSTEM_OBJECT, address, ids, size.value):
        return
    cf.CFStringGetCString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_long,
        ctypes.c_uint32,
    ]
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    for device in ids:
        name_ref = ctypes.c_void_p()
        if not _get(audio, device, _Address(NAME, SCOPE_GLOBAL, 0), name_ref, 8):
            continue
        buf = ctypes.create_string_buffer(256)
        ok = cf.CFStringGetCString(name_ref, buf, 256, UTF8)
        cf.CFRelease(name_ref)
        if ok:
            yield int(device), buf.value.decode("utf-8", "replace")


def _find(name_part: str) -> tuple[ctypes.CDLL, int] | None:
    libs = _frameworks()
    if libs is None:
        return None
    audio, cf = libs
    for device, name in _devices(audio, cf):
        if name_part.lower() in name.lower():
            return audio, device
    return None


def output_volumes(name_part: str) -> dict[int, float]:
    """Output volume (0..1) per element of the first device whose name contains `name_part`;
    {} when not found or the device has no volume control."""
    found = _find(name_part)
    if found is None:
        return {}
    audio, device = found
    volumes: dict[int, float] = {}
    for element in ELEMENTS:
        value = ctypes.c_float()
        if _get(audio, device, _Address(VOLUME, SCOPE_OUTPUT, element), value, 4):
            volumes[element] = float(value.value)
    return volumes


def ensure_full_output_volume(name_part: str) -> bool:
    """Set the device's output volume to 100 % and unmute it. True if anything was changed.
    Never raises: a failure only leaves the volume as it was (logged)."""
    try:
        found = _find(name_part)
        if found is None:
            return False
        audio, device = found
        changed = False
        for element in ELEMENTS:
            volume = _Address(VOLUME, SCOPE_OUTPUT, element)
            value = ctypes.c_float()
            if _get(audio, device, volume, value, 4) and value.value < 0.999:
                full = ctypes.c_float(1.0)
                status = audio.AudioObjectSetPropertyData(
                    ctypes.c_uint32(device), ctypes.byref(volume), 0, None, 4, ctypes.byref(full)
                )
                logger.info(
                    "%s output volume (element %d): %.0f%% → 100%% (status %d)",
                    name_part,
                    element,
                    value.value * 100,
                    status,
                )
                changed = changed or status == 0
            mute = _Address(MUTE, SCOPE_OUTPUT, element)
            muted = ctypes.c_uint32()
            if _get(audio, device, mute, muted, 4) and muted.value:
                off = ctypes.c_uint32(0)
                status = audio.AudioObjectSetPropertyData(
                    ctypes.c_uint32(device), ctypes.byref(mute), 0, None, 4, ctypes.byref(off)
                )
                logger.info("%s unmuted (element %d, status %d)", name_part, element, status)
                changed = changed or status == 0
        return changed
    except Exception:
        logger.exception("Cannot check the output volume of %s", name_part)
        return False
