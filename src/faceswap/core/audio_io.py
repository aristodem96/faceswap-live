"""PortAudio access shared by every audio feature: the voice changer, the recorder's microphone,
the Test clips and the device list (DECISIONS D55).

PortAudio is not thread-safe: opening, starting, stopping or closing streams, listing devices or
re-initializing from several threads at once corrupts its memory (the app crashed in
`CloseStream` while another thread was in `Pa_OpenStream`). Every such call goes through
`PORTAUDIO_LOCK`. Audio callbacks never take it (they run on PortAudio's own thread, and
`stop()` waits for them while holding the lock).

The Test clips use their own streams instead of `sounddevice.rec/play`: those share one
module-global stream and `play` closes the previous one, from whatever thread calls it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

PORTAUDIO_LOCK = threading.RLock()
CLIP_TIMEOUT_S = 5.0  # extra wait past a clip's length before giving up (device stalled)

S = TypeVar("S")

_open_streams = 0  # guarded by PORTAUDIO_LOCK


class AudioClipError(RuntimeError):
    """A Test clip could not be recorded or played (no sound arrived in time)."""


def open_stream(factory: Callable[..., S], **kwargs: Any) -> S:
    """Create a sounddevice stream (`sd.Stream`, `sd.InputStream`…) and start it."""
    global _open_streams
    with PORTAUDIO_LOCK:
        stream: Any = factory(**kwargs)
        try:
            stream.start()
        except BaseException:
            stream.close()
            raise
        _open_streams += 1
    return stream  # type: ignore[no-any-return]


def close_stream(stream: Any) -> None:
    """Stop (lets queued buffers play out) and close a stream from `open_stream`."""
    global _open_streams
    with PORTAUDIO_LOCK:
        _open_streams = max(0, _open_streams - 1)
        try:
            stream.stop()
        finally:
            stream.close()


def open_stream_count() -> int:
    with PORTAUDIO_LOCK:
        return _open_streams


def query_devices(index: int | None = None) -> Any:
    import sounddevice as sd

    with PORTAUDIO_LOCK:
        return sd.query_devices() if index is None else sd.query_devices(index)


def reinitialize() -> bool:
    """Re-read the device list (PortAudio keeps the one from its start). Refused (False) while
    a stream is open: terminating would free it under its owner."""
    import sounddevice as sd

    with PORTAUDIO_LOCK:
        if _open_streams:
            return False
        # sounddevice has no public "rescan"; re-initializing PortAudio through these private
        # functions is the known workaround (checked present in sounddevice 0.5.6).
        sd._terminate()
        sd._initialize()
        return True


def record_clip(seconds: float, sample_rate: int, device: int | None = None) -> NDArray[np.float32]:
    """Record a mono clip from `device` (None: system input). Blocking."""
    import sounddevice as sd

    frames = int(seconds * sample_rate)
    clip = np.zeros(frames, np.float32)
    filled = 0
    done = threading.Event()

    def on_audio(indata: Any, n: int, _time: Any, status: Any) -> None:
        nonlocal filled
        if status:
            logger.debug("Test clip input status: %s", status)
        take = min(n, frames - filled)
        clip[filled : filled + take] = indata[:take, 0]
        filled += take
        if filled >= frames:
            done.set()
            raise sd.CallbackStop

    stream = open_stream(
        sd.InputStream,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=device,
        callback=on_audio,
    )
    try:
        if not done.wait(seconds + CLIP_TIMEOUT_S):
            raise AudioClipError("No sound from the microphone")
    finally:
        close_stream(stream)
    return clip


def play_clip(samples: NDArray[np.float32], sample_rate: int, device: int | None = None) -> None:
    """Play a mono clip on `device` (None: system output). Blocking."""
    import sounddevice as sd

    clip = np.asarray(samples, np.float32)
    played = 0
    done = threading.Event()

    def on_audio(outdata: Any, n: int, _time: Any, status: Any) -> None:
        nonlocal played
        if status:
            logger.debug("Test clip output status: %s", status)
        take = min(n, len(clip) - played)
        outdata[:take, 0] = clip[played : played + take]
        outdata[take:] = 0
        played += take
        if played >= len(clip):
            done.set()
            raise sd.CallbackStop  # the buffers already queued still play

    stream = open_stream(
        sd.OutputStream,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=device,
        callback=on_audio,
    )
    try:
        if not done.wait(len(clip) / sample_rate + CLIP_TIMEOUT_S):
            raise AudioClipError("The speakers did not play the clip")
    finally:
        close_stream(stream)
