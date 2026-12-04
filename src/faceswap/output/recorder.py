"""Recording (M9): the processed picture + microphone sound into an mp4 file.

PyAV (FFmpeg) encodes H.264 with the SOFTWARE libx264 encoder and AAC audio in a writer thread.
Apple's hardware encoders (h264_videotoolbox / hevc) are deliberately not used: a hardware HEVC
encode test kernel-panicked the Mac (DECISIONS D40).

Timing (D40): every video frame is placed at its CAMERA capture time and audio at its microphone
time, both on `time.perf_counter_ns()`. The processing delay (90-270 ms) therefore does not shift
the picture against the sound: lips are in sync in the file even in Smooth mode. The file has a
variable frame rate (1 ms time base), which QuickTime and players handle.

Hand-off: `submit_frame` (pipeline thread) and the audio callback (PortAudio thread) put into
bounded queues; when the writer falls behind, frames are dropped and counted — processing never
waits for the disk.
"""

from __future__ import annotations

import datetime as dt
import fractions
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from faceswap.core import audio_io
from faceswap.core.errors import FaceSwapError
from faceswap.core.permissions import microphone_access

logger = logging.getLogger(__name__)

Frame = NDArray[np.uint8]
AudioBlock = NDArray[np.float32]  # (samples, channels)
AudioCallback = Callable[[AudioBlock, int], None]  # block, perf_counter_ns of its first sample

VIDEO_TIME_BASE = fractions.Fraction(1, 1000)
VIDEO_QUEUE = 30  # ~1 s of frames; full → drop (a 720p frame is 2.7 MB)
AUDIO_QUEUE = 400  # blocks (~4 s at 512 samples / 48 kHz)
X264_OPTIONS = {"preset": "veryfast", "crf": "20", "threads": "2"}  # ~3-8 ms / 720p frame
SAMPLE_RATE = 48_000

MIC_PERMISSION_HINT = (
    "macOS blocks the microphone for the app FaceSwap Live was started from (Terminal, iTerm, "
    "PyCharm…): System Settings → Privacy & Security → Microphone → enable that app, then "
    "restart it."
)


class RecordingError(FaceSwapError):
    """A recording cannot be started (file, encoder or microphone problem)."""


def default_recordings_dir() -> Path:
    return Path.home() / "Movies" / "FaceSwap Live"


def latest_recording(directory: Path) -> Path | None:
    """The newest recording (by modification time) in `directory`, None if there is none."""
    try:
        files = [p for p in directory.glob("faceswap_*.mp4") if p.is_file()]
    except OSError:
        return None
    return max(files, key=lambda p: p.stat().st_mtime, default=None)


def new_recording_path(directory: Path, now: dt.datetime | None = None) -> Path:
    """`faceswap_YYYY-MM-DD_HH-MM-SS.mp4` in `directory`, never overwriting a file."""
    stamp = (now or dt.datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
    path = directory / f"faceswap_{stamp}.mp4"
    n = 2
    while path.exists():
        path = directory / f"faceswap_{stamp}_{n}.mp4"
        n += 1
    return path


class AudioSource(Protocol):
    sample_rate: int
    channels: int

    def start(self, callback: AudioCallback) -> None: ...
    def stop(self) -> None: ...


class MicrophoneSource:
    """The real microphone (core.voice.real_microphone) via sounddevice, float32, mono."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._stream: Any = None

    def start(self, callback: AudioCallback) -> None:
        if microphone_access().blocked:
            raise RecordingError(f"No access to the microphone.\n\n{MIC_PERMISSION_HINT}")
        import sounddevice as sd

        sr = self.sample_rate

        def on_audio(indata: Any, frames: int, _time: Any, status: Any) -> None:
            if status:
                logger.debug("Audio input status: %s", status)
            latency = float(self._stream.latency) if self._stream is not None else 0.0
            t_first = time.perf_counter_ns() - int((frames / sr + latency) * 1e9)
            callback(np.array(indata, dtype=np.float32, copy=True), t_first)

        try:
            from faceswap.core.voice import real_microphone

            # The real microphone even when the system input is BlackHole (D52).
            mic = real_microphone()
            self._stream = audio_io.open_stream(
                sd.InputStream,
                samplerate=sr,
                channels=self.channels,
                dtype="float32",
                callback=on_audio,
                device=mic.index if mic is not None else None,
            )
        except Exception as exc:  # PortAudioError, no input device…
            self._stream = None
            raise RecordingError(f"Cannot open the microphone: {exc}") from exc

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                audio_io.close_stream(stream)
            except Exception:
                logger.exception("Closing the microphone failed")


class VoiceTap(Protocol):
    """A running voice changer (core.voice.VoiceChanger) whose processed blocks can be heard."""

    sample_rate: int

    @property
    def is_running(self) -> bool: ...
    def add_listener(self, listener: AudioCallback) -> None: ...
    def remove_listener(self, listener: AudioCallback) -> None: ...


class VoiceSource:
    """The changed voice of a running VoiceChanger (M14) as the recording's sound. Its blocks
    carry the microphone time, so the vocoder delay does not shift the sound in the file."""

    channels = 1

    def __init__(self, changer: VoiceTap) -> None:
        self._changer = changer
        self.sample_rate = changer.sample_rate
        self._callback: AudioCallback | None = None

    def start(self, callback: AudioCallback) -> None:
        if not self._changer.is_running:
            raise RecordingError("The voice changer is not running.")
        self._callback = callback
        self._changer.add_listener(callback)

    def stop(self) -> None:
        callback, self._callback = self._callback, None
        if callback is not None:
            self._changer.remove_listener(callback)


@dataclass(frozen=True, slots=True)
class RecordingStats:
    path: Path
    duration_s: float
    video_frames: int
    dropped_frames: int
    audio_dropped_blocks: int


_STOP = object()


class Recorder:
    """start() → submit_frame()… → stop(). Single use. `audio=None` records video only."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        *,
        audio: AudioSource | None = None,
        fps: float = 30.0,
    ) -> None:
        self.path = path
        self.width, self.height = width, height
        self.fps = fps
        self._audio = audio
        self._video: queue.Queue[Any] = queue.Queue(VIDEO_QUEUE)
        self._audio_blocks: queue.Queue[tuple[AudioBlock, int]] = queue.Queue(AUDIO_QUEUE)
        self._thread: threading.Thread | None = None
        self._t0 = 0
        self._stopped_at = 0
        self.video_frames = 0
        self.dropped_frames = 0
        self.audio_dropped_blocks = 0
        self.error: str | None = None  # set if writing failed after start
        self._container: Any = None
        self._vstream: Any = None
        self._astream: Any = None

    # -------------------------------------------------------------- control (UI thread)

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._stopped_at == 0

    @property
    def elapsed_s(self) -> float:
        if self._t0 == 0:
            return 0.0
        end = self._stopped_at or time.perf_counter_ns()
        return (end - self._t0) / 1e9

    def start(self) -> None:
        import av

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            container = av.open(str(self.path), "w", options={"movflags": "+faststart"})
            vstream = container.add_stream("libx264", rate=round(self.fps))
            vstream.width, vstream.height, vstream.pix_fmt = self.width, self.height, "yuv420p"
            vstream.codec_context.time_base = VIDEO_TIME_BASE
            vstream.options = dict(X264_OPTIONS)
            astream = None
            if self._audio is not None:
                astream = container.add_stream("aac", rate=self._audio.sample_rate)
                astream.layout = "mono" if self._audio.channels == 1 else "stereo"
                astream.bit_rate = 128_000
        except (OSError, av.FFmpegError, ValueError) as exc:
            raise RecordingError(f"Cannot create {self.path}: {exc}") from exc
        self._container, self._vstream, self._astream = container, vstream, astream
        self._t0 = time.perf_counter_ns()
        if self._audio is not None:
            try:
                self._audio.start(self._on_audio)
            except RecordingError:
                container.close()
                self.path.unlink(missing_ok=True)
                raise
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()
        logger.info("Recording to %s (%dx%d, audio=%s)", self.path, self.width, self.height,
                    self._audio is not None)  # fmt: skip

    def stop(self, timeout_s: float = 10.0) -> RecordingStats:
        """Stop the microphone, write what is queued, finish the file. Safe to call twice."""
        if self._stopped_at == 0 and self._t0:
            self._stopped_at = time.perf_counter_ns()
        if self._audio is not None:
            self._audio.stop()
        if self._thread is not None:
            self._put_stop()
            self._thread.join(timeout_s)
            if self._thread.is_alive():
                logger.error("Recorder did not finish in %.0f s", timeout_s)
            self._thread = None
        return RecordingStats(
            self.path,
            self.elapsed_s,
            self.video_frames,
            self.dropped_frames,
            self.audio_dropped_blocks,
        )

    # -------------------------------------------------------------- producers

    def submit_frame(self, image: Frame, t_capture_ns: int) -> None:
        """Any thread, never blocks. Frames captured before start() are ignored."""
        if not self.is_recording or t_capture_ns < self._t0:
            return
        try:
            self._video.put_nowait((image, t_capture_ns))
        except queue.Full:
            self.dropped_frames += 1

    def _on_audio(self, block: AudioBlock, t_first_ns: int) -> None:
        if self._stopped_at:
            return
        try:
            self._audio_blocks.put_nowait((block, t_first_ns))
        except queue.Full:
            self.audio_dropped_blocks += 1

    def _put_stop(self) -> None:
        while True:  # the stop marker must get in even if the video queue is full
            try:
                self._video.put(_STOP, timeout=0.1)
                return
            except queue.Full:
                try:
                    self._video.get_nowait()
                    self.dropped_frames += 1
                except queue.Empty:
                    pass

    # -------------------------------------------------------------- writer thread

    def _run(self) -> None:
        last_pts = -1
        audio_next: int | None = None  # pts (samples) of the next audio sample
        try:
            while True:
                audio_next = self._write_audio(audio_next)
                try:
                    item = self._video.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is _STOP:
                    break
                image, t_capture = item
                pts = (t_capture - self._t0) // 1_000_000
                if pts <= last_pts:  # same millisecond as the previous frame
                    continue
                last_pts = pts
                self._write_video(image, pts)
            self._write_audio(audio_next)
            self._flush()
        except Exception as exc:  # disk full, encoder error: keep the app alive, report
            logger.exception("Recording failed")
            self.error = str(exc) or type(exc).__name__
        finally:
            try:
                self._container.close()
            except Exception:
                logger.exception("Closing %s failed", self.path)

    def _write_video(self, image: Frame, pts: int) -> None:
        import av

        if image.shape[1] != self.width or image.shape[0] != self.height:
            image = np.asarray(
                cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA),
                np.uint8,
            )
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts, frame.time_base = pts, VIDEO_TIME_BASE
        for packet in self._vstream.encode(frame):
            self._container.mux(packet)
        self.video_frames += 1

    def _write_audio(self, next_pts: int | None) -> int | None:
        """Drain queued microphone blocks. Samples are contiguous from the first block, which
        is placed at its microphone time relative to the recording start."""
        if self._astream is None or self._audio is None:
            return next_pts
        import av

        sr = self._audio.sample_rate
        while True:
            try:
                block, t_first = self._audio_blocks.get_nowait()
            except queue.Empty:
                return next_pts
            if next_pts is None:
                start = round((t_first - self._t0) * sr / 1e9)
                if start < 0:  # began before the recording: cut the head
                    block = block[-start:]
                    start = 0
                next_pts = start
            if len(block) == 0:
                continue
            planar = np.ascontiguousarray(block.T, dtype=np.float32)  # (channels, samples)
            frame = av.AudioFrame.from_ndarray(planar, format="fltp", layout=self._astream.layout)
            frame.sample_rate = sr
            frame.pts, frame.time_base = next_pts, fractions.Fraction(1, sr)
            next_pts += planar.shape[1]
            for packet in self._astream.encode(frame):
                self._container.mux(packet)

    def _flush(self) -> None:
        for stream in (self._vstream, self._astream):
            if stream is not None:
                for packet in stream.encode(None):
                    self._container.mux(packet)
