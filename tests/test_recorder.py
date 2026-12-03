"""Recorder tests: real software encoding (libx264 + AAC via PyAV) of short synthetic clips,
a fake microphone. No camera, no hardware encoder."""

from __future__ import annotations

import datetime as dt
import threading
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

import faceswap.output.recorder as recorder_mod
from faceswap.core.permissions import CameraAccess
from faceswap.output.recorder import (
    MicrophoneSource,
    Recorder,
    RecordingError,
    new_recording_path,
)


class SineSource:
    """Fake microphone: 440 Hz blocks of 480 samples, real-time paced, own thread."""

    sample_rate, channels = 48_000, 1

    def __init__(self) -> None:
        self.stopped = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, callback: Any) -> None:
        def run() -> None:
            n, t0 = 0, time.perf_counter_ns()
            while not self.stopped.is_set():
                t = (np.arange(480) + n) / self.sample_rate
                block = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)[:, None]
                callback(block, t0 + int(n / self.sample_rate * 1e9))
                n += 480
                time.sleep(480 / self.sample_rate)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stopped.set()
        if self._thread is not None:
            self._thread.join()


def frame(i: int) -> np.ndarray:
    img = np.zeros((72, 128, 3), np.uint8)
    img[:, :, 0] = (i * 9) % 256
    img[:, (i * 3) % 128] = 255
    return img


def record(rec: Recorder, seconds: float, delay_ms: float = 0.0) -> None:
    end = time.perf_counter() + seconds
    i = 0
    while time.perf_counter() < end:
        rec.submit_frame(frame(i), time.perf_counter_ns() - int(delay_ms * 1e6))
        i += 1
        time.sleep(1 / 30)


def test_records_video_and_audio_with_matching_length(tmp_path: Path) -> None:
    path = tmp_path / "out" / "clip.mp4"  # folder is created
    audio = SineSource()
    rec = Recorder(path, 128, 72, audio=audio)
    rec.start()
    assert rec.is_recording
    record(rec, 1.0)
    stats = rec.stop()
    assert audio.stopped.is_set() and not rec.is_recording and rec.error is None
    assert stats.path == path and stats.dropped_frames == 0 and 0.9 < stats.duration_s < 1.5
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        sound = container.streams.audio[0]
        assert video.codec_context.name == "h264" and sound.codec_context.name == "aac"
        assert (video.width, video.height) == (128, 72)
        assert stats.video_frames == video.frames >= 20
        v_dur = float(video.duration * video.time_base)
        a_dur = float(sound.duration * sound.time_base)
        assert abs(v_dur - a_dur) < 0.25  # both streams cover the same time
    rec.stop()  # idempotent


def test_frames_are_placed_by_capture_time(tmp_path: Path) -> None:
    """Frames captured before start() (processing delay) are skipped; the rest start near 0."""
    rec = Recorder(tmp_path / "v.mp4", 128, 72)  # video only
    rec.start()
    record(rec, 0.6, delay_ms=200)
    stats = rec.stop()
    with av.open(str(stats.path)) as container:
        assert not container.streams.audio
        video = container.streams.video[0]
        first = next(container.demux(video))
        assert first.pts is not None and float(first.pts * video.time_base) < 0.1
        assert 0.25 < float(video.duration * video.time_base) < 0.5  # ~0.6 s minus 200 ms


def test_resizes_frames_of_another_size(tmp_path: Path) -> None:
    rec = Recorder(tmp_path / "r.mp4", 64, 36)
    rec.start()
    record(rec, 0.3)
    rec.stop()
    with av.open(str(tmp_path / "r.mp4")) as container:
        video = container.streams.video[0]
        assert (video.width, video.height) == (64, 36) and video.frames > 0


def test_slow_writer_drops_frames_instead_of_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = Recorder(tmp_path / "slow.mp4", 128, 72)
    original = Recorder._write_video

    def slow(self: Recorder, image: np.ndarray, pts: int) -> None:
        time.sleep(0.05)
        original(self, image, pts)

    monkeypatch.setattr(Recorder, "_write_video", slow)
    rec.start()
    t = time.perf_counter()
    for i in range(200):
        rec.submit_frame(frame(i), time.perf_counter_ns())
        time.sleep(0.0005)
    assert time.perf_counter() - t < 1.0  # producer never waited for the writer
    stats = rec.stop()
    assert stats.dropped_frames > 100 and stats.video_frames > 0


def test_unwritable_path_raises_recording_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(RecordingError):
        Recorder(blocker / "sub" / "x.mp4", 128, 72).start()


def test_microphone_denied_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recorder_mod, "microphone_access", lambda: CameraAccess.DENIED)
    with pytest.raises(RecordingError, match="Microphone"):
        MicrophoneSource().start(lambda _b, _t: None)


def test_new_recording_path_never_overwrites(tmp_path: Path) -> None:
    now = dt.datetime(2026, 12, 3, 15, 20, 11)
    first = new_recording_path(tmp_path, now)
    assert first.name == "faceswap_2026-12-03_15-20-11.mp4"
    first.write_bytes(b"")
    assert new_recording_path(tmp_path, now).name == "faceswap_2026-12-03_15-20-11_2.mp4"
