"""PortAudio calls are serialized (D55): fake streams record overlapping open/close calls."""

from __future__ import annotations

import threading
import time
from typing import Any, ClassVar

import numpy as np
import pytest

from faceswap.core import audio_io


class FakeStream:
    """Counts how many PortAudio calls run at once; feeds callbacks from its own thread."""

    active = 0
    overlaps = 0
    guard = threading.Lock()

    def __init__(self, callback: Any = None, channels: int = 1, **_kw: Any) -> None:
        self.callback, self.channels = callback, channels
        self._call()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def _call(self) -> None:
        with FakeStream.guard:
            FakeStream.active += 1
            FakeStream.overlaps += FakeStream.active > 1
        time.sleep(0.002)  # long enough for a race to show
        with FakeStream.guard:
            FakeStream.active -= 1

    def start(self) -> None:
        self._call()
        if self.callback is not None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self) -> None:
        import sounddevice as sd

        while not self._stop.is_set():
            block = self.block()
            try:
                self.callback(block, len(block), None, None)
            except sd.CallbackStop:
                self.done(block)
                return
            self.done(block)
            time.sleep(0.0005)

    def block(self) -> Any:  # what the microphone hears
        return np.full((256, self.channels), 0.5, np.float32)

    def done(self, block: Any) -> None: ...

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._call()

    def close(self) -> None:
        self._call()


class FakeOutput(FakeStream):
    played: ClassVar[list[Any]] = []

    def block(self) -> Any:  # a buffer the callback fills
        return np.full((256, self.channels), np.nan, np.float32)

    def done(self, block: Any) -> None:
        FakeOutput.played.append(block[:, 0].copy())


@pytest.fixture
def fake_sd(monkeypatch: pytest.MonkeyPatch) -> None:
    import sounddevice as sd

    FakeStream.overlaps, FakeOutput.played = 0, []
    monkeypatch.setattr(sd, "Stream", FakeStream)
    monkeypatch.setattr(sd, "InputStream", FakeStream)
    monkeypatch.setattr(sd, "OutputStream", FakeOutput)
    monkeypatch.setattr(sd, "query_devices", lambda *_a: (FakeStream(), [])[1])


def test_streams_from_many_threads_never_overlap(fake_sd: None) -> None:
    import sounddevice as sd

    def churn() -> None:
        for _ in range(10):
            audio_io.close_stream(audio_io.open_stream(sd.Stream))
            audio_io.query_devices()

    threads = [threading.Thread(target=churn) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert FakeStream.overlaps == 0
    assert audio_io.open_stream_count() == 0


def test_clips_record_and_play_on_their_own_streams(fake_sd: None) -> None:
    clip = audio_io.record_clip(0.05, 10_000)
    assert clip.shape == (500,) and np.all(clip == 0.5)
    audio_io.play_clip(np.full(700, 0.25, np.float32), 10_000)
    played = np.concatenate(FakeOutput.played)
    assert np.all(played[:700] == 0.25) and np.all(played[700:] == 0)
    assert audio_io.open_stream_count() == 0


def test_reinitialize_waits_for_open_streams(
    fake_sd: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sounddevice as sd

    calls: list[str] = []
    monkeypatch.setattr(sd, "_terminate", lambda: calls.append("t"))
    monkeypatch.setattr(sd, "_initialize", lambda: calls.append("i"))
    stream = audio_io.open_stream(sd.Stream)
    assert audio_io.reinitialize() is False and calls == []
    audio_io.close_stream(stream)
    assert audio_io.reinitialize() is True and calls == ["t", "i"]
