from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest

from faceswap.core import voice
from faceswap.core.permissions import CameraAccess
from faceswap.core.voice import (
    AudioDevice,
    PitchShifter,
    VoiceChanger,
    VoiceError,
    find_virtual_mic,
)

SR = 48_000


def harmonic(f0: float, seconds: float = 1.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 12))
    return np.asarray(x * 0.2, np.float32)


def run(shifter: PitchShifter, x: np.ndarray, sizes: tuple[int, ...] = (512,)) -> np.ndarray:
    out, i, k = [], 0, 0
    while i < len(x):
        block = x[i : i + sizes[k % len(sizes)]]
        y = shifter.process(block)
        assert len(y) == len(block) and y.dtype == np.float32
        out.append(y)
        i, k = i + len(block), k + 1
    return np.concatenate(out)


def spectrum(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seg = y[SR // 2 :]
    return np.abs(np.fft.rfft(seg * np.hanning(len(seg)))), np.fft.rfftfreq(len(seg), 1 / SR)


def f0(y: np.ndarray) -> float:
    mag, freqs = spectrum(y)
    return float(freqs[np.nonzero(mag > mag.max() * 0.3)[0][0]])


def centroid(y: np.ndarray) -> float:
    mag, freqs = spectrum(y)
    return float((mag * freqs).sum() / mag.sum())


@pytest.mark.parametrize(("semitones", "expected"), [(12, 300.0), (-5, 112.4), (3, 178.4)])
def test_pitch_moves_the_fundamental(semitones: float, expected: float) -> None:
    shifter = PitchShifter(SR)
    shifter.semitones = semitones
    assert f0(run(shifter, harmonic(150))) == pytest.approx(expected, rel=0.03)


def test_timbre_moves_formants_but_keeps_pitch() -> None:
    x = harmonic(150)
    plain, brighter = PitchShifter(SR), PitchShifter(SR)
    plain.semitones = brighter.semitones = 0.001  # active, but no audible pitch change
    brighter.timbre = 5
    a, b = run(plain, x), run(brighter, x)
    assert f0(b) == pytest.approx(150, rel=0.03)
    assert centroid(b) > centroid(a) * 1.1


def test_any_block_size_keeps_length_and_level() -> None:
    shifter = PitchShifter(SR)
    shifter.semitones = -4
    x = harmonic(200)
    y = run(shifter, x, sizes=(100, 333, 512, 1024, 7))
    assert len(y) == len(x)
    assert np.isfinite(y).all()
    assert y[SR // 2 :].std() == pytest.approx(x.std(), rel=0.35)


def test_latency_is_one_frame() -> None:
    shifter = PitchShifter(SR)
    shifter.semitones = 0.001
    x = np.zeros(SR, np.float32)
    x[SR // 4 :] = harmonic(200, 0.75)
    y = run(shifter, x)
    onset = int(np.argmax(np.abs(y) > 0.02))
    # The first sound comes out within one frame of the input onset (window ramps up earlier).
    assert SR // 4 <= onset <= SR // 4 + shifter.latency


def test_silence_stays_silent() -> None:
    shifter = PitchShifter(SR)
    shifter.semitones, shifter.timbre = 7, -3
    y = run(shifter, np.zeros(SR // 2, np.float32))
    assert np.abs(y).max() < 1e-6


DEVICES = [
    AudioDevice(0, "MacBook Pro Microphone", 1, 0),
    AudioDevice(1, "MacBook Pro Speakers", 0, 2),
    AudioDevice(2, "BlackHole 2ch", 2, 2),
    AudioDevice(3, "BlackHole 16ch", 16, 16),
]


def test_find_virtual_mic() -> None:
    assert find_virtual_mic(DEVICES).name == "BlackHole 2ch"  # type: ignore[union-attr]
    assert find_virtual_mic(DEVICES, "BlackHole 16ch").index == 3  # type: ignore[union-attr]
    assert find_virtual_mic(DEVICES, "Gone").name == "BlackHole 2ch"  # type: ignore[union-attr]
    assert find_virtual_mic(DEVICES[:2]) is None


@pytest.fixture
def mic_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(voice, "microphone_access", lambda: CameraAccess.AUTHORIZED)


def test_start_without_blackhole_explains_how_to_install(mic_allowed: None) -> None:
    changer = VoiceChanger(devices=lambda: DEVICES[:2], input_device=lambda: DEVICES[0])
    with pytest.raises(VoiceError, match="BlackHole"):
        changer.start()
    assert not changer.is_running


def test_start_refuses_a_virtual_microphone_as_input(mic_allowed: None) -> None:
    changer = VoiceChanger(devices=lambda: DEVICES, input_device=lambda: DEVICES[2])
    with pytest.raises(VoiceError, match="real microphone"):
        changer.start()


def test_pick_microphone_skips_the_virtual_one() -> None:
    from faceswap.core.voice import pick_microphone

    iphone = AudioDevice(4, "iPhone Microphone", 1, 0)
    devices = [iphone, *DEVICES]
    assert pick_microphone(devices, DEVICES[0]) == DEVICES[0]  # system input is real
    assert pick_microphone(devices, iphone) == iphone  # the user's choice stays
    assert pick_microphone(devices, DEVICES[2]) == DEVICES[0]  # BlackHole → built-in
    assert pick_microphone([iphone, DEVICES[2]], DEVICES[2]) == iphone
    assert pick_microphone(DEVICES[2:], None) is None


def test_callback_writes_every_channel_and_feeds_listeners() -> None:
    changer = VoiceChanger(devices=lambda: DEVICES)
    got: list[tuple[np.ndarray, int]] = []
    changer.add_listener(lambda block, t: got.append((block, t)))
    indata = harmonic(200, 0.02)[:512, None]
    outdata = np.zeros((512, 2), np.float32)

    changer._on_audio(indata, outdata, 512, None, None)  # bypass: plain microphone
    np.testing.assert_array_equal(outdata[:, 0], indata[:, 0])
    np.testing.assert_array_equal(outdata[:, 1], -indata[:, 0])  # Mac apps: opposite phase
    changer.stereo_mode = "same"
    changer._on_audio(indata, outdata, 512, None, None)
    np.testing.assert_array_equal(outdata[:, 1], indata[:, 0])

    changer.semitones = 5
    changer._on_audio(indata, outdata, 512, None, None)
    assert np.abs(outdata).max() <= 1.0
    assert len(got) == 3 and got[2][0].shape == (512, 1)
    assert got[2][1] < got[1][1]  # the vocoder delay is subtracted from the mic time

    listener: Any = changer._listeners[0]
    changer.remove_listener(listener)
    changer._on_audio(indata, outdata, 512, None, None)
    assert len(got) == 3


def test_voice_source_feeds_the_recorder_and_detaches() -> None:
    from faceswap.output.recorder import RecordingError, VoiceSource

    changer = VoiceChanger(devices=lambda: DEVICES)
    source = VoiceSource(changer)
    with pytest.raises(RecordingError):
        source.start(lambda block, t: None)  # not running
    changer._stream = object()  # pretend it runs
    got: list[int] = []
    source.start(lambda block, t: got.append(len(block)))
    changer._on_audio(
        np.zeros((512, 1), np.float32), np.zeros((512, 2), np.float32), 512, None, None
    )
    source.stop()
    changer._on_audio(
        np.zeros((512, 1), np.float32), np.zeros((512, 2), np.float32), 512, None, None
    )
    changer._stream = None
    assert got == [512] and source.sample_rate == SR


def test_change_voice_offline_keeps_length_without_delay() -> None:
    from faceswap.core.voice import change_voice

    x = harmonic(150, 1.0)
    y = change_voice(x, 12, 0)
    assert len(y) == len(x) and f0(y) == pytest.approx(300, rel=0.03)
    assert change_voice(x, 0, 0) is not None


def test_level_meter_scale_and_callback_level() -> None:
    from faceswap.core.voice import level_to_meter

    assert [level_to_meter(p) for p in (0.0, 0.001, 0.01, 0.1, 1.0, 2.0)] == [
        0,
        0,
        33,
        67,
        100,
        100,
    ]
    changer = VoiceChanger(devices=lambda: DEVICES)
    loud = np.full((512, 1), 0.5, np.float32)
    changer._on_audio(loud, np.zeros((512, 2), np.float32), 512, None, None)
    assert changer.level == pytest.approx(0.5)
    changer._on_audio(
        np.zeros((512, 1), np.float32), np.zeros((512, 2), np.float32), 512, None, None
    )
    assert 0.0 < changer.level < 0.5  # falls back slowly
    changer.stop()
    assert changer.level == 0.0


def test_start_sets_the_virtual_mic_to_full_volume(
    mic_allowed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sounddevice as sd

    opened: list[dict[str, Any]] = []

    class FakeStream:
        latency = (0.1, 0.02)

        def __init__(self, **kw: Any) -> None:
            opened.append(kw)

        def start(self) -> None: ...
        def stop(self) -> None: ...
        def close(self) -> None: ...

    monkeypatch.setattr(sd, "Stream", FakeStream)
    volumes: list[str] = []
    changer = VoiceChanger(
        devices=lambda: DEVICES,
        input_device=lambda: DEVICES[0],
        full_volume=lambda name: volumes.append(name) or True,
    )
    changer.start()
    assert volumes == ["BlackHole 2ch"] and changer.is_running
    assert opened[0]["device"] == (0, 2) and opened[0]["channels"] == (1, 2)
    changer.stop()


def test_fill_channels_modes() -> None:
    from faceswap.core.voice import STEREO_MAC_APPS, STEREO_SAME, fill_channels

    v = np.array([0.1, -0.2, 0.3], np.float32)
    out = np.ones((3, 2), np.float32)
    fill_channels(v, out, STEREO_MAC_APPS)
    np.testing.assert_array_equal(out, np.stack([v, -v], axis=1))
    fill_channels(v, out, STEREO_SAME)
    np.testing.assert_array_equal(out, np.stack([v, v], axis=1))
    mono = np.zeros((3, 1), np.float32)
    fill_channels(v, mono, STEREO_MAC_APPS)
    np.testing.assert_array_equal(mono[:, 0], v)


class FakeEffect:
    latency = 24_000
    semitones = 0.0
    similarity = 0.5

    def __init__(self) -> None:
        self.closed = False
        self.blocks = 0

    def process(self, block: np.ndarray) -> np.ndarray:
        self.blocks += 1
        return np.full_like(block, 0.25)

    def close(self) -> None:
        self.closed = True


def test_ai_effect_replaces_the_vocoder_and_mute_gives_silence() -> None:
    changer = VoiceChanger(devices=lambda: DEVICES)
    got: list[int] = []
    changer.add_listener(lambda block, t: got.append(t))
    indata = harmonic(200, 0.02)[:512, None]
    outdata = np.zeros((512, 2), np.float32)
    assert changer.latency_s == 0.0  # plain microphone
    effect = FakeEffect()
    changer.set_effect(effect)
    assert changer.latency_s == pytest.approx(0.5)
    before = time.perf_counter_ns()
    changer._on_audio(indata, outdata, 512, None, None)
    # The recorder places the block 0.5 s (effect) + 10.7 ms (block) before "now".
    assert got[0] == pytest.approx(before - (24_000 + 512) / 48_000 * 1e9, abs=5e6)
    assert effect.blocks == 1 and np.allclose(outdata[:, 0], 0.25)
    assert np.allclose(outdata[:, 1], -0.25)  # still opposite phase for Mac apps
    changer.muted = True  # the AI voice is loading: nothing of the real voice gets out
    changer._on_audio(indata, outdata, 512, None, None)
    assert not outdata.any() and effect.blocks == 2  # keeps the effect's state running
    other = FakeEffect()
    changer.set_effect(other)
    assert effect.closed and not other.closed
    changer.stop()  # stop closes the effect too
    assert other.closed and changer.effect is None
