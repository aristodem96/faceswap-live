"""Voice changer (M14, DECISIONS D50): microphone → pitch/timbre shift → virtual microphone.

The changed voice goes to an output device that call apps can pick as their microphone:
BlackHole 2ch (free virtual audio driver, https://existential.audio/blackhole/). It is the audio
twin of the OBS virtual camera.

Pitch and timbre are shifted separately by a streaming phase vocoder (pure numpy):
- pitch: the harmonics move (a higher or lower voice);
- timbre: the spectral envelope (formants, the "size" of the vocal tract) moves. Moving pitch
  without it gives the "chipmunk" sound; moving both makes the voice sound like another person.
The envelope is a cepstrum-smoothed log spectrum. Latency is one analysis frame (43 ms at
48 kHz), close to the video delay in "Low latency" mode, so lips stay in sync in calls.
pedalboard's Rubber Band PitchShift was measured at ~1.1 s of streaming latency (unusable).

Threads: the PortAudio callback thread runs `PitchShifter.process`; settings are plain floats
written by the UI thread (atomic in CPython) and read once per block.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from faceswap.core import audio_io
from faceswap.core.audio_volume import ensure_full_output_volume
from faceswap.core.errors import FaceSwapError
from faceswap.core.permissions import microphone_access

logger = logging.getLogger(__name__)

AudioBlock = NDArray[np.float32]  # (samples, channels)
# Processed block (samples, 1) + perf_counter_ns of the microphone time of its first sample.
VoiceListener = Callable[[AudioBlock, int], None]

SAMPLE_RATE = 48_000
BLOCK = 512  # 10.7 ms per PortAudio callback
FRAME = 2048  # vocoder analysis frame = the added latency (43 ms at 48 kHz)
OVERLAP = 4
# Duplex streams between two devices add a sync buffer: "low" gave 232 ms of input latency on
# the MacBook microphone, an explicit 10 ms request 104 ms (PortAudio rounds it up).
STREAM_LATENCY_S = 0.01
PITCH_RANGE = (-12, 12)  # semitones
TIMBRE_RANGE = (-12, 12)  # semitones of the formant shift
LIFTER_S = 0.0015  # cepstral envelope keeps quefrencies below 1.5 ms (F0 up to ~600 Hz)
VIRTUAL_MIC_HINT = "BlackHole"
BLACKHOLE_URL = "https://existential.audio/blackhole/"


METER_FLOOR_DB = -60.0  # the level meter's empty end
METER_DECAY = 0.85  # per 10.7 ms block: the meter falls ~20 dB in 0.3 s


def level_to_meter(peak: float) -> int:
    """Peak amplitude (0..1) → meter position 0..100 on a -60..0 dBFS scale."""
    if peak <= 0.0:
        return 0
    db = 20.0 * math.log10(min(peak, 1.0))
    return round(100.0 * max(0.0, 1.0 - db / METER_FLOOR_DB))


# How the mono voice fills the virtual mic's 2 channels (DECISIONS D53). Apple's voice
# processing (FaceTime, Safari / WebKit: WhatsApp Web) treats a 2-channel input as a microphone
# array and removes what is identical in both channels: same voice in both = silence in the call
# (-105 dB uplink, measured in Safari's log). Channel 2 in opposite phase passed at -20 dB. Apps
# that mix the channels to mono (often Chrome) would cancel that, so they get identical channels.
STEREO_MAC_APPS = "mac_apps"  # ch1 = voice, ch2 = -voice
STEREO_SAME = "same"  # ch1 = ch2 = voice
STEREO_MODES = (
    (
        STEREO_MAC_APPS,
        "Safari / FaceTime (default)",
        "Calls in Safari (e.g. WhatsApp Web) and FaceTime. Checked: the other side hears you.",
    ),
    (
        STEREO_SAME,
        "Chrome, Zoom, Discord (if not heard)",
        "Only if you call from Chrome, Zoom or Discord and the other side does not hear you "
        "with the default. Never for Safari or FaceTime: there it gives silence.",
    ),
)


def fill_channels(voice: NDArray[np.float32], out: NDArray[np.float32], mode: str) -> None:
    """Write the mono `voice` into `out` (frames, channels) according to `mode`."""
    out[:, 0] = voice
    if out.shape[1] > 1:
        out[:, 1] = -voice if mode == STEREO_MAC_APPS else voice
        out[:, 2:] = 0.0


class VoiceError(FaceSwapError):
    """The voice changer cannot start (no virtual microphone, no microphone access…)."""


class PitchShifter:
    """Streaming pitch + timbre shifter for mono float32 audio.

    `process(block)` returns exactly `len(block)` samples, delayed by `latency` samples. Works for
    any block size. Not thread-safe: one audio thread calls `process`; `semitones` and `timbre`
    may be set from another thread.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, frame: int = FRAME) -> None:
        self.sample_rate = sample_rate
        self.frame = frame
        self.hop = frame // OVERLAP
        self.latency = frame
        self.semitones = 0.0
        self.timbre = 0.0
        bins = frame // 2 + 1
        self._k = np.arange(bins, dtype=np.float64)
        self._window = np.hanning(frame + 1)[:frame]  # periodic Hann
        self._ola_gain = float((self._window**2).sum() / self.hop)
        self._expected = 2.0 * math.pi * self.hop / frame * self._k
        self._lifter = max(8, int(sample_rate * LIFTER_S))
        self._in = np.zeros(frame)
        self._acc = np.zeros(frame)
        self._last_phase = np.zeros(bins)
        self._sum_phase = np.zeros(bins)
        self._pending = np.zeros(0)
        self._out = np.zeros(self.hop)  # primed so every call can return len(block) samples

    @property
    def active(self) -> bool:
        return self.semitones != 0.0 or self.timbre != 0.0

    def reset(self) -> None:
        self._in[:] = 0.0
        self._acc[:] = 0.0
        self._last_phase[:] = 0.0
        self._sum_phase[:] = 0.0
        self._pending = np.zeros(0)
        self._out = np.zeros(self.hop)

    def process(self, block: NDArray[np.float32]) -> NDArray[np.float32]:
        samples = np.concatenate([self._pending, np.asarray(block, np.float64).reshape(-1)])
        hop, pos, emitted = self.hop, 0, [self._out]
        pitch, timbre = 2.0 ** (self.semitones / 12.0), 2.0 ** (self.timbre / 12.0)
        while len(samples) - pos >= hop:
            self._in[:-hop] = self._in[hop:]
            self._in[-hop:] = samples[pos : pos + hop]
            pos += hop
            self._acc += self._synthesize(pitch, timbre)
            emitted.append(self._acc[:hop].copy())
            self._acc[:-hop] = self._acc[hop:]
            self._acc[-hop:] = 0.0
        self._pending = samples[pos:]
        out = np.concatenate(emitted)
        n = len(block)
        self._out = out[n:]
        return out[:n].astype(np.float32)

    def _envelope(self, mag: NDArray[np.float64]) -> NDArray[np.float64]:
        cepstrum = np.fft.irfft(np.log(np.maximum(mag, 1e-9)), self.frame)
        cepstrum[self._lifter : self.frame - self._lifter + 1] = 0.0
        return np.asarray(np.exp(np.fft.rfft(cepstrum).real))

    def _synthesize(self, pitch: float, timbre: float) -> NDArray[np.float64]:
        """One analysis frame → one windowed output frame (phase vocoder, Bernsee-style)."""
        spectrum = np.fft.rfft(self._in * self._window)
        mag, phase = np.abs(spectrum), np.angle(spectrum)
        delta = phase - self._last_phase - self._expected
        self._last_phase = phase
        delta = (delta + math.pi) % (2.0 * math.pi) - math.pi
        true_bin = self._k + delta * OVERLAP / (2.0 * math.pi)

        envelope = self._envelope(mag)
        fine = mag / envelope  # harmonics without the formants
        target = np.rint(self._k * pitch).astype(np.intp)
        keep = target < len(self._k)
        new_fine = np.zeros_like(mag)
        np.add.at(new_fine, target[keep], fine[keep])
        new_freq = np.zeros_like(mag)
        new_freq[target[keep]] = true_bin[keep] * pitch
        # Formants move by `timbre`: the new envelope at bin k is the old one at k / timbre.
        new_mag = new_fine * np.interp(self._k / timbre, self._k, envelope)

        self._sum_phase = (self._sum_phase + 2.0 * math.pi * new_freq / OVERLAP) % (2.0 * math.pi)
        frame = np.fft.irfft(new_mag * np.exp(1j * self._sum_phase), self.frame)
        return np.asarray(frame * self._window / self._ola_gain)


@dataclass(frozen=True, slots=True)
class AudioDevice:
    index: int
    name: str
    inputs: int
    outputs: int


def list_audio_devices() -> list[AudioDevice]:
    return [
        AudioDevice(i, str(d["name"]), int(d["max_input_channels"]), int(d["max_output_channels"]))
        for i, d in enumerate(audio_io.query_devices())
    ]


def find_virtual_mic(devices: Sequence[AudioDevice], name: str = "") -> AudioDevice | None:
    """The output device called `name`, else the first BlackHole output, else None."""
    outputs = [d for d in devices if d.outputs > 0]
    if name:
        exact = next((d for d in outputs if d.name == name), None)
        if exact is not None:
            return exact
    return next((d for d in outputs if VIRTUAL_MIC_HINT.lower() in d.name.lower()), None)


def is_virtual(device: AudioDevice) -> bool:
    return VIRTUAL_MIC_HINT.lower() in device.name.lower()


def pick_microphone(
    devices: Sequence[AudioDevice], default: AudioDevice | None
) -> AudioDevice | None:
    """The real microphone: the system input unless it is the virtual mic (then the built-in
    one, else the first other input). Lets the user make BlackHole the system input, so call
    apps that follow it (FaceTime, WhatsApp) get the changed voice without picking (D52)."""
    if default is not None and default.inputs > 0 and not is_virtual(default):
        return default
    inputs = [d for d in devices if d.inputs > 0 and not is_virtual(d)]
    built_in = next(
        (d for d in inputs if "macbook" in d.name.lower() or "built-in" in d.name.lower()), None
    )
    return built_in or (inputs[0] if inputs else None)


def real_microphone() -> AudioDevice | None:
    return pick_microphone(list_audio_devices(), default_input_device())


def default_input_device() -> AudioDevice | None:
    import sounddevice as sd

    try:
        index = sd.default.device[0]
        if index is None or index < 0:
            return None
        info = audio_io.query_devices(index)
    except Exception:
        return None
    return AudioDevice(
        int(index),
        str(info["name"]),
        int(info["max_input_channels"]),
        int(info["max_output_channels"]),
    )


class VoiceEffect(Protocol):
    """A streaming effect the voice changer can run instead of the PitchShifter (the AI voice,
    core.rvc.RvcEffect): any block size in, as many samples out, delayed by `latency`."""

    latency: int
    semitones: float
    similarity: float

    def process(self, block: NDArray[np.float32]) -> NDArray[np.float32]: ...
    def close(self) -> None: ...


class VoiceChanger:
    """Real microphone → effect → virtual mic output (duplex PortAudio stream).

    The effect is the PitchShifter, or an AI voice set with `set_effect` (M15). While `muted`
    (the AI voice is still loading) the virtual mic gets silence: the real voice must not leak
    into a call. `start()` raises VoiceError. Settings can change while running. Listeners (the
    recorder) get each processed block with the microphone time of its first sample.
    """

    def __init__(
        self,
        output_name: str = "",
        *,
        sample_rate: int = SAMPLE_RATE,
        devices: Callable[[], list[AudioDevice]] = list_audio_devices,
        input_device: Callable[[], AudioDevice | None] = real_microphone,
        full_volume: Callable[[str], bool] = ensure_full_output_volume,
    ) -> None:
        self.sample_rate = sample_rate
        self.shifter = PitchShifter(sample_rate)
        self.output_name = output_name
        self.stereo_mode = STEREO_MAC_APPS
        self.output: AudioDevice | None = None
        self._devices = devices
        self._input_device = input_device
        self._full_volume = full_volume
        self._stream: Any = None
        self._listeners: tuple[VoiceListener, ...] = ()
        self._lock = threading.Lock()
        self._out_channels = 1
        self.status_errors = 0
        self.level = 0.0  # peak of what goes to the virtual mic, with decay (level meter)
        self._was_active = False
        self._in_latency = 0.0
        self._effect: VoiceEffect | None = None
        self.muted = False

    @property
    def effect(self) -> VoiceEffect | None:
        return self._effect

    def set_effect(self, effect: VoiceEffect | None) -> None:
        """Use `effect` (None = Pitch/Timbre). The previous effect is closed. Any thread."""
        old, self._effect = self._effect, effect  # the audio thread reads it once per block
        if old is not None and old is not effect:
            old.close()

    @property
    def latency_s(self) -> float:
        """Delay the effect adds to the voice (lip sync delays the video by as much)."""
        effect = self._effect
        if effect is not None:
            return effect.latency / self.sample_rate
        return self.shifter.latency / self.sample_rate if self.shifter.active else 0.0

    @property
    def semitones(self) -> float:
        return self.shifter.semitones

    @semitones.setter
    def semitones(self, value: float) -> None:
        self.shifter.semitones = float(value)

    @property
    def timbre(self) -> float:
        return self.shifter.timbre

    @timbre.setter
    def timbre(self, value: float) -> None:
        self.shifter.timbre = float(value)

    @property
    def is_running(self) -> bool:
        return self._stream is not None

    def add_listener(self, listener: VoiceListener) -> None:
        with self._lock:
            self._listeners = (*self._listeners, listener)

    def remove_listener(self, listener: VoiceListener) -> None:
        with self._lock:
            self._listeners = tuple(cb for cb in self._listeners if cb is not listener)

    def start(self) -> None:
        if self._stream is not None:
            return
        if microphone_access().blocked:
            raise VoiceError(
                "No access to the microphone: System Settings → Privacy & Security → "
                "Microphone → enable the app FaceSwap Live was started from, then restart it."
            )
        output = find_virtual_mic(self._devices(), self.output_name)
        if output is None:
            raise VoiceError(
                "No virtual microphone found. Install BlackHole 2ch (free) from "
                f"{BLACKHOLE_URL} or with: brew install --cask blackhole-2ch. "
                "See Help → Voice and Camera for Calls…"
            )
        mic = self._input_device()
        if mic is None or is_virtual(mic):
            raise VoiceError("No real microphone found (only the virtual one).")
        import sounddevice as sd

        # BlackHole has its own output volume: below 100 % call apps get a quieter voice (at
        # 73 % = -17 dB they heard nothing, D52), so it is set to 100 % on every start.
        if self._full_volume(output.name):
            logger.info("Set %s output volume to 100%%", output.name)
        self._out_channels = min(2, output.outputs)
        self.shifter.reset()
        try:
            stream = audio_io.open_stream(
                sd.Stream,
                samplerate=self.sample_rate,
                blocksize=BLOCK,
                device=(mic.index, output.index),
                channels=(1, self._out_channels),
                dtype="float32",
                latency=(STREAM_LATENCY_S, STREAM_LATENCY_S),
                callback=self._on_audio,
            )
        except Exception as exc:  # PortAudioError: device busy, unsupported rate…
            raise VoiceError(f"Cannot open {mic.name} → {output.name}: {exc}") from exc
        self._in_latency = float(stream.latency[0])  # mic → callback, seconds
        self._stream, self.output = stream, output
        logger.info(
            "Voice changer: %s → %s, latency in/out %s ms",
            mic.name,
            output.name,
            [round(x * 1000) for x in stream.latency],
        )

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        self.level = 0.0
        if stream is not None:
            try:
                audio_io.close_stream(stream)
            except Exception:
                logger.exception("Closing the voice stream failed")
        self.set_effect(None)

    def _on_audio(self, indata: Any, outdata: Any, frames: int, _time: Any, status: Any) -> None:
        """PortAudio thread: mic block → changed voice → every output channel + listeners."""
        if status:
            self.status_errors += 1
            logger.debug("Voice stream status: %s", status)
        mono = np.asarray(indata, np.float32)[:, 0]
        shifter = self.shifter
        effect = self._effect  # read once: the UI thread may swap it
        delay = 0
        if effect is not None:
            voice = np.clip(effect.process(mono), -1.0, 1.0)
            delay = effect.latency
        elif shifter.active:
            voice = np.clip(shifter.process(mono), -1.0, 1.0)
            delay = shifter.latency
        else:
            # Bypass at 0/0: the plain microphone, no vocoder colour and no added delay.
            if self._was_active:
                shifter.reset()  # a later change starts from silence, not stale audio
            voice = mono
        self._was_active = effect is None and shifter.active
        if self.muted:
            voice = np.zeros_like(mono)
        fill_channels(voice, outdata, self.stereo_mode)
        peak = float(np.abs(voice).max()) if len(voice) else 0.0
        self.level = max(peak, self.level * METER_DECAY)
        listeners = self._listeners
        if listeners:
            t_first = time.perf_counter_ns() - int(
                ((frames + delay) / self.sample_rate + self._in_latency) * 1e9
            )
            block = np.array(voice[:, None], dtype=np.float32, copy=True)
            for listener in listeners:
                listener(block, t_first)


PREVIEW_S = 3.0


def change_voice(
    samples: NDArray[np.float32], semitones: float, timbre: float, sample_rate: int = SAMPLE_RATE
) -> NDArray[np.float32]:
    """Offline version of the live effect: same length, no delay."""
    shifter = PitchShifter(sample_rate)
    shifter.semitones, shifter.timbre = semitones, timbre
    if not shifter.active:
        return np.asarray(samples, np.float32)
    padded = np.concatenate([samples, np.zeros(shifter.latency, np.float32)])
    out = shifter.process(padded)[shifter.latency :]
    return np.clip(out, -1.0, 1.0)


def preview_voice(semitones: float, timbre: float, seconds: float = PREVIEW_S) -> None:
    """Record `seconds` from the real microphone, then play it changed on the default output
    (the speakers: no feedback loop, unlike live monitoring). Blocking; run in a thread."""
    if microphone_access().blocked:
        raise VoiceError("No access to the microphone (System Settings → Privacy & Security).")
    try:
        mic = real_microphone()
        recorded = audio_io.record_clip(seconds, SAMPLE_RATE, mic.index if mic else None)
        audio_io.play_clip(change_voice(recorded, semitones, timbre), SAMPLE_RATE)
    except Exception as exc:  # PortAudioError: no device, device busy…
        raise VoiceError(f"Voice test failed: {exc}") from exc
