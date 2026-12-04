"""AI voice (RVC v2) for live calls (M15, DECISIONS D54): microphone → another person's or a
character's voice, on onnxruntime, no PyTorch.

Three ONNX models per block (all checked against RVC's own code, see the spike notes in D54):
- ContentVec (`contentvec_768l12.onnx`): WHAT is said, 768 features per 20 ms of 16 kHz audio;
- RMVPE (`rmvpe.onnx`): the pitch (F0) contour, 10 ms frames from a 128-band log-mel spectrum;
- the voice (`voices/<id>/voice.onnx`, converted on import): synthesizes those words with that
  pitch in the target voice.
Optional `voice.index` (faiss): each ContentVec frame is blended with its 8 nearest frames of
the voice's training data ("Similarity"): less of the speaker's own accent leaks through.

Streaming follows RVC's real-time GUI (gui_v1.py, tools/rvc_for_realtime.py, tag 2.2.231006):
blocks of 0.25 s, 2.5 s of past context for ContentVec (pronunciation), pitch computed only for
the new audio and cached, only the new frames synthesized (`skip_head`), the output loudness
follows the microphone's (no hiss in pauses), and blocks are joined by SOLA: the best-matching
offset within 10 ms, then a 50 ms equal-power crossfade, so there are no clicks.

`RvcEffect` adapts this to the voice changer's 512-sample PortAudio callback: the callback only
copies audio in and out of buffers; a worker thread runs the models. The output is delayed by
a fixed `latency` (one block + measured compute time + margin), reported to lip sync and the
recorder.
"""

from __future__ import annotations

import contextlib
import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from faceswap.core.coreml_cache import is_cached, with_model_cache
from faceswap.core.errors import FaceSwapError, ModelNotFoundError
from faceswap.core.ort_options import session_options

logger = logging.getLogger(__name__)

Audio = NDArray[np.float32]

CONTENTVEC_FILE = "contentvec_768l12.onnx"
RMVPE_FILE = "rmvpe.onnx"
BASE_FILES = (CONTENTVEC_FILE, RMVPE_FILE)

SR_16K = 16_000
HOP_16K = 160  # 10 ms: pitch frames and synthesis frames
DEVICE_SR = 48_000

BLOCK_S = 0.25  # RVC real-time defaults
CROSSFADE_S = 0.05
EXTRA_S = 2.5  # past audio ContentVec sees for every block
SOLA_SEARCH_S = 0.01
INDEX_K = 8
F0_MIN, F0_MAX = 50.0, 1100.0
F0_MEL_MIN = 1127.0 * math.log(1.0 + F0_MIN / 700.0)
F0_MEL_MAX = 1127.0 * math.log(1.0 + F0_MAX / 700.0)
F0_THRESHOLD = 0.03  # RMVPE voicing threshold (RVC's)
RMS_MIX = 0.0  # 0 = the output loudness follows the microphone's exactly (RVC's default)
LATENCY_MARGIN_S = 0.04
LATE_LOG_EVERY_S = 10.0  # at most one "can't keep up" log line per this many seconds
WARMUP_RUNS = 2  # untimed blocks after loading
TIMED_RUNS = 3  # blocks whose worst compute time sets the delay
SIMILARITY_DEFAULT = 0.5
# RVC's `protect`: on unvoiced frames (consonants like s/t/k, breaths) the index replaces at most
# this share of your features: the index's nearest frames there are often pauses or vowels, and
# a high Similarity would swallow those consonants.
PROTECT = 0.33


class RvcError(FaceSwapError):
    """The AI voice cannot run (base models missing, voice broken…)."""


# --------------------------------------------------------------------- signal helpers (numpy)


def _hz_to_mel(f: float) -> float:
    return 2595.0 * math.log10(1.0 + f / 700.0)


def _mel_to_hz(m: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(700.0 * (10.0 ** (m / 2595.0) - 1.0))


def mel_filters(
    sr: int = SR_16K, n_fft: int = 1024, n_mels: int = 128, fmin: float = 30.0, fmax: float = 8000
) -> NDArray[np.float32]:
    """= librosa.filters.mel(htk=True, norm='slaney'): RMVPE's mel bank (no librosa needed)."""
    fft_freqs = np.linspace(0.0, sr / 2.0, 1 + n_fft // 2)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights.astype(np.float32)


_MEL = mel_filters()
_HANN_1024 = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(1024) / 1024)).astype(np.float32)
_CENTS = np.pad(20.0 * np.arange(360) + 1997.3794084376191, (4, 4))


def log_mel(x16: Audio) -> Audio:
    """RMVPE input: (128, frames) log-mel, n_fft 1024, hop 160, centered (torch.stft-like)."""
    x = np.pad(x16, 512, mode="reflect")
    n = 1 + (len(x) - 1024) // HOP_16K
    frames = np.lib.stride_tricks.sliding_window_view(x, 1024)[::HOP_16K][:n]
    magnitude = np.abs(np.fft.rfft(frames * _HANN_1024, axis=1)).T
    return np.log(np.maximum(_MEL @ magnitude, 1e-5)).astype(np.float32)


def decode_f0(
    salience: NDArray[np.float32], threshold: float = F0_THRESHOLD
) -> NDArray[np.float64]:
    """RMVPE's 360 pitch bins → Hz (local weighted average around the peak); 0 = unvoiced."""
    center = np.argmax(salience, axis=1) + 4
    padded = np.pad(salience, ((0, 0), (4, 4)))
    window = center[:, None] + np.arange(-4, 5)[None, :]
    weights = np.take_along_axis(padded, window, axis=1)
    cents = (weights * _CENTS[window]).sum(1) / np.maximum(weights.sum(1), 1e-9)
    cents[padded.max(1) <= threshold] = 0.0
    f0 = 10.0 * 2.0 ** (cents / 1200.0)
    f0[f0 == 10.0] = 0.0
    return np.asarray(f0)


def f0_to_coarse(f0: NDArray[np.float64]) -> NDArray[np.int64]:
    """Hz → RVC's 1..255 mel-scaled pitch tokens (1 = unvoiced)."""
    mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    voiced = mel > 0
    mel[voiced] = (mel[voiced] - F0_MEL_MIN) * 254.0 / (F0_MEL_MAX - F0_MEL_MIN) + 1.0
    return np.rint(np.clip(mel, 1.0, 255.0)).astype(np.int64)


def frame_rms(x: Audio, frame: int, hop: int) -> Audio:
    """= librosa.feature.rms(center=True, pad_mode='constant')."""
    padded = np.pad(x, frame // 2)
    n = 1 + (len(padded) - frame) // hop
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop][:n]
    return np.asarray(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)), np.float32)


def _stretch(values: Audio, size: int) -> Audio:
    """Linear interpolation to `size` points (as RVC: align_corners interpolate, last cut)."""
    if len(values) == 1:
        return np.full(size, values[0], np.float32)
    grid = np.linspace(0.0, len(values) - 1, size + 1)[:-1]
    return np.interp(grid, np.arange(len(values)), values).astype(np.float32)


def resample(x: Audio, src: int, dst: int) -> Audio:
    if src == dst:
        return x
    from scipy.signal import resample_poly

    g = math.gcd(src, dst)
    return np.asarray(resample_poly(x, dst // g, src // g), np.float32)


# --------------------------------------------------------------------- models


def window_16k(
    block_s: float = BLOCK_S, extra_s: float = EXTRA_S, crossfade_s: float = CROSSFADE_S
) -> int:
    """Samples of 16 kHz audio ContentVec gets per block (fixed: lets CoreML compile it)."""
    frames = sum(round(t * 100) for t in (extra_s, crossfade_s, SOLA_SEARCH_S, block_s))
    return HOP_16K * frames


Providers = Sequence[Any]  # onnxruntime provider names or (name, options) pairs
CPU: Providers = ("CPUExecutionProvider",)


# CoreML on the GPU; the compiled model is cached on disk (the first compile takes ~75 s, D56).
COREML_GPU_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}
COREML_GPU: Providers = (("CoreMLExecutionProvider", COREML_GPU_OPTIONS), "CPUExecutionProvider")


def _session(path: Path, providers: Providers, fixed: dict[str, int] | None = None) -> Any:
    import onnxruntime as ort

    if not path.is_file():
        raise ModelNotFoundError(f"Missing model file: {path}")
    options = session_options()
    for name, value in (fixed or {}).items():
        options.add_free_dimension_override_by_name(name, value)
    cached = with_model_cache(providers, path, fixed_dims=fixed)
    session = ort.InferenceSession(str(path), options, providers=cached)
    logger.info("%s: %s", path.name, session.get_providers()[0])
    return session


@dataclass
class BaseModels:
    """ContentVec + RMVPE: shared by all voices, loaded once.

    ContentVec runs on the GPU with a fixed input length (`window`): 20 ms instead of 87 ms on
    the CPU per 2.8 s window, same output (cosine 1.0000, D54). CoreML cannot compile it with a
    free length, so `window` must be the streaming window; a CPU session serves other lengths.
    RMVPE stays on the CPU (13 ms; the GPU gives 12 ms and is busy with the face swap)."""

    contentvec: Any
    rmvpe: Any
    window: int | None = None
    _contentvec_any: Any = None
    _models_dir: Path | None = None

    @staticmethod
    def compiled_before(models_dir: Path, window: int) -> bool:
        """False: loading ContentVec for the GPU compiles it first (~75 s on an M3 Pro)."""
        fixed = {"batch": 1, "time": window}
        return is_cached(models_dir / CONTENTVEC_FILE, COREML_GPU_OPTIONS, fixed_dims=fixed)

    @classmethod
    def load(cls, models_dir: Path, window: int | None = None) -> BaseModels:
        """`window`: ContentVec on the GPU for that input length, else everything on the CPU."""
        rmvpe = _session(models_dir / RMVPE_FILE, CPU)
        path = models_dir / CONTENTVEC_FILE
        if window is not None:
            try:
                fixed = {"batch": 1, "time": window}
                gpu = _session(path, COREML_GPU, fixed)
                return cls(gpu, rmvpe, window, _models_dir=models_dir)
            except Exception:  # CoreML refused: CPU is slower but works
                logger.exception("ContentVec on CoreML failed, using the CPU")
        return cls(_session(path, CPU), rmvpe, None, _models_dir=models_dir)

    def features(self, x16: Audio) -> NDArray[np.float32]:
        """(frames at 50 Hz, 768)"""
        session = self.contentvec
        if self.window is not None and len(x16) != self.window:
            if self._contentvec_any is None:  # rare (offline use): a CPU session on demand
                assert self._models_dir is not None
                self._contentvec_any = _session(self._models_dir / CONTENTVEC_FILE, CPU)
            session = self._contentvec_any
        out = session.run(
            None,
            {
                "input_values": x16[None].astype(np.float32),
                "attention_mask": np.ones((1, len(x16)), np.int64),
            },
        )[0]
        return np.asarray(out[0], np.float32)

    def pitch(self, x16: Audio) -> NDArray[np.float64]:
        """Hz per 10 ms frame (len(x16) // 160 + 1 frames), 0 = unvoiced."""
        mel = log_mel(x16)
        n = mel.shape[1]
        pad = 32 * ((n - 1) // 32 + 1) - n  # RMVPE's U-Net needs a multiple of 32 frames
        mel = np.pad(mel, ((0, 0), (0, pad)))[None]
        salience = self.rmvpe.run(None, {"input": mel})[0][0][:n]
        return decode_f0(np.asarray(salience, np.float32))


class VoiceIndex:
    """faiss index of the voice's training features: feats → blend with the 8 nearest."""

    def __init__(self, path: Path) -> None:
        import faiss

        self.index = faiss.read_index(str(path))
        self.vectors = np.asarray(self.index.reconstruct_n(0, self.index.ntotal), np.float32)

    def blend(self, feats: NDArray[np.float32], rate: float) -> NDArray[np.float32]:
        score, ids = self.index.search(np.ascontiguousarray(feats, np.float32), INDEX_K)
        found = ids >= 0
        weight = np.where(found, 1.0 / np.maximum(score, 1e-6) ** 2, 0.0)
        weight /= np.maximum(weight.sum(axis=1, keepdims=True), 1e-12)
        nearest = (self.vectors[np.where(found, ids, 0)] * weight[..., None]).sum(axis=1)
        return np.asarray(rate * nearest + (1.0 - rate) * feats, np.float32)


class Voice:
    """One converted voice: its ONNX synthesizer (+ optional index)."""

    def __init__(
        self,
        model: Path,
        sample_rate: int,
        index: Path | None = None,
        providers: Providers = CPU,
    ) -> None:
        # The voice stays on the CPU (86 ms per block): CoreML cannot build the synthesizer
        # (dynamic synthesis start `skip_head`), checked with fixed input shapes too (D54).
        self.session = _session(model, providers)
        self.sample_rate = sample_rate
        rnd = next(i for i in self.session.get_inputs() if i.name == "rnd")
        self.noise_channels = rnd.shape[1] if isinstance(rnd.shape[1], int) else 192
        self.index = VoiceIndex(index) if index is not None else None

    def synthesize(
        self, feats100: NDArray[np.float32], f0: NDArray[np.float64], skip_head: int
    ) -> Audio:
        """feats at 100 Hz (frames, 768) + f0 per frame → audio of frames[skip_head:]."""
        n = len(feats100)
        out = self.session.run(
            None,
            {
                "phone": feats100[None].astype(np.float32),
                "phone_lengths": np.array([n], np.int64),
                "pitch": f0_to_coarse(f0)[None],
                "pitchf": f0[None].astype(np.float32),
                "ds": np.array([0], np.int64),
                "rnd": np.random.randn(1, self.noise_channels, n).astype(np.float32),
                "skip_head": np.array([skip_head], np.int64),
            },
        )[0]
        return np.asarray(out, np.float32).reshape(-1)


# --------------------------------------------------------------------- streaming


class RvcStream:
    """RVC's real-time algorithm on blocks of exactly `block` samples at `sr` (48 kHz)."""

    def __init__(
        self,
        base: BaseModels,
        voice: Voice,
        sr: int = DEVICE_SR,
        block_s: float = BLOCK_S,
        extra_s: float = EXTRA_S,
        crossfade_s: float = CROSSFADE_S,
    ) -> None:
        self.base, self.voice, self.sr = base, voice, sr
        self.semitones = 0.0
        self.similarity = SIMILARITY_DEFAULT
        zc = sr // 100  # samples per 10 ms
        self.zc = zc
        self.block = round(block_s * 100) * zc
        self.crossfade = round(crossfade_s * 100) * zc
        self.sola_search = round(SOLA_SEARCH_S * 100) * zc
        self.extra = round(extra_s * 100) * zc
        total = self.extra + self.crossfade + self.sola_search + self.block
        self.block_16k = HOP_16K * self.block // zc
        self.input = np.zeros(total, np.float32)
        self.input_16k = np.zeros(HOP_16K * total // zc, np.float32)
        self.pitch_cache = np.zeros(total // zc, np.float64)  # Hz per 10 ms frame (before key)
        self.sola_buffer = np.zeros(self.crossfade, np.float32)
        self.valid_rate = 1.0 - (self.extra - 1) / total
        f0_frames = self.block_16k + 800
        self.f0_window = 5120 * ((f0_frames - 1) // 5120 + 1) - HOP_16K
        fade = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, self.crossfade)) ** 2
        self.fade_in = fade.astype(np.float32)
        self.fade_out = (1.0 - fade).astype(np.float32)
        self.timings: dict[str, float] = {}

    @property
    def added_delay(self) -> int:
        """Samples between an input sample and its output inside the algorithm (SOLA tail)."""
        return self.crossfade + self.sola_search // 2

    def process(self, block: Audio) -> Audio:
        assert len(block) == self.block, (len(block), self.block)
        t0 = time.perf_counter()
        b, zc = self.block, self.zc
        self.input[:-b] = self.input[b:]
        self.input[-b:] = block
        b16 = self.block_16k
        self.input_16k[:-b16] = self.input_16k[b16:]
        # Resample the new block with 20 ms of history; drop the first 10 ms (filter edge).
        fresh = resample(self.input[-b - 2 * zc :], self.sr, SR_16K)
        self.input_16k[-b16 - HOP_16K :] = fresh[HOP_16K:][: b16 + HOP_16K]

        feats = self.base.features(self.input_16k)
        feats = np.concatenate([feats[:1], feats])  # RVC pads one frame at the start
        t1 = time.perf_counter()
        index = self.voice.index
        own100: NDArray[np.float32] | None = None
        if index is not None and self.similarity > 0:
            tail = int(self.valid_rate * len(feats))
            if self.similarity > PROTECT:
                own100 = np.repeat(feats, 2, axis=0)
            feats[-tail:] = index.blend(feats[-tail:], self.similarity)
        feats100 = np.repeat(feats, 2, axis=0)
        t2 = time.perf_counter()

        f0 = self.base.pitch(self.input_16k[-self.f0_window :])
        start = b16 // HOP_16K
        cache = self.pitch_cache
        end = len(cache) - (len(f0) - 4) + start
        cache[:] = np.concatenate([cache[start:end], f0[3:-1]])
        n = min(len(feats100), len(cache))
        pitch = cache[:n] * 2.0 ** (self.semitones / 12.0)
        if own100 is not None:
            protect_consonants(feats100[:n], own100[:n], pitch, self.similarity)
        t3 = time.perf_counter()

        skip = int(n * (1.0 - self.valid_rate))
        out = self.voice.synthesize(feats100[:n], pitch, skip)
        out = resample(out, self.voice.sample_rate, self.sr)
        need = self.crossfade + self.sola_search + b
        out = out[-need:] if len(out) >= need else np.pad(out, (need - len(out), 0))
        t4 = time.perf_counter()

        # Loudness follows the microphone (silent pauses stay silent).
        rms_in = frame_rms(self.input_16k[-HOP_16K * len(out) // zc :], 640, HOP_16K)
        rms_out = frame_rms(out, 4 * zc, zc)
        gain = (_stretch(rms_in, len(out)) / np.maximum(_stretch(rms_out, len(out)), 1e-3)) ** (
            1.0 - RMS_MIX
        )
        out = (out * gain).astype(np.float32)

        # SOLA: the offset where the new audio best continues the previous block's tail.
        head = out[: self.crossfade + self.sola_search]
        nom = np.correlate(head, self.sola_buffer, "valid")
        den = np.sqrt(np.convolve(head**2, np.ones(self.crossfade), "valid") + 1e-8)
        offset = int(np.argmax(nom / den))
        out = out[offset : offset + b + self.crossfade].copy()
        out[: self.crossfade] = (
            out[: self.crossfade] * self.fade_in + self.sola_buffer * self.fade_out
        )
        self.sola_buffer[:] = out[-self.crossfade :]
        t5 = time.perf_counter()
        self.timings = {
            "contentvec": t1 - t0,
            "index": t2 - t1,
            "pitch": t3 - t2,
            "voice": t4 - t3,
            "mix": t5 - t4,
            "total": t5 - t0,
        }
        return np.clip(out[:b], -1.0, 1.0)


def protect_consonants(
    feats100: NDArray[np.float32],
    own100: NDArray[np.float32],
    f0: NDArray[np.float64],
    similarity: float,
) -> None:
    """In place, all three of the same length: on unvoiced frames (f0 == 0) bring the index's
    share down from `similarity` to `PROTECT` (RVC's `protect`). `own100`: before blending."""
    unvoiced = f0 <= 0
    if similarity <= PROTECT or not unvoiced.any():
        return
    blended, own = feats100[unvoiced], own100[unvoiced]
    # blended = s*nearest + (1-s)*own → wanted: PROTECT*nearest + (1-PROTECT)*own
    feats100[unvoiced] = own + (blended - own) * (PROTECT / similarity)


def convert_like_live(stream: RvcStream, x: Audio) -> Audio:
    """Run a recorded clip (at `stream.sr`) through the live algorithm: what a call would
    hear, without the delay. For the Test button."""
    b = stream.block
    tail = stream.added_delay
    padded = np.concatenate([np.asarray(x, np.float32), np.zeros(tail + b, np.float32)])
    padded = padded[: len(padded) - len(padded) % b]
    out = np.concatenate([stream.process(padded[i : i + b]) for i in range(0, len(padded), b)])
    return np.asarray(out[tail : tail + len(x)], np.float32)


class RvcEffect:
    """Voice-changer effect with RVC: `process(block)` of any size returns as many samples,
    delayed by `latency` samples. The models run in a worker thread; this side only copies.

    If the worker is late (the Mac is busy), the missing output is silence and `underruns`
    counts it; the delay then grows by that much (nothing is dropped)."""

    active = True

    def __init__(
        self,
        stream: RvcStream,
        warmup: int = WARMUP_RUNS,
        timed: int = TIMED_RUNS,
        on_run: Callable[[int, int], None] | None = None,
    ) -> None:
        """`on_run(done, total)` is called before each warm-up run (progress)."""
        self.stream = stream
        self.sample_rate = stream.sr
        block = stream.block
        self._block = block
        # The first runs are slow (CoreML loads its compiled model, allocators warm up: 755 ms
        # measured), so they are not timed; the delay is set from the next runs' worst time.
        silence = np.zeros(block, np.float32)
        runs = warmup + max(1, timed)
        worst = 0.0
        for i in range(runs):
            if on_run is not None:
                on_run(i, runs)
            stream.process(silence)
            if i >= warmup:
                worst = max(worst, stream.timings["total"])
        self.compute_s = worst
        prefill = block + int((worst + LATENCY_MARGIN_S) * stream.sr)
        self.latency = prefill + stream.added_delay
        self._prefill = prefill
        self._pending = np.zeros(0, np.float32)
        self._out = np.zeros(prefill, np.float32)
        self._out_lock = threading.Lock()
        self._jobs: queue.Queue[Audio | None] = queue.Queue(maxsize=8)
        self.underruns = 0
        self.dropped = 0
        self.late_at = 0.0  # time.monotonic() of the last underrun (0: never)
        self._logged_underruns = 0
        self._logged_at = 0.0
        self.last_timings: dict[str, float] = {}
        self._thread = threading.Thread(target=self._work, name="rvc-voice", daemon=True)
        self._thread.start()
        logger.info(
            "AI voice ready: block %d ms, compute %.0f ms, latency %d ms",
            1000 * block // stream.sr,
            worst * 1000,
            1000 * self.latency // stream.sr,
        )

    @property
    def semitones(self) -> float:
        return self.stream.semitones

    @semitones.setter
    def semitones(self, value: float) -> None:
        self.stream.semitones = float(value)

    @property
    def similarity(self) -> float:
        return self.stream.similarity

    @similarity.setter
    def similarity(self, value: float) -> None:
        self.stream.similarity = float(value)

    def reset(self) -> None:
        """Nothing to do: RVC keeps running at 0 semitones too (it is never bypassed)."""

    def process(self, block: Audio) -> Audio:
        """Audio thread: queue the input, return the same number of output samples."""
        data = np.concatenate([self._pending, np.asarray(block, np.float32).reshape(-1)])
        b = self._block
        while len(data) >= b:
            try:
                self._jobs.put_nowait(data[:b].copy())
            except queue.Full:
                self.dropped += 1  # the worker is far behind: skip a block (a short gap)
            data = data[b:]
        self._pending = data
        n = len(block)
        with self._out_lock:
            have = min(n, len(self._out))
            out = self._out[:have]
            self._out = self._out[have:]
        if have < n:
            self.underruns += 1
            self.late_at = time.monotonic()
            out = np.concatenate([out, np.zeros(n - have, np.float32)])
        return out

    def close(self) -> None:
        with contextlib.suppress(queue.Full):
            self._jobs.put(None, timeout=1.0)
        self._thread.join(timeout=2.0)

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                out = self.stream.process(job)
            except Exception:
                logger.exception("AI voice block failed")
                out = np.zeros(self._block, np.float32)
            self.last_timings = self.stream.timings
            with self._out_lock:
                self._out = np.concatenate([self._out, out])
            self._log_if_late()

    def is_late(self, within_s: float) -> bool:
        """The output had gaps in the last `within_s` seconds (the models can't keep up)."""
        return self.late_at > 0 and time.monotonic() - self.late_at < within_s

    def _log_if_late(self) -> None:
        now = time.monotonic()
        if self.underruns == self._logged_underruns or now - self._logged_at < LATE_LOG_EVERY_S:
            return
        logger.warning(
            "AI voice can't keep up: %d gaps (%d blocks skipped) so far; last block %.0f ms "
            "for %.0f ms of audio",
            self.underruns,
            self.dropped,
            1000 * self.last_timings.get("total", 0.0),
            1000 * self._block / self.sample_rate,
        )
        self._logged_underruns, self._logged_at = self.underruns, now


def missing_base_models(models_dir: Path) -> list[str]:
    return [name for name in BASE_FILES if not (models_dir / name).is_file()]


EffectFactory = Callable[[], RvcEffect]
