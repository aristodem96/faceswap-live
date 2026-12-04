from __future__ import annotations

import itertools
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from faceswap.core import rvc

MODELS = Path(__file__).resolve().parents[1] / "models"


def test_window_matches_the_stream_buffers() -> None:
    assert rvc.window_16k() == 44_960  # 2.81 s: ContentVec compiles for exactly this length
    stream = rvc.RvcStream(FakeBase(), FakeVoice())  # type: ignore[arg-type]
    assert len(stream.input_16k) == rvc.window_16k()


def test_mel_bank_shape_and_log_mel_frames() -> None:
    bank = rvc.mel_filters()
    assert bank.shape == (128, 513) and (bank >= 0).all()
    assert (bank.sum(axis=1) > 0).all()  # every band covers some FFT bins
    assert rvc.log_mel(np.zeros(4960, np.float32)).shape == (128, 32)  # RMVPE's block size


def test_decode_f0_reads_the_peak_and_respects_the_threshold() -> None:
    salience = np.zeros((3, 360), np.float32)
    salience[0, 100] = 0.9
    salience[1, 100] = 0.02  # below RVC's 0.03 threshold: unvoiced
    f0 = rvc.decode_f0(salience)
    assert f0[0] == pytest.approx(10 * 2 ** ((20 * 100 + 1997.3794084376191) / 1200), rel=1e-6)
    assert f0[1] == 0.0 and f0[2] == 0.0


def test_f0_to_coarse_range() -> None:
    coarse = rvc.f0_to_coarse(np.array([0.0, 50.0, 220.0, 1100.0, 3000.0]))
    assert coarse.tolist()[0] == 1 and coarse[1] == 1 and coarse[3] == 255 and coarse[4] == 255
    assert 1 < coarse[2] < 255


def test_frame_rms_of_a_constant() -> None:
    rms = rvc.frame_rms(np.full(4800, 0.5, np.float32), 640, 160)
    assert np.allclose(rms[4:-4], 0.5)  # edges are zero-padded


def test_protect_consonants_limits_the_index_on_unvoiced_frames_only() -> None:
    own = np.zeros((4, 2), np.float32)
    nearest = np.ones((4, 2), np.float32)
    s = 0.8
    feats = s * nearest + (1 - s) * own
    f0 = np.array([120.0, 0.0, 0.0, 200.0])
    rvc.protect_consonants(feats, own, f0, s)
    assert np.allclose(feats[[0, 3]], 0.8)  # voiced: the full Similarity
    assert np.allclose(feats[[1, 2]], rvc.PROTECT)  # consonants: mostly your own


class FakeBase:
    """ContentVec / RMVPE stand-ins with the real frame counts."""

    def __init__(self) -> None:
        self.feature_lengths: list[int] = []

    def features(self, x16: Any) -> Any:
        self.feature_lengths.append(len(x16))
        return np.zeros(((len(x16) - 400) // 320 + 1, 768), np.float32)

    def pitch(self, x16: Any) -> Any:
        return np.full(len(x16) // 160 + 1, 200.0)


class FakeVoice:
    """Synthesizes a continuous 200 Hz sine (so block joins can be checked) at 40 kHz."""

    sample_rate = 40_000
    index = None

    def __init__(self) -> None:
        self.t = 0
        self.calls: list[tuple[int, int]] = []

    def synthesize(self, feats100: Any, f0: Any, skip_head: int) -> Any:
        self.calls.append((len(feats100), skip_head))
        n = (len(feats100) - skip_head) * self.sample_rate // 100
        block = self.sample_rate // 4  # the stream advances 0.25 s per call
        start = self.t + block - n  # the newest sample lines up with "now"
        self.t += block
        t = (start + np.arange(n)) / self.sample_rate
        return (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


def test_stream_synthesizes_only_the_new_frames_and_joins_without_clicks() -> None:
    base, voice = FakeBase(), FakeVoice()
    stream = rvc.RvcStream(base, voice)  # type: ignore[arg-type]
    speech = np.full(stream.block, 0.1, np.float32)  # loud enough: the gain follows the mic
    out = np.concatenate([stream.process(speech) for _ in range(12)])
    assert len(out) == 12 * stream.block and np.isfinite(out).all()
    frames, skip = voice.calls[-1]
    assert frames == 281 and frames - skip == 32  # 0.32 s synthesized of a 2.81 s window
    assert set(base.feature_lengths) == {rvc.window_16k()}  # fixed length (CoreML)
    steady = out[6 * stream.block :]
    # SOLA joins the blocks of the continuous sine: no jumps bigger than the sine's own slope.
    max_step = 2 * np.pi * 200 / 48_000 * np.abs(steady).max() * 1.5
    assert np.abs(np.diff(steady)).max() < max_step


def test_stream_output_follows_the_microphone_loudness() -> None:
    stream = rvc.RvcStream(FakeBase(), FakeVoice())  # type: ignore[arg-type]
    for _ in range(6):
        stream.process(np.full(stream.block, 0.1, np.float32))
    quiet = np.concatenate([stream.process(np.zeros(stream.block, np.float32)) for _ in range(3)])
    assert np.abs(quiet[-stream.block :]).max() < 1e-3  # pauses stay silent


class EchoStream:
    """RvcStream stand-in: returns its input (so the effect's delay can be measured)."""

    sr = 48_000
    block = 12_000
    added_delay = 0

    def __init__(self) -> None:
        self.timings = {"total": 0.01}
        self.semitones = 0.0
        self.similarity = 0.5

    def process(self, block: Any) -> Any:
        return block.copy()


def test_effect_returns_every_block_and_delays_by_its_latency() -> None:
    runs: list[tuple[int, int]] = []
    effect = rvc.RvcEffect(EchoStream(), warmup=1, timed=1, on_run=lambda *a: runs.append(a))  # type: ignore[arg-type]
    assert runs == [(0, 2), (1, 2)]  # progress before each warm-up run
    assert effect.latency == effect._prefill  # block + measured compute + margin
    x = np.zeros(48_000, np.float32)
    x[1000] = 1.0
    out = []
    for i in range(0, len(x), 512):
        out.append(effect.process(x[i : i + 512]))
        deadline = time.monotonic() + 1.0
        while not effect._jobs.empty() and time.monotonic() < deadline:
            time.sleep(0.001)  # let the worker catch up (a real call has ~120 ms of slack)
        time.sleep(0.0005)
    y = np.concatenate(out)
    assert len(y) == len(x)
    assert int(np.argmax(y)) == 1000 + effect.latency
    assert effect.underruns == 0 and effect.dropped == 0
    effect.semitones, effect.similarity = 5, 0.2
    assert effect.stream.semitones == 5 and effect.stream.similarity == 0.2
    effect.close()


def test_effect_reports_when_it_cannot_keep_up() -> None:
    stream = EchoStream()
    effect = rvc.RvcEffect(stream, warmup=0, timed=1)  # type: ignore[arg-type]
    assert not effect.is_late(1.0)
    release = threading.Event()
    stream.process = lambda block: (release.wait(2.0), block.copy())[1]  # type: ignore[method-assign]
    # The worker is stuck: asking for more than the prefill leaves a gap.
    effect.process(np.zeros(effect._prefill + 512, np.float32))
    release.set()
    assert effect.underruns == 1 and effect.is_late(1.0)
    effect.close()


def test_session_options_turn_off_spinning() -> None:
    from faceswap.core.ort_options import SPIN_KEYS, session_options

    options = session_options()
    assert [options.get_session_config_entry(k) for k in SPIN_KEYS] == ["0", "0"]


def test_convert_like_live_returns_the_clip_length() -> None:
    stream = rvc.RvcStream(FakeBase(), FakeVoice())  # type: ignore[arg-type]
    clip = np.full(30_000, 0.1, np.float32)
    assert len(rvc.convert_like_live(stream, clip)) == 30_000


def test_missing_base_models(tmp_path: Path) -> None:
    assert rvc.missing_base_models(tmp_path) == list(rvc.BASE_FILES)


needs_models = pytest.mark.skipif(
    not (MODELS / rvc.RMVPE_FILE).is_file() or not (MODELS / rvc.CONTENTVEC_FILE).is_file(),
    reason="RVC base models not downloaded",
)


@pytest.mark.models
@needs_models
def test_rmvpe_finds_the_pitch_of_a_tone() -> None:
    base = rvc.BaseModels.load(MODELS)  # CPU: no CoreML compile in tests
    t = np.arange(16_000) / 16_000
    f0 = base.pitch((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    assert float(np.median(f0[f0 > 0])) == pytest.approx(220, rel=0.01)
    features = base.features(np.zeros(16_000, np.float32))
    assert features.shape == (49, 768)


def test_create_effect_reports_stages_up_to_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from faceswap.core import ai_voice

    voices = ai_voice.AiVoices(tmp_path)
    monkeypatch.setattr(voices, "missing_base", lambda: [])
    monkeypatch.setattr(voices, "base", lambda: None)
    monkeypatch.setattr(voices, "stream", lambda *a: EchoStream())
    monkeypatch.setattr(ai_voice.BaseModels, "compiled_before", staticmethod(lambda *a: False))
    stages: list[Any] = []
    effect = voices.create_effect("v", 0, 0.5, progress=stages.append)
    effect.close()
    assert "once" in stages[0].text and stages[0].expected_s > 30  # the long first compile
    assert stages[-1].end == pytest.approx(1.0)
    assert all(a.end <= b.start + 1e-9 for a, b in itertools.pairwise(stages))
