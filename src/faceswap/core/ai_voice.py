"""AI voice service for the window (M15, DECISIONS D54): downloads, voice list, loading the live
effect, the Test clip and adding voices. No Qt: the window calls the slow methods from worker
threads and gets results through its signal bridge.
"""

from __future__ import annotations

import logging
import tempfile
import threading
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from faceswap.core.errors import FaceSwapError
from faceswap.core.model_catalog import (
    DownloadCancelled,
    DownloadError,
    ModelSpec,
    download,
    install,
    is_installed,
)
from faceswap.core.rvc import (
    CONTENTVEC_FILE,
    DEVICE_SR,
    RMVPE_FILE,
    BaseModels,
    RvcEffect,
    RvcStream,
    Voice,
    convert_like_live,
    window_16k,
)
from faceswap.core.voice_library import (
    VoiceInfo,
    clean_stale_imports,
    import_voice,
    list_voices,
)

logger = logging.getLogger(__name__)

CONTENTVEC = ModelSpec(
    name="contentvec_768l12",
    url="https://huggingface.co/voiceclonnx/rvc/resolve/main/contentvec_768l12.onnx",
    size=377_755_911,
    sha256="cbddd8fa9352b3128df6359e2e3da6be0f9072e768e51e3efc3004e5030ea97f",
    kind="file",
    expected_files=(CONTENTVEC_FILE,),
    license="MIT (RVC-Project; ContentVec)",
    description="Recognizes what you say (any voice, any language): needed by every AI voice.",
    title="ContentVec speech features",
)
RMVPE = ModelSpec(
    name="rmvpe",
    url="https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx",
    size=361_688_443,
    sha256="5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd",
    kind="file",
    expected_files=(RMVPE_FILE,),
    license="MIT (RVC-Project)",
    description="Follows your intonation (pitch): needed by every AI voice.",
    title="RMVPE pitch tracker",
)
BASE_SPECS = (CONTENTVEC, RMVPE)

TSUKUYOMI_CREDIT = (
    "Voice: つくよみちゃん公式RVCモデル (Tsukuyomi-chan official RVC model, © Rei Yumesaki) "
    "https://tyc.rei-yumesaki.net/work/software/rvc/"
)
TSUKUYOMI = ModelSpec(
    name="tsukuyomi-chan",
    url="https://tyc.rei-yumesaki.net/files/voice/tyc-rvc.zip",
    size=255_700_053,
    sha256="1207590e7bac95bbbdeeced54714933390d73f0f7795a8f97fa1be60e542f201",
    kind="voice-zip",
    expected_files=("voices/tsukuyomi-chan/voice.onnx",),
    license=(
        "Free character voice by Rei Yumesaki: voice changing allowed (also live and "
        "commercial); not for political activity or attacking real people; credit required. "
        "Terms: https://tyc.rei-yumesaki.net/work/software/rvc/terms/"
    ),
    description="A ready female anime-style voice (Japanese character, works with any "
    "language). The app installs variant 通常1 (normal 1). Male voices: Pitch +12.",
    title="Tsukuyomi-chan voice",
)
TSUKUYOMI_MEMBER = "01"  # the zip's 5 variants start with 01..05; 01 = 通常1 (normal 1)
TSUKUYOMI_NAME = "Tsukuyomi-chan"

PREVIEW_S = 4.0


@dataclass(frozen=True, slots=True)
class LoadProgress:
    """One loading stage: the bar goes from `start` to `end` (0..1) in about `expected_s`."""

    start: float
    end: float
    text: str
    expected_s: float


ProgressCallback = Callable[[LoadProgress], None]


class AiVoiceError(FaceSwapError):
    """The AI voice cannot start (models missing, voice broken…)."""


def _install_tsukuyomi(
    spec: ModelSpec,
    models_dir: Path,
    progress: Callable[[int, int], None] | None,
    cancel: threading.Event | None,
) -> None:
    with tempfile.TemporaryDirectory(prefix=".download-", dir=models_dir) as tmp:
        archive = Path(tmp) / spec.filename
        digest = download(spec, archive, progress, cancel)
        if digest != spec.sha256:
            raise DownloadError(f"{spec.title}: SHA256 mismatch (file corrupted or replaced)")
        with zipfile.ZipFile(archive) as zf:
            member = next(
                (
                    info
                    for info in zf.infolist()
                    if info.filename.lower().endswith(".pth")
                    and Path(info.filename).name.startswith(TSUKUYOMI_MEMBER)
                ),
                None,
            )
            if member is None:
                raise DownloadError(f"{spec.title}: the voice file is missing in the archive")
            pth = Path(tmp) / "tsukuyomi_normal1.pth"
            pth.write_bytes(zf.read(member))
        import_voice(
            models_dir,
            pth,
            TSUKUYOMI_NAME,
            consent="Official free character voice; the author allows voice changing (terms).",
            credit=TSUKUYOMI_CREDIT,
            source=spec.url,
        )


def install_voice_files(
    specs: Iterable[ModelSpec],
    models_dir: Path,
    progress: Callable[[ModelSpec, int, int], None] | None = None,
    cancel: threading.Event | None = None,
) -> None:
    """Installer for the download dialog (same signature as model_catalog.install_all)."""
    for spec in specs:
        if is_installed(spec, models_dir):
            continue
        report = (lambda d, t, s=spec: progress(s, d, t)) if progress else None
        if spec.kind == "voice-zip":
            _install_tsukuyomi(spec, models_dir, report, cancel)
        else:
            install(spec, models_dir, report, cancel)
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled("Cancelled")


class AiVoices:
    """Shared base models (loaded once, on first use) + the user's voices."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        clean_stale_imports(models_dir)  # an import killed by a crash or quit leaves one
        self._base: BaseModels | None = None
        self._lock = threading.Lock()

    def missing_base(self) -> list[ModelSpec]:
        return [s for s in BASE_SPECS if not is_installed(s, self.models_dir)]

    def voices(self) -> list[VoiceInfo]:
        return list_voices(self.models_dir)

    def tsukuyomi_installed(self) -> bool:
        return is_installed(TSUKUYOMI, self.models_dir)

    def base(self) -> BaseModels:
        """Slow on first call (CoreML compiles ContentVec once, ~75 s; cached on disk)."""
        with self._lock:
            if self._base is None:
                if self.missing_base():
                    raise AiVoiceError("The AI voice models are not downloaded yet.")
                self._base = BaseModels.load(self.models_dir, window_16k())
            return self._base

    def _voice(self, voice_id: str) -> tuple[VoiceInfo, Voice]:
        info = next((v for v in self.voices() if v.id == voice_id), None)
        if info is None:
            raise AiVoiceError(f"Voice not found: {voice_id}")
        try:
            voice = Voice(
                info.model_path(self.models_dir), info.sample_rate, info.index_path(self.models_dir)
            )
        except Exception as exc:
            raise AiVoiceError(f"Cannot load the voice {info.name}: {exc}") from exc
        return info, voice

    def stream(self, voice_id: str, semitones: float, similarity: float) -> RvcStream:
        _info, voice = self._voice(voice_id)
        stream = RvcStream(self.base(), voice, DEVICE_SR)
        stream.semitones, stream.similarity = semitones, similarity
        return stream

    def create_effect(
        self,
        voice_id: str,
        semitones: float,
        similarity: float,
        progress: ProgressCallback | None = None,
    ) -> RvcEffect:
        """Blocking (loading + warm-up): call from a worker thread. `progress` gets each stage
        (called from this thread)."""

        def report(start: float, end: float, text: str, expected_s: float) -> None:
            if progress is not None:
                progress(LoadProgress(start, end, text, expected_s))

        start = 0.0
        if self._base is None and not self.missing_base():
            if BaseModels.compiled_before(self.models_dir, window_16k()):
                report(0.0, 0.3, "Loading the speech models", 3.0)
                start = 0.3
            else:  # CoreML compiles ContentVec for this Mac once (~75 s on an M3 Pro)
                report(0.0, 0.75, "Preparing the AI voice for this Mac (once, 1-2 min)", 80.0)
                start = 0.75
            self.base()
        report(start, start + 0.05, "Loading the voice", 1.0)
        stream = self.stream(voice_id, semitones, similarity)
        warm = start + 0.05

        def on_run(done: int, total: int) -> None:
            step = (1.0 - warm) / total
            report(warm + step * done, warm + step * (done + 1), "Warming up", 0.8 if done else 0.3)

        return RvcEffect(stream, on_run=on_run)

    def preview(
        self,
        voice_id: str,
        semitones: float,
        similarity: float,
        seconds: float = PREVIEW_S,
        on_record: Callable[[], None] | None = None,
    ) -> None:
        """Record from the real microphone, then play it in the AI voice exactly as the live
        algorithm makes it (a call hears the same). Blocking; run in a thread. `on_record` is
        called when recording starts (loading the models first can take a while)."""
        from faceswap.core import audio_io
        from faceswap.core.voice import real_microphone

        stream = self.stream(voice_id, semitones, similarity)
        mic = real_microphone()
        if on_record is not None:
            on_record()
        recorded = audio_io.record_clip(seconds, DEVICE_SR, mic.index if mic else None)
        audio_io.play_clip(convert_like_live(stream, recorded), DEVICE_SR)

    def add_voice(
        self,
        model: Path,
        name: str,
        *,
        consent: str,
        index: Path | None = None,
        credit: str = "",
    ) -> VoiceInfo:
        return import_voice(
            self.models_dir, model, name, consent=consent, index=index, credit=credit
        )
