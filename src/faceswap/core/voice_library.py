"""The user's AI voices (M15, DECISIONS D54): `models/voices/<id>/` holds `voice.onnx` (converted
from an RVC v2 `.pth`), optionally `voice.index` (faiss: makes the voice closer to the original)
and `voice.json` (name, sample rate, credit, where it came from, the consent note).

Adding a voice needs the user's confirmation that it is their own voice, a fictional or
synthetic voice they may use, or that the voice's owner agreed (D54): the app is for calls, and a
real person's voice without consent is impersonation.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
import time
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from faceswap.core.rvc_export import VoiceImportError

logger = logging.getLogger(__name__)

VOICES_DIR = "voices"
VOICE_FILE = "voice.onnx"
INDEX_FILE = "voice.index"
META_FILE = "voice.json"
IMPORT_PREFIX = ".import-"  # work folder of a running import (temp, removed when done)
MAX_ARCHIVE_BYTES = 2 << 30  # a voice .zip is ~100-300 MB; refuse zip bombs


@dataclass(frozen=True, slots=True)
class VoiceInfo:
    id: str  # folder name
    name: str
    sample_rate: int
    credit: str = ""  # shown in the app when the voice is used (license requirement)
    source: str = ""  # file name or URL it came from
    epochs: str = ""
    added: str = ""  # ISO date
    consent: str = ""  # what the user confirmed when adding it

    def folder(self, models_dir: Path) -> Path:
        return models_dir / VOICES_DIR / self.id

    def model_path(self, models_dir: Path) -> Path:
        return self.folder(models_dir) / VOICE_FILE

    def index_path(self, models_dir: Path) -> Path | None:
        path = self.folder(models_dir) / INDEX_FILE
        return path if path.is_file() else None


def list_voices(models_dir: Path) -> list[VoiceInfo]:
    """Installed voices, sorted by name. Broken folders are skipped (logged)."""
    root = models_dir / VOICES_DIR
    voices: list[VoiceInfo] = []
    if not root.is_dir():
        return voices
    for folder in sorted(root.iterdir()):
        meta = folder / META_FILE
        if not (folder / VOICE_FILE).is_file() or not meta.is_file():
            continue
        try:
            data = json.loads(meta.read_text("utf-8"))
            known = {k: v for k, v in data.items() if k in VoiceInfo.__dataclass_fields__}
            voices.append(VoiceInfo(**{**known, "id": folder.name}))
        except (OSError, ValueError, TypeError):
            logger.exception("Skipping broken voice folder %s", folder)
    return sorted(voices, key=lambda v: v.name.lower())


def find_voice(models_dir: Path, voice_id: str) -> VoiceInfo | None:
    return next((v for v in list_voices(models_dir) if v.id == voice_id), None)


def voice_id_for(name: str, existing: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "voice"
    candidate, n = base, 2
    while candidate in existing:
        candidate, n = f"{base}-{n}", n + 1
    return candidate


def _pick_from_archive(archive: Path, target: Path) -> tuple[Path, Path | None]:
    """Extract the voice `.pth` and its `.index` from a zip (names checked, nothing else)."""
    try:
        with zipfile.ZipFile(archive) as zf:
            members = [i for i in zf.infolist() if not i.is_dir()]
            if sum(i.file_size for i in members) > MAX_ARCHIVE_BYTES:
                raise VoiceImportError(f"{archive.name} is too large to be a voice model")
            pths = [i for i in members if i.filename.lower().endswith(".pth")]
            # RVC writes "trained_*.index" (no vectors) and "added_*.index" (the one to use).
            indexes = sorted(
                (i for i in members if i.filename.lower().endswith(".index")),
                key=lambda i: ("added" not in Path(i.filename).name.lower(), -i.file_size),
            )
            voice_pths = [
                i for i in pths if not re.match(r"^[GD]_\d+\.pth$", Path(i.filename).name)
            ]
            if not voice_pths:
                raise VoiceImportError(f"No RVC voice model (.pth) in {archive.name}")
            if len(voice_pths) > 1:
                names = ", ".join(Path(i.filename).name for i in voice_pths[:5])
                raise VoiceImportError(
                    f"{archive.name} holds several voices ({names}). Unzip it and add one .pth."
                )
            pth = target / "model.pth"
            pth.write_bytes(zf.read(voice_pths[0]))
            index = None
            if indexes:
                index = target / "model.index"
                index.write_bytes(zf.read(indexes[0]))
            return pth, index
    except zipfile.BadZipFile as exc:
        raise VoiceImportError(f"{archive.name} is not a valid zip file") from exc


def check_index(index: Path) -> int:
    """Vectors in a faiss index of ContentVec features (768-d). Raises VoiceImportError."""
    import faiss

    try:
        loaded = faiss.read_index(str(index))
    except Exception as exc:
        raise VoiceImportError(f"{index.name} is not a faiss index: {exc}") from exc
    if loaded.d != 768:
        raise VoiceImportError(
            f"{index.name} is for another model kind ({loaded.d}-d, RVC v2 uses 768-d)"
        )
    if loaded.ntotal == 0:
        raise VoiceImportError(
            f"{index.name} is empty (a 'trained_*.index'); use the 'added_*.index' file"
        )
    return int(loaded.ntotal)


Exporter = Callable[[Path, Path], object]


def import_voice(
    models_dir: Path,
    model: Path,
    name: str,
    *,
    consent: str,
    index: Path | None = None,
    credit: str = "",
    source: str = "",
    exporter: Exporter | None = None,
) -> VoiceInfo:
    """Convert and install a voice. `model` is an RVC v2 `.pth` or a `.zip` with one.
    Slow (seconds, needs PyTorch): run it off the UI thread. Raises VoiceImportError."""
    if not consent.strip():
        raise VoiceImportError(
            "Confirm that this is your voice, a fictional/synthetic voice you may use, or that "
            "its owner agreed."
        )
    name = name.strip() or model.stem
    if exporter is None:
        from faceswap.core.rvc_export import export_voice_isolated

        exporter = export_voice_isolated
    root = models_dir / VOICES_DIR
    root.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in root.iterdir()}
    voice_id = voice_id_for(name, existing)
    with tempfile.TemporaryDirectory(prefix=IMPORT_PREFIX, dir=root) as tmp:
        work = Path(tmp)
        if model.suffix.lower() == ".zip":
            model, from_zip = _pick_from_archive(model, work)
            index = index or from_zip
        elif model.suffix.lower() != ".pth":
            raise VoiceImportError(f"{model.name}: pick an RVC voice .pth or a .zip with one")
        folder = work / voice_id
        folder.mkdir()
        info = exporter(model, folder / VOICE_FILE)  # may take seconds (PyTorch)
        sample_rate = int(getattr(info, "sample_rate", 40000))
        if index is not None:
            vectors = check_index(index)
            shutil.copyfile(index, folder / INDEX_FILE)
            logger.info("Voice index: %d vectors", vectors)
        voice = VoiceInfo(
            id=voice_id,
            name=name,
            sample_rate=sample_rate,
            credit=credit.strip(),
            source=source or model.name,
            epochs=str(getattr(info, "epochs", "")),
            added=time.strftime("%Y-%m-%d"),
            consent=consent.strip(),
        )
        data = {k: v for k, v in asdict(voice).items() if k != "id"}
        (folder / META_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
        folder.rename(root / voice_id)
    logger.info("Added voice %r (%s, %d Hz)", name, voice_id, sample_rate)
    return voice


def clean_stale_imports(models_dir: Path) -> None:
    """Delete `.import-*` work folders left by an import that was killed mid-way (app crash or
    quit). Call at startup, before any import runs: they are only this app's temp folders."""
    root = models_dir / VOICES_DIR
    if not root.is_dir():
        return
    for leftover in root.glob(f"{IMPORT_PREFIX}*"):
        if leftover.is_dir() and not leftover.is_symlink():
            logger.info("Removing an unfinished voice import: %s", leftover.name)
            shutil.rmtree(leftover, ignore_errors=True)


def remove_voice(models_dir: Path, voice_id: str) -> None:
    """Delete an added voice (the user asked for it in the app)."""
    folder = models_dir / VOICES_DIR / voice_id
    if folder.parent != models_dir / VOICES_DIR or not (folder / META_FILE).is_file():
        raise VoiceImportError(f"No such voice: {voice_id}")
    shutil.rmtree(folder)
