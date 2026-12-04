from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from faceswap.core.rvc_export import CheckpointInfo, VoiceImportError
from faceswap.core.voice_library import (
    clean_stale_imports,
    find_voice,
    import_voice,
    list_voices,
    remove_voice,
    voice_id_for,
)

CONSENT = "my own voice"


def fake_exporter(calls: list[Path]) -> Any:
    def export(pth: Path, onnx: Path) -> CheckpointInfo:
        calls.append(pth)
        onnx.write_bytes(b"onnx:" + pth.read_bytes())
        return CheckpointInfo(sample_rate=32000, version="v2", epochs="300epoch")

    return export


def write_index(path: Path, vectors: int = 20, dim: int = 768) -> Path:
    import faiss

    index = faiss.IndexFlatL2(dim)
    if vectors:
        index.add(np.random.rand(vectors, dim).astype(np.float32))
    faiss.write_index(index, str(path))
    return path


def test_import_needs_consent(tmp_path: Path) -> None:
    pth = tmp_path / "v.pth"
    pth.write_bytes(b"w")
    with pytest.raises(VoiceImportError, match="Confirm"):
        import_voice(tmp_path, pth, "V", consent=" ", exporter=fake_exporter([]))
    assert list_voices(tmp_path) == []


def test_import_pth_with_index_then_list_find_remove(tmp_path: Path) -> None:
    models = tmp_path / "models"
    pth = tmp_path / "Narrator.pth"
    pth.write_bytes(b"weights")
    index = write_index(tmp_path / "added_IVF.index")
    calls: list[Path] = []
    info = import_voice(
        models, pth, "Narrator", consent=CONSENT, index=index, credit="© me",
        exporter=fake_exporter(calls),
    )  # fmt: skip
    assert calls == [pth] and info.id == "narrator" and info.sample_rate == 32000
    assert info.model_path(models).read_bytes() == b"onnx:weights"
    assert info.index_path(models) is not None
    meta = json.loads((info.folder(models) / "voice.json").read_text())
    assert meta["consent"] == CONSENT and meta["credit"] == "© me" and "id" not in meta
    assert [v.name for v in list_voices(models)] == ["Narrator"]
    assert find_voice(models, "narrator") == info
    # Same name again: a new folder, not an overwrite.
    second = import_voice(models, pth, "Narrator", consent=CONSENT, exporter=fake_exporter([]))
    assert second.id == "narrator-2" and second.index_path(models) is None
    remove_voice(models, "narrator")
    assert [v.id for v in list_voices(models)] == ["narrator-2"]
    with pytest.raises(VoiceImportError):
        remove_voice(models, "../models")
    assert not list((models / "voices").glob(".import-*"))  # temp folders cleaned up


def test_import_zip_picks_the_voice_and_the_added_index(tmp_path: Path) -> None:
    archive = tmp_path / "Bob.zip"
    trained = write_index(tmp_path / "trained.index", vectors=0)
    added = write_index(tmp_path / "added.index")
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("Bob/Bob.pth", b"bob")
        zf.write(trained, "Bob/trained_IVF256_Flat_nprobe_1_Bob_v2.index")
        zf.write(added, "Bob/added_IVF256_Flat_nprobe_1_Bob_v2.index")
        zf.writestr("Bob/G_2333.pth", b"training checkpoint")  # ignored
    calls: list[Path] = []
    info = import_voice(
        tmp_path / "m", archive, "Bob", consent=CONSENT, exporter=fake_exporter(calls)
    )
    assert calls[0].name == "model.pth"  # extracted from the zip (temp folder, gone now)
    assert info.model_path(tmp_path / "m").read_bytes() == b"onnx:bob"
    assert info.index_path(tmp_path / "m") is not None


def test_import_rejects_bad_inputs(tmp_path: Path) -> None:
    two = tmp_path / "two.zip"
    with zipfile.ZipFile(two, "w") as zf:
        zf.writestr("a.pth", b"a")
        zf.writestr("b.pth", b"b")
    with pytest.raises(VoiceImportError, match="several voices"):
        import_voice(tmp_path / "m", two, "x", consent=CONSENT, exporter=fake_exporter([]))
    other = tmp_path / "voice.ckpt"
    other.write_bytes(b"x")
    with pytest.raises(VoiceImportError, match=r"\.pth"):
        import_voice(tmp_path / "m", other, "x", consent=CONSENT, exporter=fake_exporter([]))
    pth = tmp_path / "v.pth"
    pth.write_bytes(b"v")
    empty = write_index(tmp_path / "trained.index", vectors=0)
    with pytest.raises(VoiceImportError, match="empty"):
        import_voice(
            tmp_path / "m", pth, "x", consent=CONSENT, index=empty, exporter=fake_exporter([])
        )
    wrong = write_index(tmp_path / "v1.index", dim=256)
    with pytest.raises(VoiceImportError, match="256"):
        import_voice(
            tmp_path / "m", pth, "x", consent=CONSENT, index=wrong, exporter=fake_exporter([])
        )
    assert list_voices(tmp_path / "m") == []  # nothing half-installed


def test_voice_ids() -> None:
    assert voice_id_for("SpongeBob (fan model)", set()) == "spongebob-fan-model"
    assert voice_id_for("つくよみ", set()) == "voice"
    assert voice_id_for("A", {"a", "a-2"}) == "a-3"


def test_clean_stale_imports_removes_only_unfinished_work_folders(tmp_path: Path) -> None:
    pth = tmp_path / "v.pth"
    pth.write_bytes(b"weights")
    voice = import_voice(tmp_path / "m", pth, "Kept", consent=CONSENT, exporter=fake_exporter([]))
    root = tmp_path / "m" / "voices"
    (root / ".import-abc123" / "half").mkdir(parents=True)  # left by a crash mid-import
    clean_stale_imports(tmp_path / "m")
    assert sorted(p.name for p in root.iterdir()) == [voice.id]
    clean_stale_imports(tmp_path / "missing")  # no voices folder yet: nothing to do
